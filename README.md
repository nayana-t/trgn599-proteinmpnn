# Partial reproduction: ProteinMPNN native sequence recovery

TRGN 599 Module 3 — paper critique and partial reproduction.

**Paper.** J. Dauparas et al., "Robust deep learning–based protein sequence design
using ProteinMPNN," *Science* 378, 49–56 (2022). doi:10.1126/science.add2187

**Result reproduced.** Native sequence recovery on native protein backbones
(Fig. 2A). Published: **52.4%** for ProteinMPNN, against 32.9% for Rosetta.

**My result: 46.11% median recovery** on 30 monomeric chains from the authors'
released held-out test split — 6.29 points below the published value.

---

## Result

| | sequence recovery | n |
|---|---|---|
| Published (Fig. 2A), ProteinMPNN | 52.4% | 402 monomer backbones |
| Published (Fig. 2A), Rosetta | 32.9% | same 402 |
| **This reproduction** | **46.11%** median (46.75% mean) | 30 monomeric chains |

Spread across chains: sd 7.36 pp, range 32.19–64.70%.
Bootstrap 95% CI for the median: **[44.62, 48.56]** — the published 52.4% falls
outside it, so the gap is not explained by sampling variation at n = 30.

Per-chain values: `results_mono.csv`. Chains used: `subset_mono.csv`.

## What the metric means

ProteinMPNN is an inverse-folding model: given only a protein's backbone
coordinates, it predicts an amino acid sequence that should fold into that shape.
Sequence recovery is the percentage of positions where its prediction matches the
sequence the real protein uses. Random guessing over 20 amino acids is ~5%;
Rosetta, a physics-based method, reaches ~33%.

## Which test set this uses

The published 52.4% was measured on a specific set: *"For a test set of 402 monomer
backbones, we redesigned sequences using Rosetta fixed backbone combinatorial
sequence design […] and ProteinMPNN."* **That list of 402 PDB IDs is not
published.** I checked the paper and the supplementary materials. No selection criteria for the 402
are stated anywhere.

What the authors *did* release is their held-out test split. The supplementary
Methods state that 25,361 sequence clusters were split into training (23,358),
validation (1,464), and testing (1,539), *"ensuring that none of the chains from
the target chain or chains from the biounits of the target chain would be in the
other two groups."* That split ships with the training data as
`test_clusters.txt`, and the released weights were trained on the same dataset, so
these chains are unseen by the model.

The relationship between the sets:

```
released held-out test split (1,554 clusters as shipped)
├── the authors' 402 monomers   -> produced 52.4%, list never released
└── my 30 monomeric chains      -> this reproduction
```

Both are subsets of the same released test split. Mine is **not** a subset of
their 402, and the two overlap only by chance.

## Two discrepancies found in the released data

1. **The split files do not match the documented counts.** The supplementary
   Methods state 1,539 test and 1,464 validation clusters. The shipped
   `test_clusters.txt` and `valid_clusters.txt` contain **1,554** and **1,481**.
   The `inspect` stage of the script reports this.
2. **`RESCUT` is a no-op at its default.** The authors'
   `build_training_clusters()` filters on resolution ≤ `RESCUT` (default 3.5 Å in
   their `training.py`), but the released `list.csv` appears to be pre-filtered to
   that threshold already — all 30 selected chains are ≤ 3.5 Å without applying
   the filter.

---

## Exactly what was run

| | |
|---|---|
| Compute | USC CARC, CPU only |
| Dataset | `pdb_2021aug02` (16.5 GB, full release) |
| ProteinMPNN commit | `8907e6671bfbfc92303b5f79c4b5e6ce47cdef57` |
| Weights | `v_48_020` (0.20 Å training noise, repo default) |
| Sampling temperature | 0.1 |
| Designs per backbone | 8 |
| Random seed | 42 |
| Chain selection | 30 monomeric chains, 46–297 residues, one per sequence cluster |
| Python / PyTorch | 3.12.12 / 2.15.0+cu132 |

The selection is deterministic: re-running `select` with seed 42 reproduces the
same 30 chains.

### Reproducing it

```bash
git clone https://github.com/dauparas/ProteinMPNN.git
cd $DATA_DIR
wget https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02.tar.gz
tar -xzf pdb_2021aug02.tar.gz

conda create -n mpnn python=3.10 numpy -y && source activate mpnn
pip install torch --index-url https://download.pytorch.org/whl/cpu

python reproduce_recovery.py inspect --data $DATA
python reproduce_recovery.py select  --data $DATA --n 30 --seed 42 \
    --monomers-only --out subset_mono.csv
python reproduce_recovery.py prepare --data $DATA \
    --subset subset_mono.csv --pdbdir pdbs_mono
python $MPNN/helper_scripts/parse_multiple_chains.py \
    --input_path=pdbs_mono --output_path=parsed_mono.jsonl
python $MPNN/protein_mpnn_run.py \
    --jsonl_path parsed_mono.jsonl --out_folder mpnn_out_mono \
    --model_name v_48_020 --num_seq_per_target 8 \
    --sampling_temp "0.1" --seed 42 --batch_size 1
python reproduce_recovery.py score --seqdir mpnn_out_mono/seqs --out results_mono.csv
```

**Run `inspect` first.** It verifies the test-cluster count against the paper and
confirms geometrically that atoms 0–3 of the `xyz` tensor are N, CA, C, O by
measuring N–CA, CA–C and C–O bond lengths. With a different atom order the PDB
files would be wrong and recovery would come out meaningless but plausible.

### Whose code does what

| Step | Source |
|---|---|
| Identify held-out test chains, sample 30 | this script |
| Convert `.pt` backbones to PDB | this script (the authors have no such script: their training code feeds tensors directly to the model, and their inference code expects user-supplied PDB files) |
| Parse PDB files | **authors'** `helper_scripts/parse_multiple_chains.py` |
| Design sequences | **authors'** `protein_mpnn_run.py` + released `v_48_020` weights |
| Score recovery | this script |

No model code was reimplemented and no training was performed.

---

## Deviations from the authors' protocol

| Deviation | Why | Likely effect |
|---|---|---|
| 30 chains from the released test split, not the authors' 402 | the 402 list is unpublished | median shifts either way |
| monomers defined as single-chain deposited entries | the paper says "monomer backbones" but never defines it; an entry with one chain can still be a homo-oligomer in its biological assembly | approximation of their population |
| length window 46–297 residues | the paper applies a 300-residue cap for its Fig. 2C analysis and states no minimum | see length analysis below |
| residues with incomplete backbone atoms dropped (342 of 5,059, 6.8%) | the PDB writer requires all of N, CA, C, O | authors mask rather than delete |
| `v_48_020` weights (0.20 Å training noise) | repo default | **likely the main source of the gap** — see below |
| T = 0.1, 8 designs per backbone | Fig. S2 analysis states T = 0.1; Fig. S3A used 32 designs | higher T lowers recovery |

Fig. 2A does not state which checkpoint, sampling temperature, or number of designs
produced the 52.4%, so those three are unconstrained choices rather than deviations
that could have been avoided.

## Explaining the gap

**Chain length (minor).** Within these 30 chains, recovery correlates with length
at Spearman ρ = 0.349, a 4.0-point median difference between chains ≥150 and <150
residues. Shorter chains have fewer neighbours in the graph and less buried core,
and the paper's Figs. S1A–B show recovery rising with both. This set includes
chains down to 46 residues; whether the authors' 402 did is unstated.

**Most likely cause: the checkpoint.** `v_48_020` is trained with 0.20 Å
backbone noise. The paper's Table 1 reports accuracies for models trained at
0.00 Å and 0.02 Å, and Figs. S7A–B show both sequence recovery and AlphaFold
success rate falling as training noise rises. The 52.4% was therefore probably
produced by a much lower-noise model than the repository default. Testing
`v_48_002` on the same backbones would settle this and is the cheapest single
experiment available — it reuses `parsed_mono.jsonl` and changes only
`--model_name`.

**Irreducible: the test set.** Even with the checkpoint matched, the published
number came from 402 backbones whose composition is unknown, so an exact
reproduction is not available to anyone outside the authors' lab.

## Files

| File | Purpose |
|---|---|
| `reproduce_recovery.py` | the script that was run: inspect / select / prepare / score |
| `subset_mono.csv` | the 30 chains selected |
| `results_mono.csv` | per-chain recovery |

## Reproducibility notes for the critique

1. The headline comparison in the abstract (52.4% vs 32.9%) rests on a
   402-backbone test set whose composition was never released, so the exact number
   cannot be recomputed outside the lab.
2. Fig. 2A does not state the checkpoint, sampling temperature, or number of
   designs per backbone, all of which measurably change recovery — the paper's own
   Fig. 2D and Fig. S7B show recovery falling as temperature rises.
3. The released split files do not match the cluster counts documented in the
   supplementary Methods (1,554/1,481 shipped versus 1,539/1,464 stated).

