#!/usr/bin/env python3
"""
Partial reproduction of ProteinMPNN native sequence recovery
(Dauparas et al., Science 2022, Fig. 2A: 52.4% for ProteinMPNN vs 32.9% for Rosetta).

WHAT THIS DOES
--------------
The 402 monomer backbones behind the published 52.4% were never released. What the
authors did release is their held-out test split, documented in the supplementary
Methods as 1,539 clusters held out from training and validation - though the
released test_clusters.txt actually lists 1,554. This script samples a subset of
that split and measures recovery on it.

Pipeline, in four stages:
  inspect  - verify assumptions about the released data files before trusting them
  select   - pick N test chains (one per cluster, fixed seed) -> subset.csv
  prepare  - write those chains' backbones out as PDB files for ProteinMPNN
  score    - parse ProteinMPNN output, compute per-chain recovery, median + CI

Run the stages in order. Stage `inspect` prints what it found and checks it against
what the repo README documents; if it disagrees, stop and read the output rather than
pushing on.

USAGE
-----
  python reproduce_recovery.py inspect --data PATH_TO_pdb_2021aug02
  python reproduce_recovery.py select  --data PATH --n 30 --seed 42 --out subset.csv
  python reproduce_recovery.py prepare --data PATH --subset subset.csv --pdbdir pdbs/
  # then run ProteinMPNN (see run_mpnn.slurm), then:
  python reproduce_recovery.py score   --seqdir mpnn_out/seqs --out results.csv

Author: [your name]  |  TRGN 599 Module 3
"""

import argparse
import csv
import glob
import json
import os
import random
import statistics
import sys

# --------------------------------------------------------------------------
# Reference values from the paper, for comparison only. Never overwritten.
# --------------------------------------------------------------------------
PUBLISHED = {
    "fig2a_proteinmpnn": 52.4,   # 402 monomer backbones, list not released
    "fig2a_rosetta": 32.9,
    "table1_best_single_chain": 50.8,  # CATH 4.2, different dataset + retraining
}

# The .pt heavy-atom layout documented in ProteinMPNN/training/README.md is
# xyz[L, 14, 3]. The first four atoms are the backbone. `inspect` verifies this
# geometrically rather than taking it on faith.
BB_IDX = {"N": 0, "CA": 1, "C": 2, "O": 3}

AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _require_torch():
    try:
        import torch
        return torch
    except ImportError:
        sys.exit("ERROR: PyTorch not found. module load conda && source activate mpnn")

def _paths(data):
    p = {
        "list": os.path.join(data, "list.csv"),
        "test": os.path.join(data, "test_clusters.txt"),
        "valid": os.path.join(data, "valid_clusters.txt"),
        "pdb": os.path.join(data, "pdb"),
    }
    missing = [k for k, v in p.items() if not os.path.exists(v)]
    if missing:
        sys.exit(
            f"ERROR: missing {missing} under {data}\n"
            "Expected the extracted pdb_2021aug02 (or _sample) directory.\n"
            "  wget https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02.tar.gz\n"
            "  tar -xzf pdb_2021aug02.tar.gz"
        )
    return p


def _pt_path(data, chainid):
    """pdb/<chars 2-3 of pdb id>/<CHAINID>.pt  e.g. 1nb4_A -> pdb/nb/1nb4_A.pt"""
    return os.path.join(data, "pdb", chainid[1:3].lower(), f"{chainid}.pt")

def _entry_path(data, chainid):
    """pdb/<chars 2-3>/<PDBID>.pt - the per-entry metadata file."""
    pdbid = chainid.split("_")[0]
    return os.path.join(data, "pdb", pdbid[1:3].lower(), f"{pdbid}.pt")


def _is_monomer(data, chainid, torch):
    """True if this chain's PDB entry contains exactly one chain.

    Approximates the paper's "monomer backbones". This is a single-chain test
    on the deposited entry; an entry with one chain can still be a
    homo-oligomer in its biological assembly.
    """
    path = _entry_path(data, chainid)
    if not os.path.exists(path):
        return None
    try:
        meta = torch.load(path, map_location="cpu")
    except Exception:
        return None
    chains = meta.get("chains")
    if chains is None:
        return None
    return len(chains) == 1

def _read_clusters(path):
    with open(path) as fh:
        return {ln.strip() for ln in fh if ln.strip()}


def _read_list(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------
# inspect
# --------------------------------------------------------------------------
def cmd_inspect(args):
    torch = _require_torch()
    p = _paths(args.data)

    rows = _read_list(p["list"])
    test = _read_clusters(p["test"])
    valid = _read_clusters(p["valid"])

    print("=" * 70)
    print("list.csv")
    print("=" * 70)
    print("columns :", list(rows[0].keys()))
    print("rows    :", len(rows))
    print("example :", {k: (v[:40] + "..." if len(v) > 40 else v)
                        for k, v in list(rows[0].items())})

    print()
    print("=" * 70)
    print("splits")
    print("=" * 70)
    print(f"test clusters  : {len(test)}")
    print(f"valid clusters : {len(valid)}")
    print("Supplementary Methods state 1,539 test and 1,464 validation clusters.")
    if len(test) == 1539:
        print("  -> matches the paper.")
    else:
        print(f"  -> released files list {len(test)} test / {len(valid)} validation clusters.")
        print("     The released split does NOT match the documented counts.")
        print("     This is a real discrepancy in the repository, not a bug here.")
        print("     Record it in the report.")
    in_test = [r for r in rows if r.get("CLUSTER", "").strip() in test]
    print(f"chains whose CLUSTER is in test_clusters.txt : {len(in_test)}")
    if not in_test:
        sys.exit("ERROR: no chains matched the test clusters. Check the CLUSTER column.")

    # Geometry check on one chain: confirm atoms 0-3 really are N, CA, C, O.
    print()
    print("=" * 70)
    print("backbone atom order check")
    print("=" * 70)
    probe = None
    for r in in_test:
        cid = r["CHAINID"].strip()
        if os.path.exists(_pt_path(args.data, cid)):
            probe = (cid, torch.load(_pt_path(args.data, cid), map_location="cpu"))
            break
    if probe is None:
        sys.exit("ERROR: none of the test chains had a .pt file on disk.")

    cid, d = probe
    print("chain :", cid)
    print("keys  :", sorted(d.keys()))
    xyz = d["xyz"]
    print("xyz shape :", tuple(xyz.shape))
    print("seq length:", len(d["seq"]))

    import math

    def dist(a, b):
        return math.sqrt(sum((float(a[k]) - float(b[k])) ** 2 for k in range(3)))

    # Ideal peptide geometry: N-CA 1.46 A, CA-C 1.52 A, C-O 1.23 A.
    ok, checked = 0, 0
    for i in range(min(len(xyz), 40)):
        try:
            n_ca = dist(xyz[i][BB_IDX["N"]], xyz[i][BB_IDX["CA"]])
            ca_c = dist(xyz[i][BB_IDX["CA"]], xyz[i][BB_IDX["C"]])
            c_o = dist(xyz[i][BB_IDX["C"]], xyz[i][BB_IDX["O"]])
        except Exception:
            continue
        if any(x != x for x in (n_ca, ca_c, c_o)):  # NaN = missing atom
            continue
        checked += 1
        if 1.2 < n_ca < 1.7 and 1.3 < ca_c < 1.8 and 1.0 < c_o < 1.5:
            ok += 1

    print(f"residues checked: {checked}, with ideal N-CA/CA-C/C-O lengths: {ok}")
    if checked and ok / checked > 0.8:
        print("  -> atom order 0,1,2,3 = N,CA,C,O CONFIRMED by geometry.")
    else:
        print("  -> geometry does NOT confirm the assumed atom order. STOP.")
        print("     Inspect xyz manually before running `prepare`;")
        print("     writing PDBs with the wrong atom order would silently")
        print("     produce a meaningless recovery number.")

    print()
    print("Next: python reproduce_recovery.py select --data", args.data)


# --------------------------------------------------------------------------
# select
# --------------------------------------------------------------------------
def cmd_select(args):
    p = _paths(args.data)
    rows = _read_list(p["list"])
    test = _read_clusters(p["test"])

    cand = []
    for r in rows:
        cid = r.get("CHAINID", "").strip()
        clus = r.get("CLUSTER", "").strip()
        seq = r.get("SEQUENCE", "").strip()
        if clus not in test or not cid or not seq:
            continue
        if not (args.min_len <= len(seq) <= args.max_len):
            continue
        if not os.path.exists(_pt_path(args.data, cid)):
            continue
        try:
            res = float(r.get("RESOLUTION", "nan"))
        except ValueError:
            res = float("nan")
        cand.append({"CHAINID": cid, "CLUSTER": clus, "RESOLUTION": res,
                     "LENGTH": len(seq), "SEQUENCE": seq})

    print(f"candidate test chains after length/file filters: {len(cand)}")
    if len(cand) < args.n:
        sys.exit(f"ERROR: only {len(cand)} candidates, need {args.n}. "
                 "Widen --max-len or use the full dataset.")

    # One chain per cluster. Clusters group homologs at 30% identity; taking
    # several members of one cluster double-counts a family and skews the median.
    by_cluster = {}
    for c in sorted(cand, key=lambda x: x["CHAINID"]):   # deterministic order
        by_cluster.setdefault(c["CLUSTER"], []).append(c)

    rng = random.Random(args.seed)
    reps = [rng.choice(v) for _, v in sorted(by_cluster.items())]
    print(f"distinct clusters represented: {len(reps)}")

    rng.shuffle(reps)
    if args.monomers_only:
        torch = _require_torch()
        kept, checked, unknown = [], 0, 0
        for c in reps:
            if len(kept) >= args.n:
                break
            checked += 1
            m = _is_monomer(args.data, c["CHAINID"], torch)
            if m is None:
                unknown += 1
            elif m:
                kept.append(c)
        print(f"monomer filter: checked {checked} entries, kept {len(kept)}, "
              f"{unknown} unreadable")
        if len(kept) < args.n:
            sys.exit(f"ERROR: only {len(kept)} monomers found in {checked} checked.")
        chosen = sorted(kept, key=lambda x: x["CHAINID"])
    else:
        chosen = sorted(reps[: args.n], key=lambda x: x["CHAINID"])
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["CHAINID", "CLUSTER", "RESOLUTION",
                                           "LENGTH", "SEQUENCE"])
        w.writeheader()
        w.writerows(chosen)

    lens = [c["LENGTH"] for c in chosen]
    print(f"\nwrote {len(chosen)} chains -> {args.out}")
    print(f"length: min {min(lens)}, median {int(statistics.median(lens))}, max {max(lens)}")
    print(f"seed: {args.seed}  (record this in your report)")
    print("\nchains:", ", ".join(c["CHAINID"] for c in chosen))


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def _pdb_lines(seq, xyz, chain="A"):
    """Backbone-only PDB. Residues with any missing backbone atom are skipped,
    and the gap is recorded by leaving a jump in residue numbering."""
    out, serial, written, skipped = [], 1, 0, 0
    for i, aa in enumerate(seq):
        resn = AA3.get(aa.upper())
        if resn is None:
            skipped += 1
            continue
        coords = {}
        bad = False
        for name, idx in BB_IDX.items():
            try:
                x, y, z = (float(v) for v in xyz[i][idx][:3])
            except Exception:
                bad = True
                break
            if x != x or y != y or z != z:   # NaN
                bad = True
                break
            coords[name] = (x, y, z)
        if bad:
            skipped += 1
            continue
        for name in ("N", "CA", "C", "O"):
            x, y, z = coords[name]
            # Strict PDB columns. Atom names for single-letter elements are
            # indented one space (cols 14-16), resName occupies 18-20, chain 22,
            # resSeq 23-26, coords 31-54, occ 55-60, bfac 61-66, element 77-78.
            # ProteinMPNN's parser reads by column position, so this matters.
            out.append(
                f"ATOM  {serial:5d}  {name:<3s}{'':1s}{resn:>3s} {chain:1s}"
                f"{i+1:4d}{'':1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{0.00:6.2f}          {name[0]:>2s}"
            )
            serial += 1
        written += 1
    out.append("TER")
    out.append("END")
    return "\n".join(out) + "\n", written, skipped


def cmd_prepare(args):
    torch = _require_torch()
    _paths(args.data)
    os.makedirs(args.pdbdir, exist_ok=True)

    with open(args.subset, newline="") as fh:
        chains = list(csv.DictReader(fh))

    manifest, total_skipped = [], 0
    for c in chains:
        cid = c["CHAINID"]
        d = torch.load(_pt_path(args.data, cid), map_location="cpu")
        text, written, skipped = _pdb_lines(d["seq"], d["xyz"])
        if written < args.min_len:
            print(f"  skip {cid}: only {written} complete residues")
            continue
        path = os.path.join(args.pdbdir, f"{cid}.pdb")
        with open(path, "w") as out:
            out.write(text)
        total_skipped += skipped
        manifest.append({"CHAINID": cid, "pdb": path, "residues_written": written,
                         "residues_skipped": skipped,
                         "native_seq_from_pt": d["seq"]})
        print(f"  {cid}: {written} residues written, {skipped} skipped (incomplete backbone)")

    with open(os.path.join(args.pdbdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\nwrote {len(manifest)} PDB files -> {args.pdbdir}")
    print(f"residues dropped for incomplete backbone: {total_skipped}")
    print("  (report this: dropped residues are a deviation from the authors' "
          "protocol, which handles missing atoms by masking rather than deletion)")
    print("\nNext: run ProteinMPNN (see run_mpnn.slurm), then `score`.")


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------
def _parse_fa(path):
    """ProteinMPNN writes one .fa per input backbone. Record 0 is the native
    sequence; later records are designs, whose headers carry the model's own
    seq_recovery= value. We recompute recovery independently and cross-check."""
    recs = []
    hdr, buf = None, []
    with open(path) as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if ln.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(buf)))
                hdr, buf = ln[1:], []
            elif ln:
                buf.append(ln.strip())
    if hdr is not None:
        recs.append((hdr, "".join(buf)))
    return recs


def _reported_recovery(header):
    for field in header.split(","):
        if "seq_recovery" in field:
            try:
                return float(field.split("=")[1])
            except (IndexError, ValueError):
                return None
    return None


def cmd_score(args):
    files = sorted(glob.glob(os.path.join(args.seqdir, "*.fa")))
    if not files:
        sys.exit(f"ERROR: no .fa files in {args.seqdir}")

    per_chain, mismatches = [], []
    for f in files:
        recs = _parse_fa(f)
        if len(recs) < 2:
            print(f"  warn: {os.path.basename(f)} has no designs, skipping")
            continue

        native = recs[0][1].replace("/", "")
        vals, reported = [], []
        for hdr, seq in recs[1:]:
            design = seq.replace("/", "")
            if len(design) != len(native):
                print(f"  warn: {os.path.basename(f)} length mismatch "
                      f"({len(design)} vs {len(native)}), skipping sample")
                continue
            # Positions where the native residue is 'X' are gaps the authors'
            # parser padded in for residues missing from the structure. The
            # model copies 'X' through rather than designing them, and
            # ProteinMPNN masks them out of its own seq_recovery. Counting them
            # would score a gap against itself as a match.
            pairs = [(a, b) for a, b in zip(design, native) if b != "X"]
            if not pairs:
                continue
            matches = sum(1 for a, b in pairs if a == b)
            vals.append(100.0 * matches / len(pairs))
            r = _reported_recovery(hdr)
            if r is not None:
                reported.append(100.0 * r)

        if not vals:
            continue

        mine = statistics.mean(vals)
        per_chain.append({
            "chain": os.path.basename(f).replace(".fa", ""),
            "length": len(native),
            "n_designs": len(vals),
            "recovery_mean_pct": round(mine, 2),
        })
        # Cross-check our arithmetic against ProteinMPNN's own header value.
        if reported:
            theirs = statistics.mean(reported)
            if abs(theirs - mine) > 1.0:
                mismatches.append((os.path.basename(f), round(mine, 2), round(theirs, 2)))

    if not per_chain:
        sys.exit("ERROR: nothing scored.")

    vals = [c["recovery_mean_pct"] for c in per_chain]
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_chain[0].keys()))
        w.writeheader()
        w.writerows(sorted(per_chain, key=lambda c: -c["recovery_mean_pct"]))

    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    print(f"chains scored        : {len(vals)}")
    print(f"median recovery      : {med:.2f} %   <-- your number")
    print(f"mean recovery        : {mean:.2f} %")
    print(f"sd across chains     : {sd:.2f} pp")
    print(f"range                : {min(vals):.1f} - {max(vals):.1f} %")
    print()
    print(f"published (Fig. 2A)  : {PUBLISHED['fig2a_proteinmpnn']} %  "
          f"(ProteinMPNN, 402 monomer backbones, list not released)")
    print(f"published (Fig. 2A)  : {PUBLISHED['fig2a_rosetta']} %  (Rosetta, same set)")
    print(f"difference (median)  : {med - PUBLISHED['fig2a_proteinmpnn']:+.2f} pp")
    print()
    print(f"per-chain table -> {args.out}")

    if mismatches:
        print()
        print("WARNING: our recovery disagrees with ProteinMPNN's own "
              "seq_recovery= header by >1 pp for:")
        for name, mine, theirs in mismatches:
            print(f"  {name}: ours {mine} vs header {theirs}")
        print("Resolve this before reporting. Likely cause: chain-break '/' "
              "handling or a length mismatch between the PDB and the native seq.")
    else:
        print("\nCross-check: our recovery agrees with ProteinMPNN's own "
              "seq_recovery= headers.")

    print()
    print("Report the median above as-is. Do not tune settings to move it "
          "toward 52.4 - the rubric gives full credit for a short result with "
          "a reasoned explanation.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("inspect", help="verify the released data files")
    a.add_argument("--data", required=True)
    a.set_defaults(func=cmd_inspect)

    b = sub.add_parser("select", help="sample N held-out test chains")
    b.add_argument("--data", required=True)
    b.add_argument("--n", type=int, default=30)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--min-len", type=int, default=40, dest="min_len")
    b.add_argument("--max-len", type=int, default=300, dest="max_len")
    b.add_argument("--out", default="subset.csv")
    b.set_defaults(func=cmd_select)
    b.add_argument("--monomers-only", action="store_true", dest="monomers_only")

    c = sub.add_parser("prepare", help="write backbones as PDB files")
    c.add_argument("--data", required=True)
    c.add_argument("--subset", default="subset.csv")
    c.add_argument("--pdbdir", default="pdbs")
    c.add_argument("--min-len", type=int, default=40, dest="min_len")
    c.set_defaults(func=cmd_prepare)

    d = sub.add_parser("score", help="compute recovery from ProteinMPNN output")
    d.add_argument("--seqdir", required=True)
    d.add_argument("--out", default="results.csv")
    d.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
