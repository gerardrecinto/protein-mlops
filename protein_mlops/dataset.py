"""Build a versioned, ML-ready dataset from raw mmCIF files.

Output in out_dir: dataset.json (sequences, split, hashes), coords.npz (C-alpha
coordinates). The dataset version is the hash of the input files and the build
settings, so the same inputs always give the same version.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .mmcif import parse_structure

VAL_FRACTION = 0.25  # share of entries held out for validation


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def val_entries(entries):
    """Hold out whole entries, never single chains, so one protein cannot sit in both splits.

    Entries are ranked by the hash of their id and the first quarter is held out, so the
    split is stable for a given set of entries and always has a validation set.
    """
    ranked = sorted(set(entries), key=lambda e: hashlib.sha256(e.encode()).hexdigest())
    return set(ranked[: max(1, round(len(ranked) * VAL_FRACTION))])


def build(raw_dir, out_dir, min_len=20):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("*.cif"))
    if not files:
        raise SystemExit(f"no .cif files in {raw_dir}")
    inputs = {f.name: sha256_file(f) for f in files}
    records, coords = [], {}
    parsed = {f.name: parse_structure(f) for f in files}
    held_out = val_entries([c["entry"] for cs in parsed.values() for c in cs
                            if len(c["seq"]) >= min_len])
    for f in files:
        for c in parsed[f.name]:
            if len(c["seq"]) < min_len:
                continue
            key = f"{c['entry']}_{c['chain']}"
            coords[key] = c["ca"]
            records.append({"id": key, "entry": c["entry"], "chain": c["chain"],
                            "seq": c["seq"], "split": "val" if c["entry"] in held_out else "train"})
    version = hashlib.sha256(
        json.dumps([inputs, min_len, VAL_FRACTION], sort_keys=True).encode()
    ).hexdigest()[:12]
    meta = {"version": version, "inputs": inputs, "min_len": min_len, "records": records}
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(out_dir / "coords.npz", **coords)
    return meta


def load(out_dir):
    meta = json.loads((Path(out_dir) / "dataset.json").read_text())
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/built")
    a = p.parse_args()
    m = build(a.raw, a.out)
    n_train = sum(r["split"] == "train" for r in m["records"])
    n_val = len(m["records"]) - n_train
    print(f"dataset {m['version']}: {n_train} train chains, {n_val} val chains")


if __name__ == "__main__":
    main()
