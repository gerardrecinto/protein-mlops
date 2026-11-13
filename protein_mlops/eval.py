"""Evaluate a checkpoint on the validation split and apply a release gate.

The gate fails (exit 1) when the validation loss is not finite, is above --max-loss, or is
worse than the last accepted run (--reference) by more than --max-regression.
The report also says whether the model beats a unigram baseline (residue frequencies from
the training split). On the small bundled corpus it does not, and the report says so.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from .batches import make_batch, sequences
from .dataset import load
from .model import AA, encode
from .train import MAX_LEN, build_model, latest_checkpoint

EVAL_SEED = 12345
EVAL_BATCHES = 20


def unigram_logits(records):
    counts = Counter()
    for r in records:
        if r["split"] == "train":
            counts.update(encode(r["seq"]))
    total = sum(counts.values())
    p = torch.tensor([(counts[i] + 1) / (total + len(AA)) for i in range(len(AA))])
    return p.log()


def evaluate(run_dir, data_dir, batch_size=64):
    meta = load(data_dir)
    val = sequences(meta["records"], "val")
    if not val:
        raise SystemExit("no validation sequences")
    ck = latest_checkpoint(run_dir)
    if ck is None:
        raise SystemExit(f"no checkpoint in {run_dir}")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model = build_model(0)
    model.load_state_dict(state["model"])
    model.eval()
    base = unigram_logits(meta["records"])
    tot = {"model": 0.0, "base": 0.0, "hit": 0, "n": 0}
    with torch.no_grad():
        for b in range(EVAL_BATCHES):
            x, y = make_batch(val, EVAL_SEED, b, batch_size, MAX_LEN)
            logits = model(x)
            m = y != -100
            tot["model"] += F.cross_entropy(logits[m], y[m], reduction="sum").item()
            tot["base"] += F.nll_loss(base.expand(int(m.sum()), -1), y[m], reduction="sum").item()
            tot["hit"] += (logits[m].argmax(-1) == y[m]).sum().item()
            tot["n"] += int(m.sum())
    n = tot["n"]
    return {"checkpoint": ck.name, "step": state["step"], "dataset_version": meta["version"],
            "val_masked_residues": n, "val_loss": tot["model"] / n,
            "baseline_loss": tot["base"] / n, "val_accuracy": tot["hit"] / n,
            "val_perplexity": math.exp(min(tot["model"] / n, 50.0))}


def gate(report, max_loss, reference=None, max_regression=0.15):
    reasons = []
    loss = report["val_loss"]
    if not math.isfinite(loss):
        reasons.append("validation loss is not finite")
    elif loss > max_loss:
        reasons.append(f"validation loss {loss:.3f} is above the ceiling {max_loss}")
    if reference is not None and math.isfinite(loss):
        limit = reference["val_loss"] + max_regression
        if loss > limit:
            reasons.append(f"validation loss {loss:.3f} regressed past {limit:.3f} "
                           f"(reference {reference['val_loss']:.3f})")
    return reasons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/latest")
    p.add_argument("--data", default="data/built")
    p.add_argument("--max-loss", type=float, default=3.3)
    p.add_argument("--reference", default="", help="eval.json of the last accepted run")
    p.add_argument("--max-regression", type=float, default=0.15)
    p.add_argument("--out", default="")
    a = p.parse_args()
    r = evaluate(a.run, a.data)
    ref = json.loads(Path(a.reference).read_text()) if a.reference else None
    reasons = gate(r, a.max_loss, ref, a.max_regression)
    r["beats_unigram_baseline"] = r["val_loss"] < r["baseline_loss"]
    r["gate"] = "fail" if reasons else "pass"
    r["gate_reasons"] = reasons
    text = json.dumps(r, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
