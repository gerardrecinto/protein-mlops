"""Train the toy protein LM with checkpointing, resume, mixed precision and clean preemption.

Exit codes: 0 finished, 75 stopped early after saving a checkpoint (SIGTERM, SIGUSR1 or
--stop-after), so a scheduler can requeue the job and it resumes.
"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import metrics
from .batches import make_batch, sequences
from .dataset import load
from .model import TinyProteinLM

EXIT_REQUEUE = 75
MAX_LEN = 64
KEEP = 2


def save_checkpoint(out, step, model, opt, dataset_version):
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"ckpt_{step:07d}.pt"
    tmp = out / f".ckpt_{step:07d}.pt.tmp"
    torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(),
                "dataset_version": dataset_version}, tmp)
    os.replace(tmp, final)  # atomic: a reader never sees half a file
    for old in sorted(out.glob("ckpt_*.pt"))[:-KEEP]:
        old.unlink()
    metrics.ckpt_step.set(step)
    metrics.ckpt_time.set(time.time())
    return final


def latest_checkpoint(out):
    found = sorted(Path(out).glob("ckpt_*.pt"))
    return found[-1] if found else None


def build_model(seed):
    torch.manual_seed(seed)
    return TinyProteinLM(max_len=MAX_LEN)


def run(a):
    out = Path(a.out)
    meta = load(a.data)
    seqs = sequences(meta["records"], "train")
    model = build_model(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    step = 0
    ck = latest_checkpoint(out)
    if ck is not None:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["dataset_version"] != meta["version"]:
            sys.exit(f"checkpoint was trained on dataset {state['dataset_version']}, "
                     f"data is {meta['version']}; use a new --out or rebuild the same data")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(json.dumps({"event": "resumed", "from": ck.name, "step": step}), flush=True)
    if a.metrics_port:
        metrics.serve(a.metrics_port)

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    amp = a.amp == "bf16"
    window_start, window_steps = time.time(), 0
    while step < a.steps:
        torch.manual_seed(a.seed * 1_000_003 + step)  # dropout draws depend on the step only
        x, y = make_batch(seqs, a.seed, step, a.batch_size, MAX_LEN)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, 20), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        window_steps += 1
        metrics.step.set(step)
        metrics.loss.set(loss.item())
        if step % a.log_every == 0:
            dt = max(time.time() - window_start, 1e-9)
            metrics.steps_per_sec.set(window_steps / dt)
            metrics.samples_per_sec.set(window_steps * a.batch_size / dt)
            print(json.dumps({"event": "step", "step": step, "loss": round(loss.item(), 4),
                              "steps_per_s": round(window_steps / dt, 2)}), flush=True)
            window_start, window_steps = time.time(), 0
        if step % a.ckpt_every == 0 and step < a.steps:
            save_checkpoint(out, step, model, opt, meta["version"])
        if stop["flag"] or (a.stop_after and step >= a.stop_after and step < a.steps):
            save_checkpoint(out, step, model, opt, meta["version"])
            print(json.dumps({"event": "stopped", "step": step}), flush=True)
            return EXIT_REQUEUE
    save_checkpoint(out, step, model, opt, meta["version"])
    print(json.dumps({"event": "done", "step": step}), flush=True)
    return 0


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/built")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", choices=["none", "bf16"], default="none")
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--stop-after", type=int, default=0, help="save and exit 75 at this step")
    p.add_argument("--metrics-port", type=int, default=0)
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse()))
