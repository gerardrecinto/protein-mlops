import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from protein_mlops import eval as ev
from protein_mlops import train
from protein_mlops.train import EXIT_REQUEUE, latest_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def args(built, out, *extra):
    return train.parse(["--data", str(built), "--out", str(out), "--log-every", "1000",
                        "--ckpt-every", "10", *extra])


def weights(out):
    return torch.load(latest_checkpoint(out), map_location="cpu", weights_only=True)["model"]


def test_resume_matches_uninterrupted_run(built, tmp_path):
    straight = tmp_path / "straight"
    assert train.run(args(built, straight, "--steps", "40")) == 0
    split = tmp_path / "split"
    assert train.run(args(built, split, "--steps", "40", "--stop-after", "17")) == EXIT_REQUEUE
    assert train.run(args(built, split, "--steps", "40")) == 0
    a, b = weights(straight), weights(split)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_only_two_checkpoints_are_kept(built, tmp_path):
    out = tmp_path / "run"
    train.run(args(built, out, "--steps", "50"))
    assert len(list(out.glob("ckpt_*.pt"))) == 2
    assert not list(out.glob(".*.tmp"))


def test_bf16_autocast_trains(built, tmp_path):
    out = tmp_path / "run"
    assert train.run(args(built, out, "--steps", "20", "--amp", "bf16")) == 0
    assert all(torch.isfinite(v).all() for v in weights(out).values() if v.is_floating_point())


def test_checkpoint_from_other_dataset_is_refused(built, tmp_path):
    out = tmp_path / "run"
    train.run(args(built, out, "--steps", "10"))
    state = torch.load(latest_checkpoint(out), weights_only=True)
    state["dataset_version"] = "other"
    torch.save(state, latest_checkpoint(out))
    try:
        train.run(args(built, out, "--steps", "20"))
    except SystemExit as e:
        assert "dataset" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def sigterm_run(built, out, sig):
    cmd = [sys.executable, "-u", "-m", "protein_mlops.train", "--data", str(built),
           "--out", str(out), "--steps", "100000", "--log-every", "5"]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if '"event": "step"' in line:
            break
    p.send_signal(sig)
    return p.wait(timeout=60), p


def test_sigterm_saves_checkpoint_and_exits_75(built, tmp_path):
    out = tmp_path / "run"
    code, _ = sigterm_run(built, out, signal.SIGTERM)
    assert code == EXIT_REQUEUE
    assert latest_checkpoint(out) is not None


def test_gate(built, tmp_path):
    out = tmp_path / "run"
    train.run(args(built, out, "--steps", "20"))
    report = ev.evaluate(out, built)
    assert ev.gate(report, max_loss=10) == []
    assert ev.gate(report, max_loss=0.1)
    ref = {"val_loss": report["val_loss"] - 1.0}
    assert ev.gate(report, 10, ref, max_regression=0.15)
    assert ev.gate({**report, "val_loss": float("nan")}, 10)


def test_slurm_script_requeues_after_usr1(built, tmp_path):
    shim = tmp_path / "bin"
    shim.mkdir()
    log = tmp_path / "scontrol.log"
    (shim / "scontrol").write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    (shim / "scontrol").chmod(0o755)
    env = {**os.environ, "PATH": f"{shim}:{Path(sys.executable).parent}:{os.environ['PATH']}",
           "SLURM_JOB_ID": "42", "OUT": str(tmp_path / "run"), "STEPS": "100000"}
    p = subprocess.Popen(["bash", "slurm/train.sbatch", "--data", str(built), "--log-every", "5"],
                         cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if '"event": "step"' in line:
            break
    time.sleep(0.3)
    p.send_signal(signal.SIGUSR1)
    assert p.wait(timeout=60) == 0
    assert log.read_text().strip() == "requeue 42"
    assert latest_checkpoint(tmp_path / "run") is not None
    assert json.loads(Path(ROOT / "eval/reference.json").read_text())["gate"] == "pass"
