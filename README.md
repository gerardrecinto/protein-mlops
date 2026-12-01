# protein-mlops-lab

**Live site:** [https://gerardrecinto.github.io/protein-mlops/](https://gerardrecinto.github.io/protein-mlops/)

The plumbing around a protein model, not the model: turn PDB mmCIF files into a versioned dataset, train with checkpoints that survive preemption, gate a release on evaluation, export metrics and alerts, and run the same job under SLURM or Kubernetes.

The model is a 2-layer masked-residue transformer trained on 19 chains (about 1,300 residues). It is a stand-in so the pipeline has something real to run.

## Run it

You need Python 3.11 or newer. About two minutes on a laptop CPU.

```bash
git clone https://github.com/gerardrecinto/protein-mlops-lab && cd protein-mlops-lab
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

python -m protein_mlops.dataset                      # mmCIF -> data/built (19 chains, versioned)
python -m protein_mlops.train                        # 150 steps, checkpoints in runs/latest
python -m protein_mlops.eval --reference eval/reference.json   # release gate, exit 1 on fail
python -m pytest -q                                  # 13 tests
```

## What is in it

| Piece | Where | Checked how |
|---|---|---|
| mmCIF to dataset: sequence and C-alpha coordinates, split by whole entry, version = hash of inputs and settings | `protein_mlops/mmcif.py`, `dataset.py` | tests: crambin parses to its known 46-residue sequence, no entry in both splits, same inputs give the same version |
| Training with bf16 autocast, gradient clipping, atomic checkpoints, exact resume | `train.py` | test: stop at step 17 and resume gives weights identical to an uninterrupted run |
| Preemption: SIGTERM or SIGUSR1 saves a checkpoint and exits 75 | `train.py` | test sends SIGTERM to a running process |
| Release gate: finite loss, a ceiling, and no regression against the last accepted run | `eval.py`, `eval/reference.json` | tests, and a run with a diverged learning rate fails the gate |
| Prometheus metrics (step, loss, samples per second, checkpoint age) and four alert rules | `metrics.py`, `deploy/prometheus/` | `promtool check rules` and `promtool test rules` pass |
| SLURM batch script: forwards SIGUSR1, requeues on exit 75 | `slurm/train.sbatch` | test runs the script with a stub `scontrol` and checks it called `requeue` |
| Kubernetes Job with a checkpoint volume | `k8s/train-job.yaml` | ran on a kind cluster, see below |
| CI: lint, tests, train and gate, alert tests, image build, Trivy scan, push to GHCR | `.github/workflows/ci.yml` | runs on every push |

## Kubernetes run (kind, one node)

I started the Job, deleted the pod mid-run, and the replacement pod resumed from the checkpoint volume:

```
{"event": "resumed", "from": "ckpt_0000139.pt", "step": 139}
...
{"event": "done", "step": 1500}
```

The kubelet's SIGTERM made the trainer save at step 139 before the pod went away.

## Results, stated plainly

On the validation split the model gets a loss of 3.02 against 2.92 for a baseline that predicts residues from training frequencies, and 7% masked-residue accuracy. It does not beat the baseline: 15 training chains are too few. So the gate is a regression gate (finite, under a ceiling, no worse than the last accepted run), and the report prints `"beats_unigram_baseline": false`.

## Not covered

- A real SLURM cluster. The script is tested against a stub only.
- GPUs, multi-GPU or multi-node training (DDP, FSDP), fp16 loss scaling. Mixed precision here is bf16 autocast on CPU.
- ESM or any real protein language model, diffusion models, and sequence data beyond 19 chains.
- Sequence-identity clustering in the split. Entries are held out whole, but similar proteins can land on both sides.
- Assay readouts, sequence databases and other multimodal data.

## Things that went wrong on the way

- Biopython's three-letter table is upper case here, so my first parser returned no residues. A test on crambin caught it.
- Splitting 6 entries by hash gave an empty validation set. The split now ranks entries by hash and holds out the first quarter.
- Dropout drew from the global random state, so a resumed run diverged from an uninterrupted one. Each step now seeds its own draws.
- In bash, `wait` returns early when a trapped signal arrives. The script loops until the trainer has really exited.

Data: structures from the RCSB Protein Data Bank (files in `data/raw`, released under CC0). License: MIT.
