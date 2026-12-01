# AFBP

### Attention-Aware FLOP-Budgeted Structured Pruning for Audio Spoof Detection

M. Wijdan Haider · Sarmad Rehman · Anoosha Ali · Ali Javed · Hussain Dawood

Research implementation for the accompanying paper. AFBP reduces the cost of an
EfficientNetV2-S spoof detector while preserving its learned utterance-level
attention pooling. It combines gradient sensitivity and attention-weighted
activation variance, ranks channels globally, and searches for a channel budget
that meets a measured FLOP target before structural removal and fine-tuning.

Code and selected reproducibility artifacts are included. Datasets, pretrained
or fine-tuned checkpoints, feature caches and prediction scores are not distributed.
The [recorded measurements](measurements/README.md) are limited to layer widths,
coverage/provenance and a compact checkpoint-level latency/memory summary. Width
coverage is complete for all 60 main pruned method/seed combinations, including
all five main AFBP seeds. The one-off width-recovery script is no longer needed.

## Method

Audio is represented as full-length, 64-bin log-mel spectrograms. A shared
EfficientNetV2-S encodes 64-frame segments, and additive attention combines their
embeddings into one utterance decision. Pruning uses:

- 60% gradient sensitivity and 40% attention-weighted activation variance;
- global average-percentile normalization of each score component;
- measured single-segment FLOPs, with a default reduction target of 37.8859%;
- a retained-width floor of 25% of each eligible layer, with at least 8 channels;
- dependency-aware structural removal through Torch-Pruning;
- 25 epochs of fine-tuning, selecting the checkpoint by development-set AUC.

The proposed method is **AFBP**, implemented as
`matched_flop_global_attention_afbp`. The repository also contains the paper's
internal ablations and external comparison systems, listed below. In the
unweighted ablations, the detector still uses learned attention pooling;
"unweighted" describes the pruning statistics.

## Experiments included in the paper

| Role | Included systems |
|---|---|
| Proposed method | AFBP with attention-weighted statistics and measured-FLOP global selection |
| Unpruned references | Dense attention model; dense attention model with 25 additional training epochs |
| Internal ablations | Fixed unweighted; fixed attention-weighted; global unweighted; explicit uniform moment weights |
| External structured-pruning controls | Fixed-L1, Global-L1, Fixed-SNIP, Global-SNIP and fixed Taylor |
| External architecture reference | Released AASIST-L, obtained separately |
| Sensitivity and compression | Score weights, retained-width floors, natural/balanced calibration, 20%/37.89%/50% FLOP targets |

See [ablations and controls](docs/ABLATIONS_AND_CONTROLS.md) for the exact
paper-to-code mapping and run instructions. The proposed method is the default
experiment; comparison settings are explicitly labelled by their role.

## Repository

| Path | Contents |
|---|---|
| `experiments/` | Data pipeline, detector, pruning methods, dense training and comparison runners |
| `revision/` | Calibration studies, training controls, five-seed extensions, codec evaluation and deployment implementation |
| `configs/` | Portable example configurations |
| `tools/` | Environment capture, standalone deployment benchmarks, width/cost export and latency plots |
| `docs/REPRODUCING.md` | Data preparation and training commands |
| `docs/DEPLOYMENT.md` | Latency boundaries, peak memory, duration distributions and hardware reporting |
| `docs/ENVIRONMENT.md` | Software versions and recorded experimental machine |
| `docs/ARTIFACTS.md` | Generated files and reproducibility coverage |
| `measurements/` | Recorded widths, run coverage, checkpoint latency/memory summary and provenance |

The exact implementation inventory and the four bundled result CSVs are listed
in [CONTENTS.md](CONTENTS.md).

## Installation

The recorded revision environment used **Python 3.11.9**, PyTorch
**2.11.0+cu130**, torchvision **0.26.0+cu130**, and Torch-Pruning **1.6.0**.
Create a Python 3.11 environment and run from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda.txt
```

The CUDA requirements reproduce the recorded RTX 5090 package selection. Other
hardware requires a compatible matched PyTorch/torchvision installation, followed
by `python -m pip install -r requirements.txt`. Record any version changes.
FFmpeg and ffprobe are additionally required for codec experiments.

## Reproduce the main experiment

Obtain the official **ASVspoof 2019 Logical Access** train/dev/eval audio and
protocols separately. See [data preparation](docs/REPRODUCING.md) for the layout.
The commands below use example paths; replace `data/LA` with your data root.
Run these commands from the repository root:

```bash
python run_experiment.py --experiment cache --data-dir data/LA --cache cache/full_mels.pkl
python run_experiment.py --experiment dense --data-dir data/LA --cache cache/full_mels.pkl
python run_experiment.py --experiment afbp --data-dir data/LA --cache cache/full_mels.pkl
```

The dense stage starts from torchvision ImageNet weights, which may be downloaded
on first use. Train/dev partitions determine learning and checkpoint selection;
the held-out evaluation partition is used for final reporting. Regenerated caches
or new runs do not establish identity with the paper's original artifacts.

For baselines, ablations, fresh calibration and the historical five-seed extension,
see [reproduction instructions](docs/REPRODUCING.md). The old extension is an
incremental workflow requiring earlier completed runs; a new clone should start
with the commands above.

## Deployment and reproducibility

See the [measurement definitions and coverage](measurements/README.md).
The repository includes code to generate detailed timing records and plots from
your own benchmarks. Only the compact recorded summary is bundled.

```bash
python tools/capture_environment.py --output outputs/environment.json
# Copy configs/deployment.example.yaml, then fill in your audio/checkpoint paths.
python tools/benchmark.py --config configs/deployment.example.yaml --device cpu --output outputs/deployment_cpu
python tools/benchmark.py --config configs/deployment.example.yaml --device cuda:0 --output outputs/deployment_gpu
python tools/export_artifacts.py --runs outputs --output outputs/reproducibility
python tools/plot_latency.py --root outputs/deployment_cpu --output outputs/latency_by_duration.png
```

The standalone benchmark uses the same deployment implementation as the revision
experiments without requiring historical reports. It produces per-utterance
latencies, p50/p95 summaries, CPU/GPU peak memory and retained convolution widths.
Run benchmarks sequentially on an otherwise idle machine. See
[measurement definitions](docs/DEPLOYMENT.md) before interpreting the numbers.

## Validation

```bash
python tools/check_source.py
python tools/test_tools.py
cd revision
python test_revision.py
python test_finish.py
python test_fresh_study.py
python test_five_seed.py
python test_five_seed_progress.py
```

These lightweight checks do not establish training accuracy or GPU compatibility.
Some additional tests require the installed ML dependencies. The paper's full
training and hardware measurements must be run on the target machine.

## Citation and licensing

Please cite the accompanying paper, **Attention-Aware FLOP-Budgeted Structured
Pruning for Audio Spoof Detection**. The citation metadata will be updated with
the final publication details. See [CITATION.cff](CITATION.cff).

See [LICENSE.md](LICENSE.md) for the current licensing status. The implementation
uses [PyTorch](https://pytorch.org/),
[torchvision](https://github.com/pytorch/vision),
[Torch-Pruning](https://github.com/VainF/Torch-Pruning), and
[librosa](https://librosa.org/). The optional external comparison uses the
[official AASIST implementation](https://github.com/clovaai/aasist).
