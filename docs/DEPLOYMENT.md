# Deployment measurements

Run `tools/benchmark.py` from the root, using a filled copy of the example YAML.
No training, feature cache, historical result directory or evaluation scores are
needed. Official labelled eval protocols, raw evaluation FLACs and your own trusted
project checkpoints are required. Keep the original class/module definitions for
full-model deserialization. Pickle checkpoints must come from a trusted source.

The launcher inspects audio metadata, selects 120 evenly spaced utterances from
the duration-sorted official evaluation set, and persists a common sample and
protocol hash. It then launches one new process per model. Every worker uses batch
size one, FP32, 5 warmups and 3 repetitions per utterance by default, with 8 CPU
threads. Run CPU and CUDA commands sequentially after other work has stopped.

Two modes are reported:

| Mode | Timed boundary |
|---|---|
| `cached_feature_forward` | Model forward and score retrieval from prepared inputs already on device; transfer recorded separately |
| `waveform_to_decision` | File open/decode, log-mel extraction, segmentation, transfer, model forward, aggregation and score retrieval |

CUDA operations are synchronized for timing. OS page caching is uncontrolled,
so these are repeated-file measurements, not cold-disk latency. Per-utterance
latency is the median across repetitions. p50 and p95 are percentiles across
those utterance medians. Five-seed reporting then averages checkpoint-level
percentiles, with sample SD across checkpoints where reported. Repeated utterance
timings are not independent training seeds.

`utterances.csv` contains duration, segment count, repetition, mode, decode time,
feature time, transfer time, inference time, total time and real-time factor.
`tools/plot_latency.py` produces a duration-versus-latency scatter plot and an
empirical CDF. Individual timing modes have different component columns; blank
fields are expected. The raw distribution should accompany summary percentiles.

CPU peak memory is process RSS sampled every 5 ms from before model load through
both timing modes; it can miss briefer peaks. The baseline and peak increase are
also reported. CUDA peak allocated and reserved bytes come from PyTorch allocator
statistics; these are not whole-system VRAM measurements. Complexity profiling is
outside the latency/memory measurement boundaries.

The existing benchmark rejects detected foreign GPU compute processes. Query
availability, desktop graphics and operating-system work limit what this guard
can establish. An idle machine should be an operator condition; preserve the
reported query instead of silently disabling the guard.

## Retained widths and pruning/calibration costs

`tools/export_artifacts.py` extracts each revision run's `pruning.json` and
`stage_timing.json` into CSVs without loading model weights. `tools/benchmark.py`
also exports the actual input/output widths of every convolution in each loaded
checkpoint, so dependency-propagated changes are visible.

Calibration selection/materialization, score computation or cache load, and FLOP
search plus structural pruning are separate cost stages. Cached scoring is not a
fresh score-computation measurement. Retain the cache-reuse flag and checkpoint/
calibration provenance. Earlier experiment runners do not all record the same
cost fields; missing historical costs should remain missing, not be estimated.

Selected recorded widths and a compact checkpoint-level latency/memory summary
are included under `../measurements/`. All 60 main pruned method/seed combinations
have recorded widths. The frozen-checkpoint inspection completed the 27 formerly
missing exports; its provenance is documented in `measurements/README.md`.
Calibration/pruning costs remain reported in the manuscript and are exported for
new runs by `tools/export_artifacts.py`.
