# Public payload inventory

## Implementation

| Path | Purpose |
|---|---|
| `experiments/` | Full-length log-mel data pipeline, learned-attention EfficientNetV2-S, dense training/fine-tuning, metrics and paper pruning methods. Resume/statistics modules are imported by the main runners. |
| `revision/` | Calibration/sensitivity, dense continuation, uniform-moment control, compression targets, five-seed orchestration, codec/AASIST evaluation, attack analysis and deployment. Includes required scheduling/locking/reporting helpers and focused checks. |
| `revision/authoritative/` | Model/data/engine/pruner definitions required by the revision runner and serialized checkpoint module layout; retained for compatibility. |
| `tools/` | Standalone benchmark, environment capture, generated width/cost export, latency plotting, source checks and focused tool tests. |
| `configs/` | Portable machine/deployment examples and the paper experiment settings. |
| `docs/` | Installation/protocol, method mappings, reproduction commands, deployment definitions and validation limits. |
| `run_experiment.py` | Entry point for cache, dense, AFBP and the reported fixed/global comparisons; defaults to the five main seeds |
| `.github/workflows/source-check.yml` | Lightweight source and regression checks |

## Pruning implementation mapping

| Paper system | Implementation under `experiments/pruners/` |
|---|---|
| Proposed AFBP (measured-FLOP global selection) | `matched_global_afbp.py`, using `global_attention_afbp.py` and `attention_afbp.py` |
| Global unweighted / uniform-moment control | `matched_global_afbp.py`; explicit uniform moments are configured by the revision runner |
| Fixed unweighted / fixed attention-weighted | `afbp.py` / `attention_afbp.py` |
| Global-L1 / Global-SNIP | `global_score_baselines.py` |
| Fixed-L1 / Fixed-SNIP / fixed Taylor | `l1_norm.py` / `snip.py` / `taylor.py` |
| Dependency graph, registration and shared helpers | `base.py`, `__init__.py` and the method modules above |

The corresponding definitions under `revision/authoritative/pruners/` are kept because the historical revision workflow loads that source tree.

## Bundled numerical results

Exactly four CSVs are included:

- `measurements/widths/recorded_layer_widths.csv`: 2,622 rows across 69 configurations.
- `measurements/widths/recorded_run_coverage.csv`: 69 coverage/configuration records, including all 60 main pruned method/seed combinations.
- `measurements/widths/afbp_main_retained_widths.csv`: 38 main-AFBP layers across all five seeds.
- `measurements/latency/checkpoint_summary.csv`: 50 checkpoint/device p50/p95 and memory summaries.

`measurements/provenance.json` contains source hashes and verification metadata. No EER/AUC, codec, attack-specific or sensitivity performance result tables are bundled. Their implementations generate results when run.

## Excluded material

Audio, checkpoints/weights, caches, predictions, training logs, full experiment archives, per-utterance timing files, duration-bin tables, rendered plots, private download inventories, one-off width-recovery code and redundant export tables are excluded.

## Remaining release metadata

The authors still need to select a distribution license and add final publication identifiers when available. Full training/inference/hardware runs were not repeated during packaging; see `docs/VALIDATION.md`.

## Exact file inventory

- [.gitattributes](.gitattributes)
- [.github/workflows/source-check.yml](.github/workflows/source-check.yml)
- [.gitignore](.gitignore)
- [CITATION.cff](CITATION.cff)
- [configs/deployment.example.yaml](configs/deployment.example.yaml)
- [configs/finish.example.yaml](configs/finish.example.yaml)
- [configs/machine.example.yaml](configs/machine.example.yaml)
- [configs/paper_experiments.yaml](configs/paper_experiments.yaml)
- [CONTENTS.md](CONTENTS.md)
- [docs/ABLATIONS_AND_CONTROLS.md](docs/ABLATIONS_AND_CONTROLS.md)
- [docs/ARTIFACTS.md](docs/ARTIFACTS.md)
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)
- [docs/REPRODUCING.md](docs/REPRODUCING.md)
- [docs/VALIDATION.md](docs/VALIDATION.md)
- [experiments/build_full_mel_cache.py](experiments/build_full_mel_cache.py)
- [experiments/config.py](experiments/config.py)
- [experiments/data.py](experiments/data.py)
- [experiments/engine.py](experiments/engine.py)
- [experiments/metrics.py](experiments/metrics.py)
- [experiments/models.py](experiments/models.py)
- [experiments/pruners/__init__.py](experiments/pruners/__init__.py)
- [experiments/pruners/afbp.py](experiments/pruners/afbp.py)
- [experiments/pruners/attention_afbp.py](experiments/pruners/attention_afbp.py)
- [experiments/pruners/base.py](experiments/pruners/base.py)
- [experiments/pruners/global_attention_afbp.py](experiments/pruners/global_attention_afbp.py)
- [experiments/pruners/global_score_baselines.py](experiments/pruners/global_score_baselines.py)
- [experiments/pruners/l1_norm.py](experiments/pruners/l1_norm.py)
- [experiments/pruners/matched_global_afbp.py](experiments/pruners/matched_global_afbp.py)
- [experiments/pruners/snip.py](experiments/pruners/snip.py)
- [experiments/pruners/taylor.py](experiments/pruners/taylor.py)
- [experiments/reporting.py](experiments/reporting.py)
- [experiments/resume_colab_experiment.py](experiments/resume_colab_experiment.py)
- [experiments/run_attention_aware_afbp_experiment.py](experiments/run_attention_aware_afbp_experiment.py)
- [experiments/run_attention_pooling_experiment.py](experiments/run_attention_pooling_experiment.py)
- [experiments/run_colab_stats_resumable.py](experiments/run_colab_stats_resumable.py)
- [experiments/run_comparison_with_seeds_stats_analysis.py](experiments/run_comparison_with_seeds_stats_analysis.py)
- [experiments/run_full_utterance_pruners.py](experiments/run_full_utterance_pruners.py)
- [experiments/run_global_attention_afbp_experiment.py](experiments/run_global_attention_afbp_experiment.py)
- [experiments/stats_analysis.py](experiments/stats_analysis.py)
- [experiments/validate_attention_aware_afbp.py](experiments/validate_attention_aware_afbp.py)
- [experiments/validate_attention_pooling.py](experiments/validate_attention_pooling.py)
- [experiments/validate_global_attention_afbp.py](experiments/validate_global_attention_afbp.py)
- [experiments/validate_global_snip_l1.py](experiments/validate_global_snip_l1.py)
- [experiments/validate_matched_global_ablation.py](experiments/validate_matched_global_ablation.py)
- [LICENSE.md](LICENSE.md)
- [measurements/latency/checkpoint_summary.csv](measurements/latency/checkpoint_summary.csv)
- [measurements/provenance.json](measurements/provenance.json)
- [measurements/README.md](measurements/README.md)
- [measurements/widths/afbp_main_retained_widths.csv](measurements/widths/afbp_main_retained_widths.csv)
- [measurements/widths/recorded_layer_widths.csv](measurements/widths/recorded_layer_widths.csv)
- [measurements/widths/recorded_run_coverage.csv](measurements/widths/recorded_run_coverage.csv)
- [README.md](README.md)
- [requirements-cuda.txt](requirements-cuda.txt)
- [requirements.txt](requirements.txt)
- [revision/authoritative/config.py](revision/authoritative/config.py)
- [revision/authoritative/data.py](revision/authoritative/data.py)
- [revision/authoritative/engine.py](revision/authoritative/engine.py)
- [revision/authoritative/metrics.py](revision/authoritative/metrics.py)
- [revision/authoritative/models.py](revision/authoritative/models.py)
- [revision/authoritative/pruners/__init__.py](revision/authoritative/pruners/__init__.py)
- [revision/authoritative/pruners/afbp.py](revision/authoritative/pruners/afbp.py)
- [revision/authoritative/pruners/attention_afbp.py](revision/authoritative/pruners/attention_afbp.py)
- [revision/authoritative/pruners/base.py](revision/authoritative/pruners/base.py)
- [revision/authoritative/pruners/global_attention_afbp.py](revision/authoritative/pruners/global_attention_afbp.py)
- [revision/authoritative/pruners/global_score_baselines.py](revision/authoritative/pruners/global_score_baselines.py)
- [revision/authoritative/pruners/l1_norm.py](revision/authoritative/pruners/l1_norm.py)
- [revision/authoritative/pruners/matched_global_afbp.py](revision/authoritative/pruners/matched_global_afbp.py)
- [revision/authoritative/pruners/snip.py](revision/authoritative/pruners/snip.py)
- [revision/authoritative/pruners/taylor.py](revision/authoritative/pruners/taylor.py)
- [revision/calibration.py](revision/calibration.py)
- [revision/evaluate.py](revision/evaluate.py)
- [revision/finish_analysis.py](revision/finish_analysis.py)
- [revision/finish_audio.py](revision/finish_audio.py)
- [revision/finish_benchmark.py](revision/finish_benchmark.py)
- [revision/finish_core.py](revision/finish_core.py)
- [revision/finish_models.py](revision/finish_models.py)
- [revision/five_seed.py](revision/five_seed.py)
- [revision/five_seed_artifacts.py](revision/five_seed_artifacts.py)
- [revision/five_seed_collect.py](revision/five_seed_collect.py)
- [revision/five_seed_plan.py](revision/five_seed_plan.py)
- [revision/five_seed_progress.py](revision/five_seed_progress.py)
- [revision/five_seed_reports.py](revision/five_seed_reports.py)
- [revision/fresh_calibration.py](revision/fresh_calibration.py)
- [revision/locking.py](revision/locking.py)
- [revision/manifest.py](revision/manifest.py)
- [revision/parallel_runner.py](revision/parallel_runner.py)
- [revision/parallel_schedule.py](revision/parallel_schedule.py)
- [revision/parallel_workers.py](revision/parallel_workers.py)
- [revision/reviewer_finish.py](revision/reviewer_finish.py)
- [revision/run.py](revision/run.py)
- [revision/scheduling.py](revision/scheduling.py)
- [revision/test_finish.py](revision/test_finish.py)
- [revision/test_five_seed.py](revision/test_five_seed.py)
- [revision/test_five_seed_progress.py](revision/test_five_seed_progress.py)
- [revision/test_fresh_study.py](revision/test_fresh_study.py)
- [revision/test_parallel.py](revision/test_parallel.py)
- [revision/test_revision.py](revision/test_revision.py)
- [run_experiment.py](run_experiment.py)
- [tools/benchmark.py](tools/benchmark.py)
- [tools/capture_environment.py](tools/capture_environment.py)
- [tools/check_source.py](tools/check_source.py)
- [tools/export_artifacts.py](tools/export_artifacts.py)
- [tools/plot_latency.py](tools/plot_latency.py)
- [tools/test_tools.py](tools/test_tools.py)
- [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)
