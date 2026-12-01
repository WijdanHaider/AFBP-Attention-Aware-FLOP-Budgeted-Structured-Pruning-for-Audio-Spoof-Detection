# Reproducibility artifacts

| Requirement | Implementation / generated artifact |
|---|---|
| Training and preprocessing | `experiments/data.py`, `models.py`, `engine.py`, dedicated attention runner |
| Final pruning algorithm | `pruners/attention_afbp.py`, `global_attention_afbp.py`, `matched_global_afbp.py` |
| Seeds and sensitivity settings | `revision/manifest.py`, `fresh_calibration.py`, `five_seed_plan.py` |
| Calibration identity | Per-run `calibration.json`, recorded IDs, labels, crop starts and hashes |
| Exact run/software provenance | `configuration.json`, `environment.json`, input and code SHA-256 records |
| Layer-wise original/retained target widths | Per-run `pruning.json`; exported `retained_widths.csv` |
| All convolution widths | Standalone benchmark `convolution_widths.csv` |
| Pruning/calibration costs | `stage_timing.json`; exported `pruning_costs.csv` |
| CPU/GPU specifications | `docs/ENVIRONMENT.md`; new `capture_environment.py` output |
| End-to-end latency / peak memory | Benchmark `report.json` |
| Length-dependent latency / distributions | Benchmark `utterances.csv`; `plot_latency.py` |
| Fixed codec subset and conditions | `finish_core.py`, `finish_audio.py`, frozen subset manifests |
| Saved predictions and metrics | Generated on execution; excluded from this release |

The artifact column describes generated outputs. Selected recorded widths and
a compact deployment summary are bundled in `measurements/`; its README and
coverage table describe all 60 main pruned method/seed combinations and the
separate seed-123 sensitivity records. Model weights,
datasets, cache files, full archived results, private download inventories and
user credentials are deliberately absent.

`SOURCE_MANIFEST.json` identifies the packaged source and its SHA-256 hashes.
`docs/VALIDATION.md` records release checks, including what was not run. Optional
statistical-analysis code is included; its availability does not imply that every
test it supports was used in the paper.
