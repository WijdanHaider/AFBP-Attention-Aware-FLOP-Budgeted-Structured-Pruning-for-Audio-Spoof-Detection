# Reproducibility and deployment reporting: manuscript audit

Reviewed manuscript: `AFBP__Attention_Aware_FLOP_Budgeted_Structured_Pruning_for_Audio_Spoof_Detection (8).pdf`.
Section/page references below use that uploaded version, which has 21 PDF pages.

| Requested item | Current evidence | Assessment |
|---|---|---|
| Code | Repository implementation, configurations and reproduction documentation; manuscript Section 7, PDF page 19, gives the repository URL | Available once this payload is uploaded; full end-to-end reproduction was not rerun during packaging |
| Layer-wise retained widths | `measurements/widths/`; actual exports for 42 recorded configurations | Partial for main AFBP: seeds 777/2025 available; main seeds 42/123/2024 still need frozen-checkpoint export |
| Software versions | Section 4.1.1, PDF page 9: Python, PyTorch, torchvision, Torch-Pruning, librosa and FFmpeg; additional recorded versions in `ENVIRONMENT.md` | Adequate reporting; full historical pip lockfile is not available |
| Exact CPU specifications | Section 4.1.4, PDF page 11: Intel Core i9-14900KF and 8 threads; repository adds 24 physical/32 logical cores | Adequate model/thread identification for the request |
| Pruning/calibration costs | Section 4.6, PDF page 16: selection 0.670 s, scoring 7.605 s, FLOP search plus structural pruning 12.384 s; cache load and fine-tuning excluded | Adequate for the explicitly labelled fresh seed-123 reference; not an across-seed average |
| End-to-end latency | Section 4.1.4 states boundaries, batch one, FP32, warmups, 120 recordings and repetitions; Table 6 reports CPU/GPU p50/p95 | Adequately described; dense/AFBP values match archived measurements |
| Peak memory | Section 4.1.4 defines sampled RSS and allocated/reserved CUDA memory; Section 4.6 reports dense/AFBP measurements | Adequately described and consistent with the archive at reported rounding |
| Distributions across utterance lengths | Section 4.6 gives three duration bins; repository now includes per-utterance medians, bin p50/p95, sample counts and CPU/GPU scatter/CDF plots | Distribution reporting is now supported by accessible artifacts, once the updated payload is uploaded |

## Small manuscript clarifications

1. Section 4.6 currently says “The median CPU p50 ...” before listing 16.408,
   18.181 and 21.383 ms for AFBP. Those numbers are means of checkpoint-level
   medians across five seeds, not medians across seeds. Replace the relevant
   sentence with:

   > The mean checkpoint-level CPU p50 was 16.408 ms for AFBP and 21.648 ms for
   > the dense model for utterances shorter than two seconds, 18.181 and
   > 23.666 ms for utterances from two to less than four seconds, and 21.383
   > and 27.566 ms for utterances of four seconds or longer.

2. Add a pointer to the published distribution files:

   > Per-utterance latency summaries, duration-stratified p50/p95 tables and
   > latency-distribution plots are provided in the repository's measurements folder.

3. To make the pruning-cost boundary unambiguous, use:

   > For the fresh seed-123 reference, calibration selection, score computation,
   > and FLOP search plus structural pruning took 0.670, 7.605, and 12.384 s,
   > respectively, excluding feature-cache loading and fine-tuning.

## Remaining width exports

Section 7 promises layer-wise retained widths in the repository. The available
tables support that statement for their explicitly listed configurations, but
do not establish complete five-seed main-AFBP width coverage. Export seeds 42,
123 and 2024 from the original frozen checkpoints using
`tools/export_checkpoint_widths.py`. The original checkpoint hashes are in
`measurements/widths/main_run_coverage.csv`. No retraining, feature cache or audio
is needed. Do not substitute the fresh seed-123 sensitivity structure for the
historical main seed-123 model.

The archived deployment runs record a GPU-process-guard override and unverified
external-process isolation. The supplement preserves those flags; it does not
claim independent proof of an isolated machine. This is a measurement-condition
qualification, separate from whether the requested measurements are reported.

The combined manuscript and updated repository cover the requested reporting
items except for the explicitly missing main-run width exports. This assessment
does not guarantee a reviewer's acceptance or certify full numerical reproduction.
