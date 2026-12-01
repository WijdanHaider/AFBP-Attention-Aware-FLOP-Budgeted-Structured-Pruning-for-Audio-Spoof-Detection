# Paper ablations and comparison systems

This release follows the comparison groups in the paper's Table 1 and Section
4.1.2. AFBP is the single proposed method. The other listed configurations are
experimental controls. All in-house systems use the learned-attention detector;
unweighted statistics do not mean that attention has been removed from the model.

| Paper label | Role | Code setting |
|---|---|---|
| AFBP (proposed) | Final method | `matched_flop_global_attention_afbp` |
| Dense attention model | Unpruned reference | Dedicated dense stage |
| Dense attention model +25 epochs | Training-duration control | Revision `continuation` |
| Fixed, unweighted | Internal pruning ablation | `afbp` |
| Fixed, attention weighted | Internal pruning ablation | `attention_afbp` |
| Global, unweighted | Internal pruning ablation | `global_afbp` |
| Explicit uniform attention | Internal moment-weighting ablation | Revision `moment_weights: uniform` |
| Fixed-L1 / Global-L1 | External scoring controls | `l1norm` / `global_l1norm` |
| Fixed-SNIP / Global-SNIP | External scoring controls | `snip` / `global_snip` |
| Fixed Taylor | External scoring control | `taylor` |
| Released AASIST-L | External architecture reference | `finish_audio.py` official-source adapter |

The `afbp` and `attention_afbp` identifiers are retained to match the paper's
saved experiment artifacts. They are labelled fixed-allocation ablations here,
not alternative proposed methods. The final AFBP implementation always uses
attention-weighted statistics, global ranking and measured-FLOP budget matching.

## Run the reported comparisons

Run from the repository root, after preparing the official dataset:

```bash
python run_experiment.py --experiment cache --data-dir data/LA --cache cache/full_mels.pkl
python run_experiment.py --experiment main_comparison --data-dir data/LA --cache cache/full_mels.pkl --output outputs
```

`main_comparison` trains/reuses the dense reference, runs the final AFBP method,
the three fixed/global scoring ablations and the five L1/SNIP/Taylor controls.
It runs the five paper seeds sequentially through the preserved experiment runners.
It does not launch the revision-only continuation, uniform or sensitivity studies.

Individual root-level `--experiment` choices are `dense`, `afbp`,
`fixed_unweighted`, `fixed_attention`, `global_unweighted`, `fixed_l1`,
`global_l1`, `fixed_snip`, `global_snip` and `fixed_taylor`. The default is `afbp`.
Add `--print-commands` to inspect the exact commands without starting a run.

Fixed controls remove 40% of eligible channels per layer. Global controls use the
same 37.8859% single-segment FLOP-reduction target, 0.005 absolute tolerance and
minimum retained widths as the final method. The SNIP implementation is a
structured trained-checkpoint adaptation; it is not original unstructured SNIP
at initialization. Taylor uses the squared weight-times-gradient criterion.

## Additional internal controls and sensitivity

The preserved revision manifest includes dense continuation, explicit uniform
moment weights, gradient-only/variance-only/equal-mixture weights, retained-width
floors 0.125/0.50, 20%/50% FLOP targets, natural calibration sizes 160/640/1280 and
balanced calibration with 320 examples per class. See `REPRODUCING.md` for the
revision input layout, provenance requirements and launch commands.

Explicit uniform weights use 1/M_u within each utterance for the pruning moments;
the detector's attention module remains learned. This differs from global
unweighted statistics, which pool sampled segment-spatial evidence using their
original denominator. These controls should not be combined under one label.

Main comparisons use five seeds. The paper's Table 3 sensitivity comparisons use
seed 123 and a fresh reference. The full five-seed queue also contains repeated
control settings used outside that single-seed sensitivity table; keep the scopes
explicit when reporting. The fresh calibration study is not a recovery of
undocumented historical calibration IDs.

## AASIST-L

The repository includes the official-source setup and evaluation adapter in
`revision/finish_audio.py` and `finish_models.py`. The official AASIST repository
and its released AASIST-L checkpoint must be obtained separately; neither is
bundled. `reviewer_finish.py` records the vendor source revision and checkpoint
hash before evaluation. This is one released checkpoint, with no across-seed SD
and no new AASIST training. The native 64,600-sample waveform computation is not
directly equivalent to the CNN's single-segment spectrogram FLOP trace.
