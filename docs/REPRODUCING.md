# Reproducing experiments

## Dataset and preprocessing

Download ASVspoof 2019 LA separately under its applicable terms. Expected layout:

```text
data/LA/
  ASVspoof2019_LA_train/flac/
  ASVspoof2019_LA_dev/flac/
  ASVspoof2019_LA_eval/flac/
  ASVspoof2019_LA_cm_protocols/
    ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019.LA.cm.dev.trl.txt
    ASVspoof2019.LA.cm.eval.trl.txt
```

The expected official partitions contain 25,380 training, 24,844 development and
71,237 evaluation utterances. Labels use spoof=1 and bona fide=0; larger detector
scores indicate spoof. Use official partitions without redistributing audio.

Feature extraction uses mono 16 kHz audio, 64 mel bins, FFT size 512, hop 256, and
`librosa.power_to_db(ref=np.max)`. Full-utterance evaluation uses 64-frame segments,
hop 64 and segment-forward batches of 64. Training samples four segments per
utterance using stratified random bins. Attention hidden dimension is 128.
The cache builder retains full-length features; the legacy one-second path is a
different protocol and should not replace the paper's full-utterance path.

## Main method and comparison methods

Use the README commands to generate the cache, train five dense seeds and prune
the final method. Dense training uses batch size 32, 25 epochs and learning rate
1e-3; fine-tuning uses 25 epochs and 1e-5. The experiment engine uses AdamW and
development-AUC checkpoint selection. See the saved configurations for the full
optimizer settings. Default calibration uses 20 batches of 32 training utterances.

Run the following from `experiments/` after dense training:

```bash
# Original fixed-allocation pruning criteria on the learned-attention detector.
python run_attention_pooling_experiment.py --stage pruners --results-dir ../outputs/dense --data-dir ../data/LA --full-feature-cache ../cache/full_mels.pkl --pruners afbp snip taylor l1norm --seeds 42 123 2024 777 2025
# Fixed-allocation attention-aware score.
python run_attention_aware_afbp_experiment.py --source-results-dir ../outputs/dense --results-dir ../outputs/attention_fixed --data-dir ../data/LA --full-feature-cache ../cache/full_mels.pkl --seeds 42 123 2024 777 2025
# Global allocation without explicit attention weighting in pruning statistics.
python run_global_attention_afbp_experiment.py --source-results-dir ../outputs/dense --results-dir ../outputs/global_unweighted --data-dir ../data/LA --full-feature-cache ../cache/full_mels.pkl --method global_afbp --seeds 42 123 2024 777 2025
# Replace --method with global_snip or global_l1norm for global score controls.
```

| Paper description | Code identifier |
|---|---|
| Final AFBP | `matched_flop_global_attention_afbp` |
| Global unweighted control | `global_afbp` |
| Fixed unweighted internal ablation | `afbp` |
| Fixed attention-weighted internal ablation | `attention_afbp` |
| Global SNIP / Global L1 | `global_snip` / `global_l1norm` |
| Fixed-allocation SNIP / Taylor / L1 | `snip` / `taylor` / `l1norm` |

SNIP is a structured adaptation of connection sensitivity, not an execution of
the original unstructured SNIP algorithm. All comparisons retain their explicit
pruning scope and allocation policy. FLOPs are measured as 2 x MACs for one
64-frame segment; they are not full-utterance or end-to-end operation counts.

## Revision studies and exact provenance

`revision/authoritative/` preserves the source definitions used by the revision
runner and by serialized project models. Keep its module layout unchanged.
Copy `configs/machine.example.yaml` to `revision/machine.yaml`, then fill all paths.
The revision runner expects original dense/final/global inputs for the first
three seeds; they are deliberately absent from this release.

From `revision/`:

```bash
python run.py manifest
python run.py validate --config machine.yaml
python run.py launch --config machine.yaml --resume-interrupted --skip-completed
```

This is the historical **26-run** manifest, including original three-seed controls,
two additional dense seeds and sensitivity studies. It is not a fresh five-seed
all-method runner. Its old calibration-size runs require historical evidence.
For the separately documented fresh study use:

```bash
python run.py manifest --study fresh-calibration
python run.py validate --config machine.yaml --study fresh-calibration
python run.py launch --config machine.yaml --study fresh-calibration --resume-interrupted --skip-completed
```

The fresh study deliberately checks the original seed-123 dense checkpoint hash.
A newly trained checkpoint will not pass this identity requirement. It must be
treated as a new experiment with its own documented reference, not presented as
recovered historical evidence. Fresh calibration sizes are 160/640/1280; recorded
IDs and crop positions establish the nested comparison. Sensitivity is exploratory
and uses seed 123; main comparisons use seeds 42, 123, 2024, 777 and 2025.

`five_seed.py` extends matching completed runs and refuses missing original dense
dependencies. It requires the completed revision directories listed under
`evaluation.revision_roots`. The agreed extension schedules 22 new fine-tuning jobs
only when the earlier 48 of 70 model/seed slots already exist. Supply your own earlier checkpoints using the documented paths. No private
checkpoint downloader or numerical result backfill is distributed.

## Codec robustness and the external reference

`reviewer_finish.py`, `finish_audio.py` and `finish_models.py` implement the codec
study. Copy `configs/finish.example.yaml` and configure original audio, base YAML,
and separate report/work/vendor directories. Use `python reviewer_finish.py --help`
for its staged validation, pilot and launch commands. Its queue enforces a
persisted one-day study budget; a new study requires new directories.

Primary robustness uses a fixed 12,000-utterance subset (6,000 genuine and 6,000
spoof, attack-stratified), with clean, MP3 32/64 kbps and Opus 16/32 kbps conditions.
The supported smaller fallback is 6,000. Clean subset scores must be recomputed
on exactly the same IDs used by codec conditions. Freeze and preserve selection
manifests before comparing models. `five_seed_reports.py` reuses the original
`execution_config.json` and manifests; it cannot run from a new clone alone.

The optional AASIST-L reference uses the official released checkpoint, obtained
separately. It is a single-checkpoint reference, not five independent training
seeds. Native inputs use 64,600 samples, truncate longer recordings and repeat-pad
shorter ones. Preserve the vendor revision, configuration and checkpoint hash.

## Reproducibility limits

Source reproducibility does not imply bitwise reproduction across GPU, driver,
library or scheduling changes. Historical input hashes, recorded calibration
crops, complete checkpoint identities and measured outputs are not replaced by
running a command with the same seed. This release contains code and protocol
documentation; numerical replication still requires the data, compute and outputs.
