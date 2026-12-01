# Release validation

Checked on 2026-12-01 with local Python 3.14.6 for dependency-free checks. The
recorded experiment environment remains Python 3.11.9 (see ENVIRONMENT.md).

- All 80 packaged Python files parse; local import closure checks pass.
- Tool, revision, finish, fresh-calibration, five-seed, progress and parallel
  suites completed: 65 tests, 59 passed and 6 explicitly skipped because their
  tensor/codec checks require the prepared ML environment.
- All 27 recovered checkpoint hashes match the expected completed-run records.
- Export CSV hashes match the supplied manifest; the recorded model-source hash
  matches the packaged revision/authoritative/models.py.
- Each recovered checkpoint contains exactly the expected 38 eligible targets;
  retained widths and fractions are valid. No earlier width record was replaced.
- Width coverage is complete for all 60 main pruned method/seed combinations.
  Including nine separate sensitivity records gives 69 configurations and 2,622
  layer rows. Main AFBP has all five seeds; fresh seed-123 sensitivity stays separate.
- Four numerical CSVs are bundled, plus provenance metadata. Checkpoint-level
  latency/memory summaries are retained from the previously extracted measurements;
  the removed per-utterance timing files and plots are not required to run code.
- Archive integrity, file hashes, local Markdown links and excluded file types
  were checked. No datasets, checkpoints, predictions, full result archives,
  private download inventories or one-off width-recovery scripts are included.

No new training, clean/codec inference, actual checkpoint loading or CPU/GPU timing
was performed during this integration. Benchmark dispatch checks use synthetic
metadata. The original deployment implementation and its recorded isolation flags
are preserved. Source checks and lightweight tests do not establish numerical
replication or GPU compatibility.

The distribution license remains unselected; final publication identifiers should
be completed when available.
