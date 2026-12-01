"""Create a compact, verifiable ZIP of experiment results.

Paths supplied to ``--include`` are glob patterns relative to ``--source-dir``.
When no patterns are supplied, a publication-oriented default collects design
metadata, metrics, reports, statistics, and prediction archives while omitting
large model checkpoints.  Use ``--include-models`` only when checkpoint export
is intentionally required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

try:
    from tqdm.auto import tqdm
except ImportError:  # The exporter itself otherwise uses only the standard library.
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_PATTERNS = (
    "EXPERIMENT_DESIGN.json",
    "MATCHED_GLOBAL_SUITE.json",
    "colab_environment.json",
    "comparison_master.csv",
    "comparison_master.json",
    "comparison_seed_aggregate.csv",
    "comparison_seed_aggregate.json",
    "SUMMARY.md",
    "stats_ci.csv",
    "stats_ci.json",
    "stats_paired.csv",
    "stats_paired.json",
    "STATS_SUMMARY.md",
    "**/roc_preds.npz",
    "**/metrics.json",
    "stats_parts/**/*_complete.json",
)

MODEL_PATTERNS = ("**/*.pth", "**/*.pt")
ALREADY_COMPRESSED = {
    ".npz", ".pth", ".pt", ".pkl", ".zip", ".gz", ".png", ".jpg", ".jpeg"
}
MANIFEST_NAME = "_EXPORT_MANIFEST.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_matches(
    source_dir: Path,
    patterns: Iterable[str],
    output_zip: Path,
    strict: bool,
) -> list[Path]:
    matches = set()
    unmatched = []
    output_resolved = output_zip.resolve()
    for pattern in patterns:
        pattern_path = Path(pattern)
        if pattern_path.is_absolute():
            raise ValueError(
                f"Include patterns must be relative to --source-dir: {pattern!r}"
            )
        current = [path for path in source_dir.glob(pattern) if path.is_file()]
        if not current:
            unmatched.append(pattern)
        for path in current:
            if path.resolve() != output_resolved and not path.name.endswith(".writing"):
                matches.add(path.resolve())
    if strict and unmatched:
        raise FileNotFoundError(f"Patterns matched no files: {unmatched}")
    return sorted(matches, key=lambda path: path.relative_to(source_dir).as_posix())


def _manifest(source_dir: Path, patterns: Sequence[str], files: Sequence[Path]) -> dict:
    entries = []
    for path in files:
        entries.append(
            {
                "path": path.relative_to(source_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(source_dir),
        "include_patterns": list(patterns),
        "file_count": len(entries),
        "total_uncompressed_bytes": sum(item["size_bytes"] for item in entries),
        "files": entries,
    }


def create_results_zip(
    source_dir: Path,
    output_zip: Path,
    include_patterns: Sequence[str] | None = None,
    include_models: bool = False,
    strict: bool = False,
    dry_run: bool = False,
) -> list[Path]:
    source_dir = source_dir.resolve()
    output_zip = output_zip.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {source_dir}")
    if output_zip.suffix.lower() != ".zip":
        raise ValueError("--output-zip must end in .zip")

    patterns = list(include_patterns or DEFAULT_PATTERNS)
    if include_models:
        patterns.extend(MODEL_PATTERNS)
    patterns = list(dict.fromkeys(patterns))
    files = _resolve_matches(source_dir, patterns, output_zip, strict)
    if not files:
        raise FileNotFoundError("No files matched the requested export patterns")

    total_gib = sum(path.stat().st_size for path in files) / 1024**3
    print(f"Export source: {source_dir}", flush=True)
    print(f"Selected files: {len(files)} ({total_gib:.2f} GiB before ZIP)", flush=True)
    for path in files:
        print(f"  {path.relative_to(source_dir).as_posix()}", flush=True)
    if dry_run:
        print("Dry run complete; no ZIP was written.", flush=True)
        return files

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_zip.with_name(output_zip.name + ".writing")
    manifest = _manifest(source_dir, patterns, files)
    try:
        with ZipFile(temporary, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path in tqdm(files, desc="Creating results ZIP", unit="file"):
                compression = ZIP_STORED if path.suffix.lower() in ALREADY_COMPRESSED else ZIP_DEFLATED
                archive.write(
                    path,
                    arcname=path.relative_to(source_dir).as_posix(),
                    compress_type=compression,
                )
            archive.writestr(
                MANIFEST_NAME,
                json.dumps(manifest, indent=2),
                compress_type=ZIP_DEFLATED,
            )
        os.replace(temporary, output_zip)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(
        f"Saved: {output_zip} ({output_zip.stat().st_size / 1024**3:.2f} GiB)",
        flush=True,
    )
    print(
        f"The ZIP contains {MANIFEST_NAME} with SHA-256 checksums for every file.",
        flush=True,
    )
    return files


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help=(
            "Relative file/glob patterns. If omitted, metrics, reports, stats, "
            "manifests, and prediction archives are exported."
        ),
    )
    parser.add_argument(
        "--include-models",
        action="store_true",
        help="Also include .pth/.pt checkpoints; these can make the ZIP very large.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any requested pattern matches no file.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    create_results_zip(
        args.source_dir,
        args.output_zip,
        include_patterns=args.include,
        include_models=args.include_models,
        strict=args.strict,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
