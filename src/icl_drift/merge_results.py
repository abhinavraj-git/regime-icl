"""Merge result CSVs downloaded from Kaggle into the local results/ folder.

For each given file (runs.csv / curves.csv), appends every row whose key is not already
present in results/<same name>. Key: (run_id, cell) for runs.csv, (run_id, curve, x) for
curves.csv -- one checkpoint (one run_id) is evaluated on many cells and in several tests.
Headers must match exactly.
Safe to run twice: the second run appends nothing.

    python -m icl_drift.merge_results ~/Downloads/runs.csv ~/Downloads/curves.csv --dry-run
    python -m icl_drift.merge_results ~/Downloads/runs.csv ~/Downloads/curves.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
KEYS = {"runs.csv": ("run_id", "cell"), "curves.csv": ("run_id", "curve", "x")}


def _read(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def _ends_with_newline(path: Path) -> bool:
    if path.stat().st_size == 0:
        return True
    with path.open("rb") as f:
        f.seek(-1, 2)
        return f.read(1) == b"\n"


def merge_file(src: Path, dst: Path, dry_run: bool) -> int:
    if not dst.exists():
        raise SystemExit(f"local file not found: {dst}")

    src_header, src_rows = _read(src)
    dst_header, dst_rows = _read(dst)

    if src_header != dst_header:
        only_src = [c for c in src_header if c not in dst_header]
        only_dst = [c for c in dst_header if c not in src_header]
        raise SystemExit(
            f"header mismatch for {dst.name}\n"
            f"  only in downloaded: {only_src}\n  only in local: {only_dst}\n"
            f"  (or same columns in a different order)"
        )
    cols = KEYS.get(dst.name, ("run_id",))
    missing = [c for c in cols if c not in src_header]
    if missing:
        raise SystemExit(f"{src.name} has no {missing} column")
    ki = [src_header.index(c) for c in cols]
    k = src_header.index("run_id")
    key = lambda r: tuple(r[i] for i in ki)
    for i, r in enumerate(src_rows):
        if len(r) != len(src_header):
            raise SystemExit(
                f"{src.name} row {i + 2} has {len(r)} fields, expected {len(src_header)}"
            )

    local_keys = {key(r) for r in dst_rows}
    new_rows = [r for r in src_rows if key(r) not in local_keys]
    new_ids = Counter(r[k] for r in new_rows)

    print(
        f"{dst.name}: downloaded {len(src_rows)} rows | local {len(dst_rows)} rows | "
        f"new {len(new_rows)} rows from {len(new_ids)} run_ids"
    )
    by_prefix = Counter(rid.rsplit("-", 2)[0] for rid in new_ids)
    for prefix, n in sorted(by_prefix.items()):
        print(f"    {prefix:<24} {n} run_ids")

    if dry_run or not new_rows:
        print("    (dry run, nothing written)" if dry_run else "    (nothing to add)")
        return len(new_rows)

    with dst.open("a", newline="") as f:
        if not _ends_with_newline(dst):
            f.write("\n")
        csv.writer(f, lineterminator="\n").writerows(new_rows)
    print(f"    appended -> {dst}  (now {len(dst_rows) + len(new_rows)} rows)")
    return len(new_rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "files", nargs="+", type=Path, help="downloaded CSVs, named like the local ones"
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be added, write nothing",
    )
    args = ap.parse_args()

    for src in args.files:
        src = src.expanduser()
        merge_file(src, RESULTS_DIR / src.name, args.dry_run)


if __name__ == "__main__":
    main()
