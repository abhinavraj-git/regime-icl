"""Append-only results log. Every number in figures, the report and the project page comes from here."""

from __future__ import annotations

import csv
import fcntl
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
RUNS_CSV = RESULTS / "runs.csv"
CURVES_CSV = RESULTS / "curves.csv"

RUN_FIELDS = [
    "run_id",
    "timestamp",
    "git_commit",
    "git_dirty",
    "device",
    "config",
    "model",
    "seed",
    "steps",
    "wall_time_s",
    "cell",
    "L",
    "n_seq",
    "r2",
    "r2_lo",
    "r2_hi",
    "frac_kalman",
    "fk_lo",
    "fk_hi",
    "collapse",
    "params",
]
CURVE_FIELDS = ["run_id", "model", "curve", "x", "value"]


def git_commit() -> tuple[str, bool]:
    """Short commit hash, and whether code files have uncommitted changes (results/ is ignored)."""
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                    "--",
                    ".",
                    ":(exclude)results",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return h, dirty
    except Exception:
        return "nogit", False


def device_name(torch_device: str = "cpu") -> str:
    if torch_device.startswith("cuda"):
        import torch

        return f"cuda:{torch.cuda.get_device_name(0)}"
    return f"{torch_device}:{platform.machine()}-{platform.system()}"


def new_run_id(model: str) -> str:
    return f"{model}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Append rows; a file lock stops parallel jobs (two GPUs) from interleaving writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        new = f.tell() == 0
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def log_runs(rows: list[dict]) -> None:
    """Append metric rows. Adds timestamp and git info to each row."""
    commit, dirty = git_commit()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for r in rows:
        r = dict(r)
        r.setdefault("timestamp", ts)
        r.setdefault("git_commit", commit)
        r.setdefault("git_dirty", dirty)
        for k in ("r2", "r2_lo", "r2_hi", "frac_kalman", "fk_lo", "fk_hi", "collapse"):
            if k in r and r[k] is not None:
                r[k] = f"{float(r[k]):.6g}"
        out.append(r)
    _append(RUNS_CSV, RUN_FIELDS, out)


def log_curve(run_id: str, model: str, curve: str, xs, values) -> None:
    _append(
        CURVES_CSV,
        CURVE_FIELDS,
        [
            dict(
                run_id=run_id,
                model=model,
                curve=curve,
                x=int(x),
                value=f"{float(v):.6g}",
            )
            for x, v in zip(xs, values)
        ],
    )
