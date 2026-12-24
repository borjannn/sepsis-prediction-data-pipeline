"""Run records: every run writes its own results/<run_id>/run.json (docs/mining/PLAN.md §6.4).

One file per run, so several people can run experiments at once without conflicts.
"""

import json
import platform
import secrets
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from sepsis_mining.config import RESULTS, ROOT, config_hash

PACKAGES = ("numpy", "polars", "scipy", "scikit-learn", "statsmodels", "lightgbm", "pymc")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_state() -> dict[str, Any]:
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src", "configs", "third_party")),
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return value.relative_to(ROOT).as_posix() if value.is_relative_to(ROOT) else str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass
class Run:
    name: str
    config: dict[str, Any]
    data_version: str | None
    seed: int
    run_id: str
    out_dir: Path
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)

    def artifact(self, path: Path) -> Path:
        self.artifacts.append(path)
        return path


@contextmanager
def start_run(
    name: str,
    config: dict[str, Any],
    *,
    data_version: str | None = None,
    seed: int = 0,
    results_dir: Path = RESULTS,
):
    """Create a run folder and write run.json when the block ends (also when it fails)."""
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{name}_{secrets.token_hex(2)}"
    out_dir = results_dir / run_id
    out_dir.mkdir(parents=True)
    run = Run(name, config, data_version, seed, run_id, out_dir)
    record = {
        "run_id": run_id,
        "name": name,
        "started_at": datetime.now(UTC).isoformat(),
        **git_state(),
        "config": config,
        "config_hash": config_hash(to_jsonable(config)),
        "data_version": data_version,
        "seed": seed,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
    }
    start, status = time.perf_counter(), "failed"
    try:
        yield run
        status = "success"
    finally:
        record |= {
            "status": status,
            "seconds": round(time.perf_counter() - start, 1),
            "metrics": to_jsonable(run.metrics),
            "artifacts": to_jsonable(run.artifacts),
        }
        (out_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def collect_runs(results_dir: Path = RESULTS) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*/run.json"))]
