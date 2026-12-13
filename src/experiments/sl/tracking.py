"""The structured log of one SL run: each record a line of
``<run_dir>/telemetry/<stream>.jsonl``, and with a W&B project the same scalars in a
W&B run (``WANDB_MODE=offline`` writes it under ``<run_dir>/wandb`` for a later
``wandb sync``). The tracker reads no random number generator."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.data.io import jsonable


class Tracker:
    """``log(stream, record)``: one JSON line of ``stream``; its finite numbers also
    go to W&B as ``<stream>/<key>`` at the tracker's ``step`` (the training steps of
    the run so far, over every phase). ``table(name, rows)`` writes
    ``telemetry/<name>.json`` and a W&B table."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        config: Mapping[str, Any],
        project: str | None = None,
        group: str | None = None,
    ):
        self.root = Path(run_dir) / "telemetry"
        if self.root.is_dir() and any(self.root.iterdir()):
            # a failed attempt of the run: its records move aside, the new start alone
            # is in ``telemetry/``
            attempt = 1 + sum(1 for p in Path(run_dir).glob("telemetry_attempt*"))
            self.root.rename(Path(run_dir) / f"telemetry_attempt{attempt}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.wandb = None
        if project is not None:
            import wandb

            self.wandb = wandb.init(
                project=project, name=run_id, group=group,
                dir=str(run_dir), config=jsonable(dict(config)),
            )  # fmt: skip

    def log(self, stream: str, record: Mapping[str, Any]) -> None:
        line = jsonable({"step": self.step, **record})
        with (self.root / f"{stream}.jsonl").open("a") as handle:
            handle.write(json.dumps(line) + "\n")
        if self.wandb is not None:
            scalars = {
                f"{stream}/{k}": v for k, v in line.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and k != "step"
            }  # fmt: skip
            self.wandb.log(scalars, step=self.step)

    def table(self, name: str, rows: list[Mapping[str, Any]]) -> None:
        (self.root / f"{name}.json").write_text(json.dumps(jsonable(rows)))
        if self.wandb is not None and rows:
            import wandb

            columns = list(rows[0])
            data = [[r[c] for c in columns] for r in rows]
            self.wandb.log(
                {name: wandb.Table(columns=columns, data=data)}, step=self.step
            )

    def summary(self, values: Mapping[str, Any]) -> None:
        (self.root / "summary.json").write_text(json.dumps(jsonable(dict(values))))
        if self.wandb is not None:
            self.wandb.summary.update(jsonable(dict(values)))

    def close(self, failed: bool = False) -> None:
        if self.wandb is not None:
            self.wandb.finish(exit_code=1 if failed else 0)
            self.wandb = None
