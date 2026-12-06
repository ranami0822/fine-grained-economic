"""条件の直積で実験を回す道具。設計：research/stage1-intent/sim-design.md §7。

使い方：python -m sim.experiment --config <json> --out <csv>
json は {"base": {...}, "axes": {...}, "mechanisms": [...], "seeds": [...]}。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
from dataclasses import fields, replace
from pathlib import Path

from sim.engine import MECHANISMS
from sim.evaluate import evaluate
from sim.scenario import Scenario, active_axes
from sim.world import make_world

PARAMS = [f.name for f in fields(Scenario)]


def _check_names(names) -> None:
    unknown = [n for n in names if n not in PARAMS]
    if unknown:
        raise TypeError(f"未知のパラメータ名: {', '.join(unknown)}（使えるのは {', '.join(PARAMS)}）")


def grid(base: Scenario, axes: dict[str, list]) -> list[Scenario]:
    """axes の各パラメータの値の直積。軸が空なら [base]。"""
    _check_names(axes)
    names = list(axes)
    return [replace(base, **dict(zip(names, vals)))
            for vals in itertools.product(*(axes[n] for n in names))]


def commit_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cell(value):
    return str(value) if isinstance(value, tuple) else value


def run(scenarios: list[Scenario], mechanisms: list[str], seeds: list[int]) -> list[dict]:
    """各 (シナリオ, seed) で world を1回だけ作り、全仕組みに使う。未実装の軸は NotImplementedError のまま上がる。"""
    unknown = [m for m in mechanisms if m not in MECHANISMS]
    if unknown:
        raise ValueError(f"未知の仕組み: {', '.join(unknown)}（使えるのは {', '.join(MECHANISMS)}）")
    commit = commit_hash()
    rows = []
    for sc in scenarios:
        params = {p: _cell(getattr(sc, p)) for p in PARAMS}
        axes = "+".join(active_axes(sc))
        for seed in seeds:
            world = make_world(sc, seed)
            for mech in mechanisms:
                metrics = evaluate(world, sc, MECHANISMS[mech](world, sc, seed),
                                   mechanism=mech, seed=seed)
                rows.append({**params, "active_axes": axes, "mechanism": mech, "seed": seed,
                             **metrics, "commit": commit})
    return rows


def write_csv(rows: list[dict], out: Path) -> None:
    fixed = PARAMS + ["active_axes", "mechanism", "seed"]
    metric_cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in fixed and k != "commit" and k not in metric_cols:
                metric_cols.append(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fixed + metric_cols + ["commit"], restval="")
        w.writeheader()
        w.writerows(rows)


def _tuple(v):
    # json に tuple は無いので、list は tuple に直す（budget_ratio）
    return tuple(v) if isinstance(v, list) else v


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    base_kw = cfg.get("base", {})
    _check_names(base_kw)
    base = Scenario(**{k: _tuple(v) for k, v in base_kw.items()})
    axes = {k: [_tuple(x) for x in v] for k, v in cfg.get("axes", {}).items()}
    rows = run(grid(base, axes), cfg.get("mechanisms", list(MECHANISMS)), cfg.get("seeds", [0]))
    write_csv(rows, args.out)


if __name__ == "__main__":
    main()
