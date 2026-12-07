"""作り直しのモデル（sim/need.py）の条件の直積で実験を回す道具。設計：sim-design-need.md。

使い方：python -m sim.need_experiment --config <json> --out <csv>
json は {"base": {...}, "axes": {...}, "mechanisms": [...], "seeds": [...]}（sim.experiment と同じ形）。
パラメータは NeedScenario の名前。各 (条件, seed) で世界を1回だけ作り、全仕組みに使う。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import fields, replace
from pathlib import Path

from sim.experiment import commit_hash
from sim.need import NEED_MECHANISMS, NeedScenario, make_need_world, need_evaluate

PARAMS = [f.name for f in fields(NeedScenario)]


def _check_names(names) -> None:
    unknown = [n for n in names if n not in PARAMS]
    if unknown:
        raise TypeError(f"未知のパラメータ名: {', '.join(unknown)}（使えるのは {', '.join(PARAMS)}）")


def grid(base: NeedScenario, axes: dict[str, list]) -> list[NeedScenario]:
    """axes の各パラメータの値の直積。軸が空なら [base]。"""
    _check_names(axes)
    names = list(axes)
    return [replace(base, **dict(zip(names, vals)))
            for vals in itertools.product(*(axes[n] for n in names))]


def run(scenarios: list[NeedScenario], mechanisms: list[str], seeds: list[int]) -> list[dict]:
    unknown = [m for m in mechanisms if m not in NEED_MECHANISMS]
    if unknown:
        raise ValueError(f"未知の仕組み: {', '.join(unknown)}（使えるのは {', '.join(NEED_MECHANISMS)}）")
    commit = commit_hash()
    rows = []
    for sc in scenarios:
        params = {p: getattr(sc, p) for p in PARAMS}
        for seed in seeds:
            world = make_need_world(sc, seed)
            for mech in mechanisms:
                metrics = need_evaluate(world, sc, NEED_MECHANISMS[mech](world, sc, seed), seed)
                rows.append({**params, "mechanism": mech, "seed": seed, **metrics, "commit": commit})
    return rows


def write_csv(rows: list[dict], out: Path) -> None:
    fixed = PARAMS + ["mechanism", "seed"]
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    base_kw = cfg.get("base", {})
    _check_names(base_kw)
    base = NeedScenario(**base_kw)
    rows = run(grid(base, cfg.get("axes", {})), cfg.get("mechanisms", list(NEED_MECHANISMS)),
               cfg.get("seeds", [0]))
    write_csv(rows, args.out)


if __name__ == "__main__":
    main()
