"""実験の CSV を、条件×仕組みごとに seed で平均して Markdown の表にする。

使い方: python research/stage1-intent/results/summarize.py <config.json> <result.csv> [指標 ...]
表の各セルは「平均 ± 1.96×標準誤差」（seed 間のばらつき）。値の解釈は書かない（数値だけ）。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict

DEFAULT_METRICS = ["efficiency", "efficiency_within_budget", "n_trades",
                   "low_budget_trade_rate", "buyer_utility_mean"]


def summarize(config_path: str, csv_path: str, metrics: list[str]) -> str:
    cfg = json.load(open(config_path, encoding="utf-8"))
    keys = list(cfg["axes"])
    mechs = cfg["mechanisms"]
    cells: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    order: list[tuple] = []
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        cond = tuple(r[k] for k in keys)
        if cond not in order:
            order.append(cond)
        for m in metrics:
            v = float(r[m]) if r[m] not in ("", "nan") else math.nan
            cells[(cond, r["mechanism"])][m].append(v)
    out = [f"### {config_path.rsplit('/', 1)[-1]}", "",
           f"base: `{json.dumps(cfg['base'])}`、seeds: {cfg['seeds'][0]}〜{cfg['seeds'][-1]}（{len(cfg['seeds'])} 個）", ""]
    for m in metrics:
        out += [f"**{m}**", "", "| " + " | ".join(keys + mechs) + " |",
                "|" + "---|" * (len(keys) + len(mechs))]
        for cond in order:
            row = list(cond)
            for mech in mechs:
                xs = [x for x in cells[(cond, mech)][m] if not math.isnan(x)]
                if not xs:
                    row.append("—")
                    continue
                mean = sum(xs) / len(xs)
                se = (math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1) / len(xs))
                      if len(xs) > 1 else math.nan)
                row.append(f"{mean:.3f} ± {1.96 * se:.3f}")
            out.append("| " + " | ".join(row) + " |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    print(summarize(sys.argv[1], sys.argv[2], sys.argv[3:] or DEFAULT_METRICS))
