"""境目の計算：ある1つのパラメータ x を増やしたとき、intent の efficiency（seed 平均）が
比べる仕組み（既定 fcfs）の efficiency（seed 平均）を下回る最初の x を、隣り合う2点の線形補間で求める。

使い方: python research/stage1-intent/results/crossover.py <result.csv> <x の列名> <グループの列名,...> [比べる仕組み]
出力はグループごとに1行（Markdown の表）。範囲内で下回らなければ「> 最大値」、最初から下回っていれば「≤ 最小値」。
値の解釈は書かない（数値だけ）。
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict


def crossover(csv_path: str, x: str, groups: list[str], other: str = "fcfs") -> str:
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["mechanism"] not in ("intent", other):
            continue
        acc[(tuple(r[g] for g in groups), float(r[x]))][r["mechanism"]].append(float(r["efficiency"]))
    by_group: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for (g, xv), d in acc.items():
        diff = sum(d["intent"]) / len(d["intent"]) - sum(d[other]) / len(d[other])
        by_group[g].append((xv, diff))
    out = ["| " + " | ".join(groups) + f" | {x} の境目（intent = {other}） | 差（intent − {other}）の列 |",
           "|" + "---|" * (len(groups) + 2)]
    for g in sorted(by_group, key=lambda t: tuple(float(v) for v in t)):
        pts = sorted(by_group[g])
        if pts[0][1] <= 0:
            cut = f"≤ {pts[0][0]:g}"
        else:
            cut = f"> {pts[-1][0]:g}"
            for (x0, d0), (x1, d1) in zip(pts, pts[1:]):
                if d1 <= 0 < d0:
                    cut = f"{x0 + (x1 - x0) * d0 / (d0 - d1):.3f}"
                    break
        diffs = ", ".join(f"{xv:g}:{d:+.3f}" for xv, d in pts)
        out.append("| " + " | ".join(g) + f" | {cut} | {diffs} |")
    return "\n".join(out)


if __name__ == "__main__":
    a = sys.argv
    print(crossover(a[1], a[2], a[3].split(","), a[4] if len(a) > 4 else "fcfs"))
