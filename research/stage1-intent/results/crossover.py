"""境目の計算：ある1つのパラメータ x を増やしたとき、intent の efficiency（seed 平均）が
比べる仕組み（既定 fcfs）の efficiency（seed 平均）を下回る最初の x を、隣り合う2点の線形補間で求める。

使い方: python research/stage1-intent/results/crossover.py <result.csv> <x の列名> <グループの列名,...> [比べる仕組み] [--boot B] [--mech 仕組み]
出力はグループごとに1行（Markdown の表）。範囲内で下回らなければ「> 最大値」、最初から下回っていれば「≤ 最小値」。
--boot B：seed を復元抽出で選び直す（ブートストラップ）のを B 回行い、境目の 95% 区間（2.5%・97.5% 分位）を付ける。
同じ seed の intent と比べる仕組みは同じ世界なので、seed ごとに組のまま選び直す（x の各点で同じ seed の組を使う）。
選び直しの乱数は default_rng(0)。範囲内で境目が無い回は、区間の端を「> 最大値」「≤ 最小値」として数える
（その回数を「範囲外」の列に書く）。
--mech：intent の代わりに比べる側の仕組み（例 negotiate。既定 intent）。
値の解釈は書かない（数値だけ）。
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np


def _cut(pts: list[tuple[float, float]]) -> float:
    """差の列（x の昇順）から境目。範囲内に無ければ、最初から ≤0 なら −inf、最後まで >0 なら +inf。"""
    if pts[0][1] <= 0:
        return -np.inf
    for (x0, d0), (x1, d1) in zip(pts, pts[1:]):
        if d1 <= 0 < d0:
            return x0 + (x1 - x0) * d0 / (d0 - d1)
    return np.inf


def _fmt(v: float, xs: list[float]) -> str:
    if v == np.inf:
        return f"> {xs[-1]:g}"
    if v == -np.inf:
        return f"≤ {xs[0]:g}"
    return f"{v:.3f}"


def crossover(csv_path: str, x: str, groups: list[str], other: str = "fcfs", boot: int = 0,
              mech: str = "intent") -> str:
    # eff[グループ][x][仕組み][seed] = efficiency
    eff: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["mechanism"] not in (mech, other):
            continue
        g = tuple(r[k] for k in groups)
        eff[g][float(r[x])][r["mechanism"]][int(r["seed"])] = float(r["efficiency"])
    head = "| " + " | ".join(groups) + f" | {x} の境目（{mech} = {other}） |"
    if boot:
        head += " 95% 区間（ブートストラップ） | 範囲外 |"
    out = [head + f" 差（{mech} − {other}）の列 |",
           "|" + "---|" * (len(groups) + (4 if boot else 2))]
    rng = np.random.default_rng(0)
    for g in sorted(eff, key=lambda t: tuple(float(v) for v in t)):
        xs = sorted(eff[g])
        seeds = sorted(eff[g][xs[0]][mech])
        for xv in xs:
            for m in (mech, other):
                if sorted(eff[g][xv][m]) != seeds:
                    raise ValueError(f"{g} x={xv:g} の {m} の seed が他の点と違う")
        # diff[x の番号, seed の番号] = mech − other
        diff = np.array([[eff[g][xv][mech][s] - eff[g][xv][other][s] for s in seeds] for xv in xs])
        mean = diff.mean(axis=1)
        pts = list(zip(xs, mean))
        row = "| " + " | ".join(g) + f" | {_fmt(_cut(pts), xs)} |"
        if boot:
            idx = rng.integers(0, len(seeds), size=(boot, len(seeds)))
            cuts = np.array([_cut(list(zip(xs, diff[:, k].mean(axis=1)))) for k in idx])
            # inf を含みうるので補間しない分位（下側は lower、上側は higher）
            lo = float(np.quantile(cuts, 0.025, method="lower"))
            hi = float(np.quantile(cuts, 0.975, method="higher"))
            n_out = int((~np.isfinite(cuts)).sum())
            row += f" {_fmt(lo, xs)} 〜 {_fmt(hi, xs)} | {n_out}/{boot} |"
        diffs = ", ".join(f"{xv:g}:{d:+.3f}" for xv, d in pts)
        out.append(row + f" {diffs} |")
    return "\n".join(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {"--boot": "0", "--mech": "intent"}
    for name in opt:
        if name in args:
            k = args.index(name)
            opt[name] = args[k + 1]
            del args[k:k + 2]
    print(crossover(args[0], args[1], args[2].split(","), args[3] if len(args) > 3 else "fcfs",
                    boot=int(opt["--boot"]), mech=opt["--mech"]))
