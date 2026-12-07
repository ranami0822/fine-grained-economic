"""予算の四分位（低→高）ごとの、成立率と「価格 / 費用」の平均（数値だけ。解釈は書かない）。

使い方（リポジトリの直下で）: PYTHONPATH=. python research/stage1-intent/results/by_budget_quartile.py [仕組み ...]
条件は Scenario(n_buyers=100, n_sellers=100)（ほかは既定値）、seed 0〜19。四分位は seed ごとの予算で切る。
"""
from __future__ import annotations

import sys

import numpy as np

from sim import engine
from sim.scenario import Scenario
from sim.world import make_world


def main(mechs: list[str]) -> None:
    sc = Scenario(n_buyers=100, n_sellers=100)
    seeds = range(20)
    print("| 仕組み | 成立率 Q1 | Q2 | Q3 | Q4 | 価格/費用 Q1 | Q2 | Q3 | Q4 |")
    print("|---|---|---|---|---|---|---|---|---|")
    corr = []
    for m in mechs:
        rate, ratio = np.zeros(4), [[] for _ in range(4)]
        for seed in seeds:
            w = make_world(sc, seed)
            corr.append(np.corrcoef(w.v, w.budget)[0, 1])
            q = np.digitize(w.budget, np.quantile(w.budget, [0.25, 0.5, 0.75]))
            got = np.zeros(w.n_buyers, dtype=bool)
            for tr in engine.MECHANISMS[m](w, sc, seed):
                got[tr.buyer] = True
                ratio[q[tr.buyer]].append(tr.price / w.c[list(tr.items)].sum())
            for k in range(4):
                rate[k] += got[q == k].mean() / len(seeds)
        cells = [f"{x:.3f}" for x in rate] + [f"{np.mean(x):.2f}" for x in ratio]
        print(f"| {m} | " + " | ".join(cells) + " |")
    print(f"\n価値 v と予算 b の相関（seed 平均）：{np.mean(corr):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["fcfs", "pay_order", "intent", "negotiate"])
