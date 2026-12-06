"""指標：余剰、成立数、成立しなかった需要の割合、お金の少ない側の結果、買い手の満足。"""
from __future__ import annotations

import numpy as np

from .market import Market, efficient_matching
from .mechanisms import Trade


def evaluate(m: Market, trades: list[Trade]) -> dict[str, float]:
    g = m.gain_matrix()
    eff = efficient_matching(m)
    eff_buyers = {i for i, _ in eff}
    eff_surplus = float(sum(g[i, j] for i, j in eff))
    traded = {i for i, _, _ in trades}

    surplus = float(sum(g[i, j] for i, j, _ in trades))  # 損な取引は負になる
    buyer_util = np.zeros(m.n_buyers)
    for i, j, p in trades:
        buyer_util[i] = m.v[i] - m.lam[i] * abs(m.t[i] - m.s[j]) - p

    unmet = (len(eff_buyers - traded) / len(eff_buyers)) if eff_buyers else 0.0
    low = m.b <= np.quantile(m.b, 0.25)  # 予算が下位4分の1の買い手
    return {
        "surplus": surplus,
        "efficiency": surplus / eff_surplus if eff_surplus > 0 else float("nan"),
        "n_trades": float(len(trades)),
        "unmet_share": unmet,  # 理想では成立しうる買い手のうち、成立しなかった割合
        "buyer_utility_mean": float(buyer_util.mean()),
        "low_budget_trade_rate": float(np.mean([i in traded for i in np.flatnonzero(low)])),
        "low_budget_utility_mean": float(buyer_util[low].mean()),
    }
