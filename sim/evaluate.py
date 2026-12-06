"""指標（設計 §6）。既存の sim.metrics.evaluate の指標と、費用の内訳など。

すべての軸が切のとき、既存の指標は sim.metrics.evaluate と同じ値になる。
今は費用の内訳（宣言・プライバシー・solver）は 0、participation_rate は 1。
"""
from __future__ import annotations

import numpy as np

from .engine import Trade
from .scenario import Scenario, check_implemented
from .solve import solve_exact
from .world import World


def optimum(world: World) -> list[tuple[int, tuple[int, ...]]]:
    """比較の上限：本当の値・費用なしで、余剰が最大の（買い手、品）の組。"""
    bids = world.bids()
    return [(bids[k].buyer, bids[k].items) for k in solve_exact(bids, world.n_buyers, world.n_sellers)]


def evaluate(world: World, scenario: Scenario, trades: list[Trade]) -> dict[str, float]:
    check_implemented(scenario)
    g = world.gain_matrix()
    val = world.value_matrix()
    ok = world.feasible_matrix()
    opt = optimum(world)
    eff_buyers = {i for i, _ in opt}
    eff_surplus = float(sum(g[i, items[0]] for i, items in opt))
    traded = {tr.buyer for tr in trades}

    gross = float(sum(g[tr.buyer, tr.items[0]] for tr in trades))  # 損な取引は負になる
    declare_cost = privacy_cost = solver_cost = 0.0
    surplus = gross - (declare_cost + privacy_cost + solver_cost)
    buyer_util = np.zeros(world.n_buyers)
    for tr in trades:
        buyer_util[tr.buyer] = val[tr.buyer, tr.items[0]] - tr.price

    unmet = (len(eff_buyers - traded) / len(eff_buyers)) if eff_buyers else 0.0
    low = world.b <= np.quantile(world.b, 0.25)  # 予算が下位4分の1の買い手
    return {
        "surplus": surplus,
        "efficiency": surplus / eff_surplus if eff_surplus > 0 else float("nan"),
        "n_trades": float(len(trades)),
        "unmet_share": unmet,
        "buyer_utility_mean": float(buyer_util.mean()),
        "low_budget_trade_rate": float(np.mean([i in traded for i in np.flatnonzero(low)])),
        "low_budget_utility_mean": float(buyer_util[low].mean()),
        "gross_surplus": gross,
        "declare_cost_total": declare_cost,
        "privacy_cost_total": privacy_cost,
        "solver_cost_total": solver_cost,
        "hard_violations": float(sum(not ok[tr.buyer, tr.items[0]] for tr in trades)),
        "bundle_trade_rate": float("nan"),  # 組の買い手がいない（軸3は未実装）
        "participation_rate": 1.0,
    }
