"""指標（設計 §6）。既存の sim.metrics.evaluate の指標と、費用の内訳など。

すべての軸が切のとき、既存の指標は sim.metrics.evaluate と同じ値になる。
費用の内訳：mechanism="intent" と "negotiate"（§4.2。同じ宣言を使う）のときだけ、宣言の費用と
プライバシー費用（軸5・6）を engine.participant_costs で再計算し（仕組みと同じ seed・同じ規則）、
参加者の効用と全体の余剰から引く。
solver の費用 S × solver_entry_cost（軸7。バッチの数によらず1回）は intent のときだけ全体の余剰から引く
（negotiate は軸7を使わないので 0）。
mechanism を渡さない呼び出しと他の仕組みでは 0、participation_rate は 1。
取引の品は items の全品を使う（組の買い手は組全体で価値を持つ。§4 軸3）。
取引の価値は Trade.period の期で減衰させる（§4 軸4）。
"""
from __future__ import annotations

import numpy as np

from .engine import Trade, participant_costs, solver_cost
from .scenario import Scenario, axis_is_off, check_implemented
from .solve import solve_buyer_item, solve_exact
from .world import World


def optimum(world: World, within_budget: bool = False) -> list[tuple[int, tuple[int, ...]]]:
    """比較の上限：本当の値・費用なしで、余剰が最大の（買い手、品のタプル）の組。

    within_budget=False：予算を見ない（既存の定義）。True：費用の和が予算（組の買い手は b·k）を
    超える候補を除いた最適（§6 efficiency_within_budget）。
    組の買い手がいれば、組を列挙しない買い手×品の MILP（solve_buyer_item）で厳密に解く。
    宣言の表現力 M（bundle_candidates_per_type）には依らない（§4 軸3、改訂 2026-12-06）。
    組が無ければ既存と同じ候補の LSA。
    軸4：各候補を最も早い取引可能期で評価する（単品は候補の期、組は期で添字付けした MILP）。
    返り値の取引の期は world.earliest_period で、余剰は world.gains(返り値) で得られる。
    """
    if world.is_bundle.any():
        return solve_buyer_item(world, world.budget if within_budget else None)
    bids = world.bids()
    if within_budget:
        budget = world.budget
        bids = [bd for bd in bids if sum(world.c[j] for j in bd.items) <= budget[bd.buyer]]
    return [(bids[k].buyer, bids[k].items) for k in solve_exact(bids, world.n_buyers, world.n_sellers)]


def _ratio(x: float, opt: float) -> float:
    return x / opt if opt > 0 else float("nan")


def evaluate(world: World, scenario: Scenario, trades: list[Trade],
             mechanism: str | None = None, seed: int | None = None) -> dict[str, float]:
    """指標。world は本当の値。mechanism="intent"・"negotiate" なら seed（仕組みに渡したもの）が要る。"""
    check_implemented(scenario)
    if mechanism is None:
        on = [a for a in ("declare", "privacy", "solvers") if not axis_is_off(scenario, a)]
        if on:
            raise ValueError(f"軸 {', '.join(on)} が入のときは mechanism が要る"
                             "（省くと費用が 0 になり、インテント型が有利に見える）")
    if mechanism in ("intent", "negotiate"):
        if seed is None:
            raise ValueError(f'mechanism="{mechanism}" の評価には seed が要る（宣言の費用・参加の再計算）')
        participates, declare_i, privacy_i = participant_costs(world, scenario, seed)
        solver_total = solver_cost(scenario) if mechanism == "intent" else 0.0
    else:
        participates = np.ones(world.n_buyers, dtype=bool)
        declare_i = privacy_i = np.zeros(world.n_buyers)
        solver_total = 0.0
    ok = world.feasible_matrix()
    opt = optimum(world)
    eff_buyers = {i for i, _ in opt}
    eff_surplus = float(sum(world.gains(opt)))
    eff_surplus_budget = float(sum(world.gains(optimum(world, within_budget=True))))
    traded = {tr.buyer for tr in trades}
    pairs = [(tr.buyer, tr.items) for tr in trades]
    periods = [tr.period for tr in trades]

    gross = float(sum(world.gains(pairs, periods)))  # 損な取引は負になる。期の減衰込み（§4 軸4）
    declare_cost = float(declare_i.sum())
    privacy_cost = float(privacy_i.sum())
    surplus = gross - (declare_cost + privacy_cost + solver_total)
    buyer_util = 0.0 - (declare_i + privacy_i)  # 参加者は取引の成否に依らず費用を払う（0.0 − で -0.0 を出さない）
    for tr, value in zip(trades, world.values(pairs, periods)):
        buyer_util[tr.buyer] += value - tr.price

    unmet = (len(eff_buyers - traded) / len(eff_buyers)) if eff_buyers else 0.0
    low = world.b <= np.quantile(world.b, 0.25)  # 予算（b。組の買い手も k 倍しない）が下位4分の1
    bundle_buyers = np.flatnonzero(world.is_bundle)
    return {
        "surplus": surplus,
        "efficiency": _ratio(surplus, eff_surplus),
        "efficiency_within_budget": _ratio(surplus, eff_surplus_budget),
        "n_trades": float(len(trades)),
        "unmet_share": unmet,
        "buyer_utility_mean": float(buyer_util.mean()),
        "low_budget_trade_rate": float(np.mean([i in traded for i in np.flatnonzero(low)])),
        "low_budget_utility_mean": float(buyer_util[low].mean()),
        "gross_surplus": gross,
        "declare_cost_total": declare_cost,
        "privacy_cost_total": privacy_cost,
        "solver_cost_total": solver_total,
        "hard_violations": float(sum(not ok[tr.buyer, list(tr.items)].all() for tr in trades)),
        "bundle_trade_rate": (float(np.mean([i in traded for i in bundle_buyers]))
                              if len(bundle_buyers) else float("nan")),
        "participation_rate": float(participates.mean()),
    }
