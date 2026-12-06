"""仕組み。すべて (world, scenario, seed) -> list[Trade]。

fcfs / pay_order / coarse_posted は既存の sim.mechanisms と同じ手順（すべての軸が切なら同じ取引）。
intent はインテント型：宣言（declare）を通した値で、中央の厳密解で勝者を決める
（組の買い手がいれば MILP。宣言の表現力 M=0 なら買い手×品の形、M≥1 なら上位 M 品の直積の候補）。
価格は個別価格（設計 §5）。設計：sim-design.md §2・§4・§5。
"""
from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np

from .scenario import Scenario, check_implemented
from .solve import solve_buyer_item, solve_exact
from .world import World


class Trade(NamedTuple):
    buyer: int
    items: tuple[int, ...]
    price: float
    period: int


def _list_prices(world: World, scenario: Scenario) -> np.ndarray:
    return world.c * (1.0 + scenario.markup)


def _pareto(cand: np.ndarray, price: np.ndarray, score: np.ndarray) -> list[tuple[int, float, float]]:
    # 価格が高いのに得点が高くない品は、組の最適から外れない（入れ替えて損をしない）ので除く。
    order = np.lexsort((-score, price))  # 価格の昇順、同じ価格なら得点の降順
    front, best = [], -np.inf
    for o in order:
        if score[o] > best:
            front.append((int(cand[o]), float(price[o]), float(score[o])))
            best = score[o]
    return front


def _best_bundle(world: World, i: int, avail: np.ndarray, prices: np.ndarray,
                 pen: np.ndarray, ok: np.ndarray) -> tuple[tuple[int, ...], float] | None:
    """組の買い手 i が、残っている品と定価で買う組：組全体の効用が最大で正、価格の和 ≤ 予算。

    欲しい各種類から使える品を1つずつ（すべての組み合わせの中で厳密に最大。各種類は
    価格と（−不満 − 価格）のパレート前線に絞ってから全部試す）。無ければ None。
    """
    fronts = []
    for tau in np.flatnonzero(world.want[i]):
        cand = np.flatnonzero((world.item_type == tau) & avail & ok[i])
        if len(cand) == 0:
            return None
        fronts.append(_pareto(cand, prices[cand], -pen[i, cand] - prices[cand]))
    k = len(fronts)
    base = k * world.v[i] * (1.0 + world.complementarity)
    best, best_util = None, 0.0
    for combo in itertools.product(*fronts):
        total = sum(p for _, p, _ in combo)
        if total > world.budget[i]:
            continue
        util = base - sum(float(pen[i, j]) for j, _, _ in combo) - total
        if util > best_util:
            best, best_util = (tuple(sorted(j for j, _, _ in combo)), total), util
    return best


def _sequential(world: World, order: np.ndarray, prices: np.ndarray) -> list[Trade]:
    # 買い手は品の仕様を全部見て、効用が最大で正の品を買う（使えない品の価値は 0）。
    # 組の買い手は、組全体の効用が最大で正の組を一度に買う（部分だけは買わない。§4 軸3）。
    val = world.value_matrix()
    pen = ok = None
    taken = np.zeros(world.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in order:
        if world.is_bundle[i]:
            if pen is None:
                pen, ok = world.penalty_matrix(), world.feasible_matrix()
            got = _best_bundle(world, int(i), ~taken, prices, pen, ok)
            if got is not None:
                taken[list(got[0])] = True
                trades.append(Trade(int(i), got[0], got[1], 0))
            continue
        util = val[i] - prices
        ok_i = (~taken) & (prices <= world.b[i]) & (util > 0)
        if not ok_i.any():
            continue
        j = int(np.argmax(np.where(ok_i, util, -np.inf)))
        taken[j] = True
        trades.append(Trade(int(i), (j,), float(prices[j]), 0))
    return trades


def fcfs(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    order = np.random.default_rng(seed).permutation(world.n_buyers)
    return _sequential(world, order, _list_prices(world, scenario))


def pay_order(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    order = np.argsort(-world.budget, kind="stable")  # 組の買い手は予算 b·k で並ぶ
    return _sequential(world, order, _list_prices(world, scenario))


def coarse_posted(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    # 買い手は品の種類と次元0の区分と区分の価格しか見えない（必須条件を満たさない品も買いうる）。
    # 区分の価格は（種類、区分）ごと。組の買い手は欲しい各種類の自分の区分から1品ずつ、
    # 区分の価格の和で判断する（見えない不満は数えず、価値を k·v·(1+γ) とみなす。§4 軸3）。
    check_implemented(scenario)
    n_bins = scenario.n_bins
    n_types = world.want.shape[1]
    sb = np.minimum((world.s[:, 0] * n_bins).astype(int), n_bins - 1)
    tb = np.minimum((world.t[:, 0] * n_bins).astype(int), n_bins - 1)
    bin_price = np.full((n_types, n_bins), np.inf)
    for tau in range(n_types):
        for k in range(n_bins):
            in_bin = (sb == k) & (world.item_type == tau)
            if in_bin.any():
                bin_price[tau, k] = world.c[in_bin].mean() * (1.0 + scenario.markup)
    budget = world.budget
    taken = np.zeros(world.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in np.random.default_rng(seed).permutation(world.n_buyers):
        types = np.flatnonzero(world.want[i])
        ps = bin_price[types, tb[i]]
        p = float(ps.sum()) if world.is_bundle[i] else ps[0]
        value = len(types) * world.v[i] * (1.0 + world.complementarity) if world.is_bundle[i] \
            else world.v[i]
        if not np.all(np.isfinite(ps)) or p > budget[i] or value - p <= 0:
            continue
        items = []
        for tau in types:
            cand = np.flatnonzero((sb == tb[i]) & (world.item_type == tau) & ~taken)
            if len(cand) == 0:
                break
            items.append(int(cand[0]))
        if len(items) < len(types):
            continue
        taken[items] = True
        trades.append(Trade(int(i), tuple(items), float(p), 0))
    return trades


def declare(world: World, scenario: Scenario, seed: int) -> World:
    """インテント型で、買い手の宣言を通した世界（solver が見る値）。

    今は正確な宣言（恒等）。軸5（誤差・粒度）と軸6（明かす次元）はここで値を変える。
    売り手の仕様・費用と買い手の予算は宣言しない（設計 §4 軸5）。
    """
    return world


def intent(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    declared = declare(world, scenario, seed)
    c, b = world.c, world.budget  # 組の買い手の予算は b·k
    # 費用の和が予算を超える候補は除く（価格が売り手の最低価格を下回らないように。§5）
    if declared.is_bundle.any() and declared.bundle_candidates == 0:
        # 宣言の表現力 M=0（打ち切りなし）：買い手×品の MILP を宣言の値で解く。
        # 費用の和 ≤ 予算は MILP の予算の制約で表す（§4 軸3）
        pairs = solve_buyer_item(declared, b)
        won = list(zip(pairs, declared.gains(pairs)))
    else:
        bids = [bd for bd in declared.bids() if sum(c[j] for j in bd.items) <= b[bd.buyer]]
        won = [((bids[k].buyer, bids[k].items), bids[k].surplus)
               for k in solve_exact(bids, world.n_buyers, world.n_sellers)]
    trades: list[Trade] = []
    for (buyer, items), surplus in won:
        cost = float(sum(c[j] for j in items))
        price = min(cost + scenario.intent_share * surplus, float(b[buyer]))
        trades.append(Trade(buyer, items, price, 0))
    return trades


MECHANISMS = {"fcfs": fcfs, "pay_order": pay_order,
              "coarse_posted": coarse_posted, "intent": intent}
