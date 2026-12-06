"""仕組み。すべて (world, scenario, seed) -> list[Trade]。

fcfs / pay_order / coarse_posted は既存の sim.mechanisms と同じ手順（すべての軸が切なら同じ取引）。
intent はインテント型：宣言（declare）を通した値で入札候補を作り、中央の厳密解で勝者を決める。
価格は個別価格（設計 §5）。設計：sim-design.md §2・§4・§5。
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .scenario import Scenario, check_implemented
from .solve import solve_exact
from .world import World


class Trade(NamedTuple):
    buyer: int
    items: tuple[int, ...]
    price: float
    period: int


def _list_prices(world: World, scenario: Scenario) -> np.ndarray:
    return world.c * (1.0 + scenario.markup)


def _sequential(world: World, order: np.ndarray, prices: np.ndarray) -> list[Trade]:
    # 買い手は品の仕様を全部見て、効用が最大で正の品を買う（使えない品の価値は 0）。
    val = world.value_matrix()
    taken = np.zeros(world.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in order:
        util = val[i] - prices
        ok = (~taken) & (prices <= world.b[i]) & (util > 0)
        if not ok.any():
            continue
        j = int(np.argmax(np.where(ok, util, -np.inf)))
        taken[j] = True
        trades.append(Trade(int(i), (j,), float(prices[j]), 0))
    return trades


def fcfs(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    order = np.random.default_rng(seed).permutation(world.n_buyers)
    return _sequential(world, order, _list_prices(world, scenario))


def pay_order(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    order = np.argsort(-world.b, kind="stable")
    return _sequential(world, order, _list_prices(world, scenario))


def coarse_posted(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    # 買い手は次元0の区分と区分の価格しか見えない（必須条件を満たさない品も買いうる）。
    check_implemented(scenario)
    n_bins = scenario.n_bins
    sb = np.minimum((world.s[:, 0] * n_bins).astype(int), n_bins - 1)
    tb = np.minimum((world.t[:, 0] * n_bins).astype(int), n_bins - 1)
    bin_price = np.full(n_bins, np.inf)
    for k in range(n_bins):
        if (sb == k).any():
            bin_price[k] = world.c[sb == k].mean() * (1.0 + scenario.markup)
    taken = np.zeros(world.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in np.random.default_rng(seed).permutation(world.n_buyers):
        p = bin_price[tb[i]]
        if not np.isfinite(p) or p > world.b[i] or world.v[i] - p <= 0:
            continue
        cand = np.flatnonzero((sb == tb[i]) & ~taken)
        if len(cand) == 0:
            continue
        j = int(cand[0])
        taken[j] = True
        trades.append(Trade(int(i), (j,), float(p), 0))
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
    c, b = world.c, world.b
    # 費用の和が予算を超える候補は除く（価格が売り手の最低価格を下回らないように。§5）
    bids = [bd for bd in declared.bids() if sum(c[j] for j in bd.items) <= b[bd.buyer]]
    trades: list[Trade] = []
    for k in solve_exact(bids, world.n_buyers, world.n_sellers):
        bd = bids[k]
        cost = float(sum(c[j] for j in bd.items))
        price = min(cost + scenario.intent_share * bd.surplus, float(b[bd.buyer]))
        trades.append(Trade(bd.buyer, bd.items, price, 0))
    return trades


MECHANISMS = {"fcfs": fcfs, "pay_order": pay_order,
              "coarse_posted": coarse_posted, "intent": intent}
