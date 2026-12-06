"""基準となる市場の仕組み。結果は (買い手, 売り手, 価格) の取引のリスト。

coarse_posted : 現在の市場。仕様を n_bins 個の区分に粗くまとめ、区分ごとに1つの定価。
                買い手は自分の区分の売り手から（仕様の細かい差は見えずに）買う。
fcfs          : 売り手ごとの定価（費用+上乗せ）。買い手は到着順に、自分の効用が最大の売り手を買う。
pay_order     : 同じ定価。買い手は予算の大きい順に選ぶ。
intent        : インテント型（sim.engine.intent を既定の Scenario で呼ぶ。中央の厳密解）。
"""
from __future__ import annotations

import numpy as np

from . import engine
from .market import Market
from .scenario import Scenario
from .world import world_from_market

Trade = tuple[int, int, float]  # (買い手, 売り手, 価格)


def _list_prices(m: Market, markup: float) -> np.ndarray:
    return m.c * (1.0 + markup)


def _sequential(m: Market, order: np.ndarray, prices: np.ndarray) -> list[Trade]:
    taken = np.zeros(m.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in order:
        util = m.v[i] - m.lam[i] * np.abs(m.t[i] - m.s) - prices
        ok = (~taken) & (prices <= m.b[i]) & (util > 0)
        if not ok.any():
            continue
        j = int(np.argmax(np.where(ok, util, -np.inf)))
        taken[j] = True
        trades.append((int(i), j, float(prices[j])))
    return trades


def fcfs(m: Market, seed: int, markup: float = 0.2) -> list[Trade]:
    order = np.random.default_rng(seed).permutation(m.n_buyers)
    return _sequential(m, order, _list_prices(m, markup))


def pay_order(m: Market, seed: int = 0, markup: float = 0.2) -> list[Trade]:
    order = np.argsort(-m.b, kind="stable")
    return _sequential(m, order, _list_prices(m, markup))


def coarse_posted(m: Market, seed: int, n_bins: int = 3, markup: float = 0.2) -> list[Trade]:
    sb = np.minimum((m.s * n_bins).astype(int), n_bins - 1)
    tb = np.minimum((m.t * n_bins).astype(int), n_bins - 1)
    bin_price = np.full(n_bins, np.inf)
    for k in range(n_bins):
        if (sb == k).any():
            bin_price[k] = m.c[sb == k].mean() * (1.0 + markup)
    taken = np.zeros(m.n_sellers, dtype=bool)
    trades: list[Trade] = []
    for i in np.random.default_rng(seed).permutation(m.n_buyers):
        p = bin_price[tb[i]]
        if not np.isfinite(p) or p > m.b[i] or m.v[i] - p <= 0:  # 買い手は区分の価格だけで判断
            continue
        cand = np.flatnonzero((sb == tb[i]) & ~taken)
        if len(cand) == 0:
            continue
        j = int(cand[0])
        taken[j] = True
        trades.append((int(i), j, float(p)))
    return trades


def intent(m: Market, seed: int) -> list[Trade]:
    sc = Scenario(n_buyers=m.n_buyers, n_sellers=m.n_sellers)
    w = world_from_market(m, sc, seed)
    return [(tr.buyer, tr.items[0], tr.price) for tr in engine.intent(w, sc, seed)]
