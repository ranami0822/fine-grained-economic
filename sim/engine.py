"""仕組み。すべて (world, scenario, seed) -> list[Trade]。

fcfs / pay_order / coarse_posted は既存の sim.mechanisms と同じ手順（すべての軸が切なら同じ取引）。
intent はインテント型：宣言（declare）を通した値で、中央の厳密解で勝者を決める
（組の買い手がいれば MILP。宣言の表現力 M=0 なら買い手×品の形、M≥1 なら上位 M 品の直積の候補）。
価格は個別価格（設計 §5）。
軸4（時期）：どの仕組みも t=0..T−1 を順に進める。先着順・支払額順・粗い定価は各期にいる未成立の
買い手が順に、その期に残っている品から選び、成立しなければ次の期に再挑戦し、期限で去る。
インテント型は batch_interval 期ごと（と最後の期）に、その時点にいる未成立の買い手と残っている品で
勝者を決める。取引の価値の項は δ^(t − a_i) で減衰する。T=1 なら今までと同じ取引。
設計：sim-design.md §2・§4・§5。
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
                 pen: np.ndarray, ok: np.ndarray, factor: float = 1.0
                 ) -> tuple[tuple[int, ...], float] | None:
    """組の買い手 i が、残っている品と定価で買う組：組全体の効用が最大で正、価格の和 ≤ 予算。

    欲しい各種類から使える品を1つずつ（すべての組み合わせの中で厳密に最大。各種類は
    価格と（−不満 − 価格）のパレート前線に絞ってから全部試す）。無ければ None。
    factor は価値の項の減衰 δ^(t − a_i)（前線は価値の項に依らない）。
    """
    fronts = []
    for tau in np.flatnonzero(world.want[i]):
        cand = np.flatnonzero((world.item_type == tau) & avail & ok[i])
        if len(cand) == 0:
            return None
        fronts.append(_pareto(cand, prices[cand], -pen[i, cand] - prices[cand]))
    k = len(fronts)
    base = k * world.v[i] * (1.0 + world.complementarity) * factor
    best, best_util = None, 0.0
    for combo in itertools.product(*fronts):
        total = sum(p for _, p, _ in combo)
        if total > world.budget[i]:
            continue
        util = base - sum(float(pen[i, j]) for j, _, _ in combo) - total
        if util > best_util:
            best, best_util = (tuple(sorted(j for j, _, _ in combo)), total), util
    return best


def _online(world: World, order: np.ndarray, buy) -> list[Trade]:
    """期を進める先着型の仕組みの共通部分。各期に、いる未成立の買い手が order の順に
    buy(i, t, avail) -> (品のタプル, 価格) | None を試す（avail：その期に残っている品）。"""
    taken = np.zeros(world.n_sellers, dtype=bool)
    done = np.zeros(world.n_buyers, dtype=bool)
    trades: list[Trade] = []
    for t in range(world.n_periods):
        present = (world.arrive[order] <= t) & (t <= world.deadline[order]) & ~done[order]
        for i in order[present]:
            got = buy(int(i), t, ~taken & (world.listed <= t))
            if got is None:
                continue
            taken[list(got[0])] = True
            done[i] = True
            trades.append(Trade(int(i), got[0], got[1], t))
    return trades


def _arrival_order(world: World, seed: int) -> np.ndarray:
    # 到着順、同じ期の中は乱数順（T=1 なら既存の乱数順そのもの）
    perm = np.random.default_rng(seed).permutation(world.n_buyers)
    rank = np.empty(world.n_buyers, dtype=int)
    rank[perm] = np.arange(world.n_buyers)
    return np.lexsort((rank, world.arrive))


def _sequential(world: World, order: np.ndarray, prices: np.ndarray) -> list[Trade]:
    # 買い手は品の仕様を全部見て、効用が最大で正の品を買う（使えない品の価値は 0）。
    # 組の買い手は、組全体の効用が最大で正の組を一度に買う（部分だけは買わない。§4 軸3）。
    val = world.value_matrix()
    cache: dict[str, np.ndarray] = {}

    def lazy():
        if not cache:
            cache.update(pen=world.penalty_matrix(), ok=world.feasible_matrix(),
                         use=world.single_usable())
        return cache

    def buy(i: int, t: int, avail: np.ndarray):
        f = world.decay_factor(i, t)
        if world.is_bundle[i]:
            m = lazy()
            return _best_bundle(world, i, avail, prices, m["pen"], m["ok"], f)
        if f == 1.0:
            vi = val[i]
        else:
            m = lazy()
            vi = np.where(m["use"][i], world.v[i] * f - m["pen"][i], 0.0)
        util = vi - prices
        ok_i = avail & (prices <= world.b[i]) & (util > 0)
        if not ok_i.any():
            return None
        j = int(np.argmax(np.where(ok_i, util, -np.inf)))
        return (j,), float(prices[j])

    return _online(world, order, buy)


def fcfs(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    return _sequential(world, _arrival_order(world, seed), _list_prices(world, scenario))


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
    # 区分の価格は全品（出品の期に依らない定価表）。買い手は自分の価値の減衰 δ^(t − a_i) は知っている。
    budget = world.budget

    def buy(i: int, t: int, avail: np.ndarray):
        types = np.flatnonzero(world.want[i])
        ps = bin_price[types, tb[i]]
        p = float(ps.sum()) if world.is_bundle[i] else ps[0]
        value = len(types) * world.v[i] * (1.0 + world.complementarity) if world.is_bundle[i] \
            else world.v[i]
        value = value * world.decay_factor(i, t)
        if not np.all(np.isfinite(ps)) or p > budget[i] or value - p <= 0:
            return None
        items = []
        for tau in types:
            cand = np.flatnonzero((sb == tb[i]) & (world.item_type == tau) & avail)
            if len(cand) == 0:
                return None
            items.append(int(cand[0]))
        return tuple(items), float(p)

    return _online(world, _arrival_order(world, seed), buy)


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
    T, step = world.n_periods, scenario.batch_interval
    taken = np.zeros(world.n_sellers, dtype=bool)
    done = np.zeros(world.n_buyers, dtype=bool)
    trades: list[Trade] = []
    for t in range(T):
        if t % step != step - 1 and t != T - 1:
            continue
        # バッチ：期 t にいる未成立の買い手（期限が t より前の買い手は去っている）と、残っている品。
        # 費用の和が予算を超える候補は除く（価格が売り手の最低価格を下回らないように。§5）
        if declared.is_bundle.any() and declared.bundle_candidates == 0:
            # 宣言の表現力 M=0（打ち切りなし）：買い手×品の MILP を期 t の宣言の値で解く。
            # 費用の和 ≤ 予算は MILP の予算の制約で表す（§4 軸3）
            pairs = solve_buyer_item(declared, b, at=t, buyers=~done, items=~taken)
            won = list(zip(pairs, declared.gains(pairs, [t] * len(pairs))))
        else:
            bids = [bd for bd in declared.bids(at=t, buyers=~done, items=~taken)
                    if sum(c[j] for j in bd.items) <= b[bd.buyer]]
            won = [((bids[k].buyer, bids[k].items), bids[k].surplus)
                   for k in solve_exact(bids, world.n_buyers, world.n_sellers)]
        for (buyer, items), surplus in won:
            cost = float(sum(c[j] for j in items))
            price = min(cost + scenario.intent_share * surplus, float(b[buyer]))
            trades.append(Trade(buyer, items, price, t))
            done[buyer] = True
            taken[list(items)] = True
    return trades


MECHANISMS = {"fcfs": fcfs, "pay_order": pay_order,
              "coarse_posted": coarse_posted, "intent": intent}
