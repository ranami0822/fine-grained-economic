"""仕組み。すべて (world, scenario, seed) -> list[Trade]。

fcfs / pay_order / coarse_posted は既存の sim.mechanisms と同じ手順（すべての軸が切なら同じ取引）。
intent はインテント型：宣言（declare）を通した値で、中央の厳密解で勝者を決める
（組の買い手がいれば MILP。宣言の表現力 M=0 なら買い手×品の形、M≥1 なら上位 M 品の直積の候補）。
価格は個別価格（設計 §5）。
軸4（時期）：どの仕組みも t=0..T−1 を順に進める。先着順・支払額順・粗い定価は各期にいる未成立の
買い手が順に、その期に残っている品から選び、成立しなければ次の期に再挑戦し、期限で去る。
インテント型は batch_interval 期ごと（と最後の期）に、その時点にいる未成立の買い手と残っている品で
勝者を決める。取引の価値の項は δ^(t − a_i) で減衰する。T=1 なら今までと同じ取引。
軸5・6（宣言）：intent だけが declare() の宣言後の世界で候補・余剰・価格を計算し、明かす次元が
0 の買い手（軸6）を除く。他の仕組みは宣言しないので影響を受けない。
設計：sim-design.md §2・§4・§5。
"""
from __future__ import annotations

import itertools
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from .scenario import Scenario, axis_is_off, check_implemented
from .solve import solve_buyer_item, solve_exact
from .world import World

DECLARE_STREAM = 5  # 軸5（宣言の誤差）の乱数列の番号
PRIVACY_STREAM = 6  # 軸6（プライバシー費用）の乱数列の番号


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


def revealed_dims(world: World, scenario: Scenario, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(r, c_priv)：各買い手が明かす次元数 r_i と、プライバシー費用 c_i^priv（設計 §4 軸6）。

    軸6が切なら r_i = D、c_i^priv = 0（乱数は引かない）。入なら乱数列 [seed, 6] から
    c_i^priv ~ Exp(privacy_cost_mean)、r_i = round(D·max(0, 1 − c_i^priv / privacy_threshold))。
    """
    sc, n, D = scenario, world.n_buyers, world.spec_dims
    if axis_is_off(sc, "privacy"):
        return np.full(n, D, dtype=int), np.zeros(n)
    if sc.privacy_cost_mean < 0 or sc.privacy_threshold <= 0:
        raise ValueError(f"軸6のパラメータが範囲外（mean={sc.privacy_cost_mean}, "
                         f"threshold={sc.privacy_threshold}）")
    c_priv = np.random.default_rng([seed, PRIVACY_STREAM]).exponential(sc.privacy_cost_mean, size=n)
    r = np.rint(D * np.maximum(0.0, 1.0 - c_priv / sc.privacy_threshold)).astype(int)
    return r, c_priv


def participant_costs(world: World, scenario: Scenario, seed: int
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(participates, declare_cost, privacy_cost)：インテント型の買い手ごとの参加と費用。

    参加は r_i ≥ 1。参加者は取引の成否に依らず、宣言の費用 κ_d·r_i とプライバシー費用
    c_i^priv·r_i / D を払う（設計 §4 軸5・軸6）。不参加者の費用は 0。
    """
    if scenario.declare_cost < 0:
        raise ValueError(f"declare_cost は 0 以上（{scenario.declare_cost}）")
    r, c_priv = revealed_dims(world, scenario, seed)
    part = r >= 1
    declare_cost = np.where(part, scenario.declare_cost * r, 0.0)
    privacy_cost = np.where(part, c_priv * r / world.spec_dims, 0.0)
    return part, declare_cost, privacy_cost


def declare(world: World, scenario: Scenario, seed: int) -> World:
    """インテント型で、買い手の宣言を通した世界（solver が見る値）。設計 §4 軸5・軸6。

    軸5：乱数列 [seed, 5] から t̂ = 丸め(clip(t + σz, 0, 1))、ŵ = w·exp(σz')、v̂ = v·exp(σz'')
    （z は標準正規。σ=0 なら引かない）。L ≥ 1 なら t̂ を [0,1] の L 等分の区間の中央に丸める。
    必須条件も t̂ で判定される。軸6：明かさない次元（番号の大きい方から D − r_i 個）は
    重み 0・必須でない、として宣言する。r_i = 0 の買い手は参加しない（intent が除く）。
    売り手の仕様・費用、買い手の予算・欲しい種類は宣言しない。軸5・6が切なら world そのもの。
    """
    sc = scenario
    if sc.declare_noise < 0 or sc.declare_levels < 0:
        raise ValueError(f"軸5のパラメータが範囲外（σ={sc.declare_noise}, L={sc.declare_levels}）")
    hide = not axis_is_off(sc, "privacy")
    if sc.declare_noise == 0 and sc.declare_levels == 0 and not hide:
        return world
    v, t, w, hard = world.v, world.t, world.w, world.hard
    if sc.declare_noise > 0:
        rng = np.random.default_rng([seed, DECLARE_STREAM])
        sigma = sc.declare_noise
        z_t = rng.standard_normal(t.shape)
        z_w = rng.standard_normal(w.shape)
        z_v = rng.standard_normal(v.shape)
        t = np.clip(t + sigma * z_t, 0.0, 1.0)
        w = w * np.exp(sigma * z_w)
        v = v * np.exp(sigma * z_v)
    if sc.declare_levels >= 1:
        L = sc.declare_levels
        t = (np.minimum(np.floor(t * L), L - 1) + 0.5) / L
    if hide:
        r, _ = revealed_dims(world, sc, seed)
        hidden = np.arange(world.spec_dims)[None, :] >= r[:, None]
        w = np.where(hidden, 0.0, w)
        hard = hard & ~hidden
    return replace(world, v=v, t=t, w=w, hard=hard)


def intent(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    declared = declare(world, scenario, seed)
    participates, _, _ = participant_costs(world, scenario, seed)  # r_i = 0 の買い手は参加しない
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
            pairs = solve_buyer_item(declared, b, at=t, buyers=~done & participates, items=~taken)
            won = list(zip(pairs, declared.gains(pairs, [t] * len(pairs))))
        else:
            bids = [bd for bd in declared.bids(at=t, buyers=~done & participates, items=~taken)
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
