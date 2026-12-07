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
軸7（solver）：n_solvers ≥ 1 なら、intent の各バッチの勝者決定を、S 個の貪欲 solver の競争
（solve.solve_greedy。solver_merge="merge" は解を組み合わせ、"best" は宣言上の余剰の和が最大の解を
採用。§4.1）に置き換える。価格の規則は同じ。
§4.1 価格の規則（intent_price）："share"（既定）は §5 の個別価格。"posted" は定価 c_j(1+markup) の和で取引し、
候補（MILP・列挙・貪欲 solver）を「定価の和 ≤ 予算、宣言上の効用 ≥ 0」に絞る。割当の目的（宣言上の余剰）は同じ。
§4.1 品の期限：どの仕組みも、各期に残っている品は出品済みで期限内（World.live）で売れていない品。
§4.2 negotiate は LLM を使わない分散の AI 交渉：各期に nego_rounds 回、いる未成立の参加者のエージェントが、
欲しい種類ごとに乱数で選んだ nego_search 品だけを見て、宣言上の余剰が最良の選択肢（solve._Options）を提案し、
各品の売り手は品あたりの価格が最も高い提案を仮に受ける。組のすべての品に受けられた提案だけが成立する。
宣言（軸5・6）と価格の規則は intent と同じ。軸7と batch_interval は使わない。乱数列は [seed, 8, t, r]。
設計：sim-design.md §2・§4・§5。
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from .scenario import Scenario, axis_is_off, check_implemented
from .solve import _Options, _best_bundle, bid_allowed, solve_buyer_item, solve_exact, solve_greedy
from .world import World

DECLARE_STREAM = 5  # 軸5（宣言の誤差）の乱数列の番号
PRIVACY_STREAM = 6  # 軸6（プライバシー費用）の乱数列の番号
NEGO_STREAM = 8     # AI 交渉（negotiate。軸ではない。§4.2）の乱数列の番号


class Trade(NamedTuple):
    buyer: int
    items: tuple[int, ...]
    price: float
    period: int


def _list_prices(world: World, scenario: Scenario) -> np.ndarray:
    return world.c * (1.0 + scenario.markup)


def _online(world: World, order: np.ndarray, buy) -> list[Trade]:
    """期を進める先着型の仕組みの共通部分。各期に、いる未成立の買い手が order の順に
    buy(i, t, avail) -> (品のタプル, 価格) | None を試す（avail：その期に残っている品）。"""
    taken = np.zeros(world.n_sellers, dtype=bool)
    done = np.zeros(world.n_buyers, dtype=bool)
    trades: list[Trade] = []
    for t in range(world.n_periods):
        present = (world.arrive[order] <= t) & (t <= world.deadline[order]) & ~done[order]
        for i in order[present]:
            got = buy(int(i), t, ~taken & world.live(t))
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

    軸5：乱数列 [seed, 5] から v̂ の雑音を、次元ごとの [seed, 5, d] から t̂ = 丸め(clip(t + σz, 0, 1))、ŵ = w·exp(σz')、v̂ = v·exp(σz'')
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
        sigma = sc.declare_noise
        z_v = np.random.default_rng([seed, DECLARE_STREAM]).standard_normal(v.shape)
        z_t, z_w = np.empty(t.shape), np.empty(w.shape)
        for d in range(world.spec_dims):  # 次元ごとの乱数列：D を変えても v̂ と次元0は変わらない
            rng_d = np.random.default_rng([seed, DECLARE_STREAM, d])
            z_t[:, d] = rng_d.standard_normal(t.shape[0])
            z_w[:, d] = rng_d.standard_normal(w.shape[0])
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


def solver_cost(scenario: Scenario) -> float:
    """solver の費用の合計 S × solver_entry_cost（設計 §4 軸7）。パラメータの範囲も確かめる。

    参入は仕組み全体で1回と解釈し、バッチ（軸4）の数によらない。
    """
    S, view, cost = scenario.n_solvers, scenario.solver_view, scenario.solver_entry_cost
    if S < 0 or int(S) != S or not 0.0 < view <= 1.0 or cost < 0 \
            or scenario.solver_merge not in ("merge", "best"):
        raise ValueError(f"軸7のパラメータが範囲外（S={S}, view={view}, entry_cost={cost}, "
                         f"solver_merge={scenario.solver_merge!r}）")
    return float(S * cost)


INTENT_PRICES = ("share", "posted")


def intent(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    check_implemented(scenario)
    solver_cost(scenario)  # 軸7のパラメータの範囲
    if scenario.intent_price not in INTENT_PRICES:
        raise ValueError(f'intent_price は "share" か "posted"（{scenario.intent_price!r}）')
    # 定価の規則（§4.1）：定価を solver に渡す。None は個別価格（§5）
    prices = _list_prices(world, scenario) if scenario.intent_price == "posted" else None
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
        # 費用の和が予算を超える候補は除く（価格が売り手の最低価格を下回らないように。§5）。
        # 定価の規則では、定価の和が予算を超える候補と、宣言上の効用が負の候補を除く（§4.1）
        if scenario.n_solvers >= 1:
            # 軸7：S 個の貪欲 solver の競争（乱数列 [seed, 7, k, t]）。バッチにいる参加者と残っている品
            present = (world.arrive <= t) & (t <= world.deadline)
            won = solve_greedy(declared, t, ~done & participates & present,
                               ~taken & world.live(t), scenario.n_solvers,
                               scenario.solver_view, seed, scenario.solver_merge, prices)
        elif declared.is_bundle.any() and declared.bundle_candidates == 0:
            # 宣言の表現力 M=0（打ち切りなし）：買い手×品の MILP を期 t の宣言の値で解く。
            # 費用の和 ≤ 予算は MILP の予算の制約で表す（§4 軸3）
            pairs = solve_buyer_item(declared, b, at=t, buyers=~done & participates, items=~taken,
                                     prices=prices)
            won = list(zip(pairs, declared.gains(pairs, [t] * len(pairs))))
        else:
            bids = [bd for bd in declared.bids(at=t, buyers=~done & participates, items=~taken)
                    if bid_allowed(bd, c, prices, b)]
            won = [((bids[k].buyer, bids[k].items), bids[k].surplus)
                   for k in solve_exact(bids, world.n_buyers, world.n_sellers)]
        for (buyer, items), surplus in won:
            cost = float(sum(c[j] for j in items))
            if prices is None:
                price = min(cost + scenario.intent_share * surplus, float(b[buyer]))
            else:
                price = float(sum(prices[j] for j in items))
            trades.append(Trade(buyer, items, price, t))
            done[buyer] = True
            taken[list(items)] = True
    return trades


def negotiate(world: World, scenario: Scenario, seed: int) -> list[Trade]:
    """AI 交渉（設計 §4.2）。LLM を使わない分散の交渉：中央の solver は無い。

    各期 t（batch_interval は使わない）に nego_rounds 回、次を繰り返す。
    1. 提案：期 t にいる未成立の参加者（軸6）のエージェントが、乱数列 [seed, 8, t, r] の一様乱数 u
       （買い手×品。期・回ごとに1回だけ引く）で、欲しい各種類から残っている品のうち u[i, j] が小さい
       nego_search 品（同点は品の番号順）だけを見て、宣言上の余剰が最良の選択肢（_Options.best）を提案する。
    2. 価格：intent と同じ規則（"share"：min(Σc + intent_share·余剰, 予算)、"posted"：定価の和）。
       売り手が比べる品あたりの価格は、提案の価格を品の費用の比で分けたもの（費用の和が 0 なら等分）。
    3. 各品の売り手は、品あたりの価格が最も高い提案を仮に受ける（同点は買い手の番号の小さい方）。
    4. すべての品に受けられた提案だけが成立する。成立しなかった組が仮に受けられていた品は、次の回に残る。
    宣言（軸5・6）は intent と同じ。軸7のパラメータは使わない。
    取引の順は期、回、買い手の番号の順。
    """
    check_implemented(scenario)
    for name in ("nego_search", "nego_rounds"):
        x = getattr(scenario, name)
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
            raise ValueError(f"{name} は 1 以上の整数（{x!r}）")
    if scenario.intent_price not in INTENT_PRICES:
        raise ValueError(f'intent_price は "share" か "posted"（{scenario.intent_price!r}）')
    prices = _list_prices(world, scenario) if scenario.intent_price == "posted" else None
    declared = declare(world, scenario, seed)
    participates, _, _ = participant_costs(world, scenario, seed)
    c, b = world.c, world.budget
    n_b, n_s, search = world.n_buyers, world.n_sellers, int(scenario.nego_search)
    types = [np.flatnonzero(world.want[i]) for i in range(n_b)]
    taken = np.zeros(n_s, dtype=bool)
    done = np.zeros(n_b, dtype=bool)
    trades: list[Trade] = []
    for t in range(world.n_periods):
        present = (world.arrive <= t) & (t <= world.deadline)
        for r in range(int(scenario.nego_rounds)):
            u = np.random.default_rng([seed, NEGO_STREAM, t, r]).random((n_b, n_s))
            active = present & ~done & participates
            avail = ~taken & world.live(t)
            if not active.any() or not avail.any():
                continue
            opts = _Options(declared, t, active, avail, prices)
            by_type = [np.flatnonzero(avail & (world.item_type == tau))
                       for tau in range(world.want.shape[1])]
            props: dict[int, tuple[tuple[int, ...], float]] = {}  # 買い手 → (品のタプル, 価格)
            best_of: dict[int, tuple[float, int]] = {}            # 品 → (品あたりの価格, 買い手)
            for i in np.flatnonzero(active):
                i = int(i)
                sample = np.zeros(n_s, dtype=bool)
                for tau in types[i]:
                    cand = by_type[tau]
                    sample[cand[np.argsort(u[i, cand], kind="stable")[:search]]] = True
                got = opts.best(i, avail & sample)
                if got is None:
                    continue
                items, surplus = got
                cost = float(sum(c[j] for j in items))
                if prices is None:
                    price = min(cost + scenario.intent_share * surplus, float(b[i]))
                else:
                    price = float(sum(prices[j] for j in items))
                props[i] = (items, price)
                for j in items:
                    # 費用の和が 0 の組（生成した世界では起きない。手で作った世界の用心）は等分
                    per_item = price if len(items) == 1 else (
                        price * float(c[j]) / cost if cost > 0 else price / len(items))
                    if j not in best_of or per_item > best_of[j][0]:  # 買い手の昇順なので同点は先の買い手
                        best_of[j] = (per_item, i)
            for i, (items, price) in props.items():
                if all(best_of[j][1] == i for j in items):
                    trades.append(Trade(i, items, price, t))
                    done[i] = True
                    taken[list(items)] = True
    return trades


MECHANISMS = {"fcfs": fcfs, "pay_order": pay_order,
              "coarse_posted": coarse_posted, "intent": intent, "negotiate": negotiate}
