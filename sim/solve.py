"""勝者決定。入札候補（買い手、品のタプル、余剰）を受け、選ばれた候補の番号を返す。

厳密解：組の候補が無ければ linear_sum_assignment（速い）、あれば MILP（scipy.optimize.milp）。
候補を受ける solver は同じ形：solve(bids, n_buyers, n_items) -> list[int]。
組を列挙しない買い手×品の MILP（solve_buyer_item）は World を直接受ける（設計 §4 軸3）。
乱択の貪欲 solver の競争（solve_greedy）も World を直接受ける（設計 §4 軸7）。
"""
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from .world import World


SOLVER_STREAM = 7      # 軸7（solver）の乱数列の番号
SOLVER_JITTER = 0.05   # 貪欲 solver の順番の揺らぎ（相対。§4 軸7）


class Bid(NamedTuple):
    buyer: int
    items: tuple[int, ...]
    surplus: float  # 勝者決定が最大にする値（インテント型では宣言上の余剰）


def bid_allowed(bid: Bid, c: np.ndarray, prices: np.ndarray | None, budget: np.ndarray) -> bool:
    """入札候補がインテント型の価格の規則の条件を満たすか。prices=None（"share"、§5）：費用の和 ≤ 予算。
    prices（"posted"、§4.1）：定価の和 ≤ 予算、かつ宣言上の効用（余剰 + 費用の和 − 定価の和）≥ 0。"""
    if prices is None:
        return sum(c[j] for j in bid.items) <= budget[bid.buyer]
    pay = sum(prices[j] for j in bid.items)
    return pay <= budget[bid.buyer] and bid.surplus + sum(c[j] for j in bid.items) - pay >= 0


def solve_exact(bids: Sequence[Bid], n_buyers: int, n_items: int) -> list[int]:
    """余剰の和が最大の候補の組（各買い手・各品は高々1回、余剰が正の候補だけ）。

    返り値は bids の番号（買い手の昇順）。既存の efficient_matching と同じく、
    n_buyers × n_items の行列に max(余剰, 0) を置いて解く。
    """
    if any(len(b.items) != 1 for b in bids):
        return solve_milp(bids, n_buyers, n_items)
    w = np.zeros((n_buyers, n_items))
    index = np.full((n_buyers, n_items), -1, dtype=int)
    for k, b in enumerate(bids):
        j = b.items[0]
        if b.surplus > w[b.buyer, j]:
            w[b.buyer, j] = b.surplus
            index[b.buyer, j] = k
    rows, cols = linear_sum_assignment(-w)
    return [int(index[i, j]) for i, j in zip(rows, cols) if w[i, j] > 0]


def solve_milp(bids: Sequence[Bid], n_buyers: int, n_items: int) -> list[int]:
    """MILP の勝者決定：余剰の和を最大に。各買い手の候補は高々1つ、各品は高々1回（§4 軸3）。

    余剰が正の候補だけを変数にする。最適との差の許容（mip_rel_gap）は 0。
    返り値は bids の番号（買い手の昇順）。
    """
    pos = [k for k, b in enumerate(bids) if b.surplus > 0]
    if not pos:
        return []
    rows, cols = [], []
    for col, k in enumerate(pos):
        rows.append(bids[k].buyer)                         # 買い手ごとに高々1つ
        for j in bids[k].items:
            rows.append(n_buyers + j)                      # 品ごとに高々1回
        cols.extend([col] * (1 + len(bids[k].items)))
    a = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_buyers + n_items, len(pos)))
    res = milp(c=-np.array([bids[k].surplus for k in pos]),
               constraints=LinearConstraint(a, -np.inf, 1.0),
               integrality=np.ones(len(pos)), bounds=Bounds(0.0, 1.0),
               options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(f"MILP が最適解を返さなかった: {res.message}")
    chosen = [pos[c] for c in np.flatnonzero(res.x > 0.5)]
    return sorted(chosen, key=lambda k: bids[k].buyer)


def solve_buyer_item(world: "World", budget: np.ndarray | None = None, at: int | None = None,
                     buyers: np.ndarray | None = None, items: np.ndarray | None = None,
                     prices: np.ndarray | None = None
                     ) -> list[tuple[int, tuple[int, ...]]]:
    """組を列挙しない買い手×品の MILP で、余剰の和が最大の（買い手、品のタプル）の組（§4 軸3・軸4）。

    期の窓：買い手 i は期 lo_i..hi_i、品 j は期 from_j..e_j（e_j は品の期限。§4.1）に取引できる。
    at=None（比較の上限）は lo_i = a_i、hi_i = d_i、from_j = a_j。at=t（オンラインのバッチ）は期 t だけ
    （期 t にいる買い手と、期 t に取引できる品）。buyers・items（bool）はさらに絞る（未成立の買い手、残っている品）。
    変数：単品の買い手は x_ij を最も早い取引可能期 t* = max(lo_i, from_j) ≤ min(hi_i, e_j) の値で1つ
    （減衰 δ ≤ 1 なので最も早い期が最良）。組の買い手は y_{i,t}（t ∈ [lo_i, hi_i]）と
    x_{i,j,t}（使える品で from_j ≤ t ≤ e_j のときだけ）。
    制約：組の買い手 i の各期 t・欲しい各種類 τ で Σ_{j∈τ} x_{i,j,t} = y_{i,t}、Σ_t y_{i,t} ≤ 1
    （期が2つ以上あるときだけ行を置く）、単品の買い手は Σ_j x_ij ≤ 1、各品は Σ_{i,t} x ≤ 1。
    budget を渡すと Σ c_j x ≤ budget_i（単品の買い手は c_j > budget_i の変数を作らないことで表す）。
    目的：Σ 単品の余剰(t*) x_ij + Σ_組 [ y_{i,t}·k·v_i·(1+γ)·δ^(t−a_i) − Σ_j (不満_ij + c_j) x_{i,j,t} ]。
    prices（品ごとの定価 p_j。インテント型の "posted"、§4.1）を渡すと、買い手の効用が 0 以上の候補だけにする：
    単品は v_i·δ − 不満_ij − p_j ≥ 0 の変数だけを作り、組は各期 t で Σ_j (不満_ij + p_j) x_{i,j,t} ≤
    k·v_i·(1+γ)·δ^(t−a_i)·y_{i,t}。budget も渡すと予算の行は Σ p_j x ≤ budget_i（費用の代わりに定価）。
    目的は変えない（余剰の和）。
    値は world の値（インテント型では宣言の値）。返り値は買い手の昇順、品は種類の昇順。
    T=1 では今までの（期の添字の無い）MILP と同じ変数・同じ制約になる。
    """
    n_s = world.n_sellers
    c = world.c
    item_to = world.expire
    if at is None:
        lo, hi, item_from = world.arrive, world.deadline, world.listed
    else:
        present = (world.arrive <= at) & (at <= world.deadline)
        lo = np.full(world.n_buyers, at)
        hi = np.where(present, at, at - 1)
        item_from = np.where(world.live(at), at, world.n_periods)
    if buyers is not None:
        hi = np.where(buyers, hi, lo - 1)
    if items is not None:
        item_from = np.where(items, item_from, world.n_periods)
    tstar = np.maximum(lo[:, None], item_from[None, :])
    g = world.gain_matrix() if world.decay == 1.0 else world.gain_matrix(tstar)
    pen, ok = world.penalty_matrix(), world.feasible_matrix()
    wanted = world.want[:, world.item_type] & ok  # 種類が欲しいもので、必須条件を満たす品

    var_buyer, var_item, obj = [], [], []       # x の変数（y は後ろに置く）
    single = ~world.is_bundle
    use = single[:, None] & (tstar <= hi[:, None]) & (tstar <= item_to[None, :]) & (g > 0)
    pay = c if prices is None else prices  # 予算と比べる額（定価の規則では定価）
    if prices is not None:
        use &= g + c[None, :] - prices[None, :] >= 0  # 効用 = 価値 − 定価 ≥ 0
    if budget is not None:
        use &= pay[None, :] <= budget[:, None]
    si, sj = np.nonzero(use)
    var_buyer.extend(si.tolist())
    var_item.extend(sj.tolist())
    obj.extend(g[si, sj].tolist())
    bundle = np.flatnonzero(world.is_bundle)
    pi, pj = np.nonzero(wanted[bundle])
    pi = bundle[pi]
    start = np.maximum(lo[pi], item_from[pj])     # 組の品 j を取れる最初の期
    count = np.maximum(np.minimum(hi[pi], item_to[pj]) - start + 1, 0)
    rep = np.repeat(np.arange(len(pi)), count)
    offset = np.arange(len(rep)) - np.repeat(np.cumsum(count) - count, count)
    bi, bj, bt = pi[rep], pj[rep], start[rep] + offset  # x_{i,j,t}：(i, j) の順、その中で期の順
    var_buyer.extend(bi.tolist())
    var_item.extend(bj.tolist())
    obj.extend((-(pen[bi, bj] + c[bj])).tolist())
    n_x = len(var_buyer)
    var_buyer, var_item = np.array(var_buyer, dtype=int), np.array(var_item, dtype=int)
    k = world.bundle_size
    y_col: dict[tuple[int, int], int] = {}      # (買い手, 期) → y の列
    y_value: list[float] = []                    # y の価値の項（減衰込み）
    for i in bundle:
        base = k[i] * world.v[i] * (1.0 + world.complementarity)
        for t in range(int(lo[i]), int(hi[i]) + 1):
            y_col[(int(i), t)] = n_x + len(y_col)
            y_value.append(base * world.decay_factor(int(i), t))
    obj.extend(y_value)
    n_var = n_x + len(y_col)
    if n_var == 0:
        return []

    rows, cols, vals, lo_c, hi_c = [], [], [], [], []
    # 各品は高々1回（すべての期を通して）
    rows.extend(var_item.tolist())
    cols.extend(range(n_x))
    vals.extend([1.0] * n_x)
    lo_c.extend([-np.inf] * n_s)
    hi_c.extend([1.0] * n_s)
    r = n_s
    # 単品の買い手は高々1品
    n_single_x = len(si)
    single_row = {int(i): r + q for q, i in enumerate(np.flatnonzero(single))}
    rows.extend(single_row[int(i)] for i in si)
    cols.extend(range(n_single_x))
    vals.extend([1.0] * n_single_x)
    lo_c.extend([-np.inf] * len(single_row))
    hi_c.extend([1.0] * len(single_row))
    r += len(single_row)
    # 組の買い手：各期・欲しい各種類で Σ x = y（その期にその種類の使える品が無ければ y = 0）、
    # 成立は全期を通して高々1回
    col_of = np.arange(n_single_x, n_x)
    for i in bundle:
        sel_i = bi == i
        mine, mine_t = col_of[sel_i], bt[sel_i]
        ys = [col for (b_, t), col in y_col.items() if b_ == i]
        for t in range(int(lo[i]), int(hi[i]) + 1):
            at_t = mine[mine_t == t]
            for tau in np.flatnonzero(world.want[i]):
                sel = at_t[world.item_type[var_item[at_t]] == tau]
                rows.extend([r] * (len(sel) + 1))
                cols.extend(sel.tolist() + [y_col[(int(i), t)]])
                vals.extend([1.0] * len(sel) + [-1.0])
                lo_c.append(0.0)
                hi_c.append(0.0)
                r += 1
            if prices is not None:
                # 定価の規則：期 t の効用 ≥ 0。Σ_j (不満 + p_j) x_{i,j,t} − 価値_t·y_{i,t} ≤ 0
                rows.extend([r] * (len(at_t) + 1))
                cols.extend(at_t.tolist() + [y_col[(int(i), t)]])
                vals.extend((pen[i, var_item[at_t]] + prices[var_item[at_t]]).tolist()
                            + [-y_value[y_col[(int(i), t)] - n_x]])
                lo_c.append(-np.inf)
                hi_c.append(0.0)
                r += 1
        if len(ys) > 1:
            rows.extend([r] * len(ys))
            cols.extend(ys)
            vals.extend([1.0] * len(ys))
            lo_c.append(-np.inf)
            hi_c.append(1.0)
            r += 1
        if budget is not None:
            rows.extend([r] * len(mine))
            cols.extend(mine.tolist())
            vals.extend(pay[var_item[mine]].tolist())
            lo_c.append(-np.inf)
            hi_c.append(float(budget[i]))
            r += 1

    a = csr_matrix((vals, (rows, cols)), shape=(r, n_var))
    res = milp(c=-np.array(obj), constraints=LinearConstraint(a, lo_c, hi_c),
               integrality=np.ones(n_var), bounds=Bounds(0.0, 1.0),
               options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(f"MILP が最適解を返さなかった: {res.message}")
    chosen = np.flatnonzero(res.x[:n_x] > 0.5)
    got: dict[int, list[int]] = {}
    for q in chosen:
        got.setdefault(int(var_buyer[q]), []).append(int(var_item[q]))
    return [(i, tuple(sorted(got[i], key=lambda j: (world.item_type[j], j)))) for i in sorted(got)]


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


def _best_bundle_posted(world: "World", i: int, avail: np.ndarray, prices: np.ndarray,
                        pen: np.ndarray, ok: np.ndarray, factor: float = 1.0
                        ) -> tuple[tuple[int, ...], float] | None:
    """定価の規則（§4.1 "posted"）で、組の買い手 i の宣言上の余剰（価値 − 不満 − 費用の和）が最大で正の組。
    条件：定価の和 ≤ 予算、効用（価値 − 不満 − 定価の和）≥ 0。(品のタプル（種類の昇順）、余剰) か None。

    目的（不満 + 費用）と条件（定価、不満 + 定価）が違うので、各種類の品を (定価, 不満 + 定価, 不満 + 費用)
    のどれも悪くない品に絞って（同じ値の品は番号の小さい方を残す）、その直積を全部試す（厳密）。
    """
    fronts = []
    for tau in np.flatnonzero(world.want[i]):
        cand = np.flatnonzero((world.item_type == tau) & avail & ok[i])
        if len(cand) == 0:
            return None
        x = np.stack([prices[cand], pen[i, cand] + prices[cand], pen[i, cand] + world.c[cand]], 1)
        le = (x[None, :, :] <= x[:, None, :]).all(2)   # le[a, b]：b は a より悪くない
        lt = (x[None, :, :] < x[:, None, :]).any(2)
        earlier = np.arange(len(cand))[None, :] < np.arange(len(cand))[:, None]
        dominated = (le & (lt | earlier)).any(1)
        fronts.append(cand[~dominated].tolist())
    value = len(fronts) * world.v[i] * (1.0 + world.complementarity) * factor
    best, best_surplus = None, 0.0
    for combo in itertools.product(*fronts):
        combo = list(combo)
        if prices[combo].sum() > world.budget[i]:
            continue
        if value - pen[i, combo].sum() - prices[combo].sum() < 0:
            continue
        surplus = float(value - pen[i, combo].sum() - world.c[combo].sum())
        if surplus > best_surplus:
            best, best_surplus = combo, surplus
    if best is None:
        return None
    return tuple(sorted(best, key=lambda j: (world.item_type[j], j))), best_surplus


class _Options:
    """バッチの選択肢：宣言の世界 world の期 t の値で、買い手 i が残っている品 avail から取れる、
    宣言上の余剰が最大で正の選択肢（品のタプル、余剰）。無ければ None。費用の和 ≤ 予算（§5）。

    単品：使える品の中で最良。組（M=0）：欲しい各種類から1品ずつの中で厳密に最良（_best_bundle に
    価格＝費用を渡す。予算が無ければ各種類で最良の品）。組（M≥1）：到着期に固定した上位 M 品の直積（world.bids と同じ候補）のうち、残っている品だけで作れる組の中だけ。
    prices（定価。§4.1 "posted"）を渡すと、予算と比べるのは定価の和で、買い手の宣言上の効用
    （価値 − 不満 − 定価の和）が 0 以上の選択肢だけにする（組（M=0）は _best_bundle_posted）。
    """

    def __init__(self, world: "World", t: int, buyers: np.ndarray, items: np.ndarray,
                 prices: np.ndarray | None = None):
        self.world, self.t, self.prices = world, t, prices
        self.budget = world.budget
        self.g = world.gain_matrix() if world.decay == 1.0 else world.gain_matrix(t)
        self.single_ok = None  # 単品の、予算（と定価の規則では効用）の条件
        if prices is not None:
            self.single_ok = (prices[None, :] <= self.budget[:, None]) \
                & (self.g + world.c[None, :] - prices[None, :] >= 0)
        self.cands: dict[int, list[Bid]] | None = None
        if world.is_bundle.any():
            self.pen, self.ok = world.penalty_matrix(), world.feasible_matrix()
            if world.bundle_candidates >= 1:
                c, self.cands = world.c, {}
                for bd in world.bids(at=t, buyers=buyers & world.is_bundle, items=items):
                    if bid_allowed(bd, c, prices, self.budget):  # intent の除外と同じ式
                        self.cands.setdefault(bd.buyer, []).append(bd)

    def best(self, i: int, avail: np.ndarray) -> tuple[tuple[int, ...], float] | None:
        w = self.world
        if not w.is_bundle[i]:
            # 使えない品は価値 0 なので余剰 −c < 0（正の余剰だけ取る）
            ok_i = avail & (w.c <= self.budget[i]) if self.single_ok is None \
                else avail & self.single_ok[i]
            gi = np.where(ok_i, self.g[i], 0.0)
            j = int(np.argmax(gi))
            return ((j,), float(gi[j])) if gi[j] > 0 else None
        if self.cands is not None:
            opts = [bd for bd in self.cands.get(i, []) if avail[list(bd.items)].all()]
            if not opts:
                return None
            bd = max(opts, key=lambda bd: bd.surplus)  # 同点は候補の順で先のもの
            return bd.items, bd.surplus
        f = w.decay_factor(i, self.t)
        if self.prices is not None:
            return _best_bundle_posted(w, i, avail, self.prices, self.pen, self.ok, f)
        got = _best_bundle(w, i, avail, w.c, self.pen, self.ok, f)
        if got is None:
            return None
        items = tuple(sorted(got[0], key=lambda j: (w.item_type[j], j)))  # 品は種類の昇順
        surplus = w._bundle_value(i, items, self.pen, self.ok, f) - float(w.c[list(items)].sum())
        return items, surplus


def greedy_solutions(world: "World", t: int, buyers: np.ndarray, items: np.ndarray,
                     n_solvers: int, view: float, seed: int, jitter: float = SOLVER_JITTER,
                     prices: np.ndarray | None = None, info: dict | None = None
                     ) -> list[list[tuple[tuple[int, tuple[int, ...]], float]]]:
    """S 個の貪欲 solver の解（設計 §4 軸7）。各解は [((買い手, 品のタプル), 宣言上の余剰), ...]（取った順）。

    buyers：このバッチに参加している買い手（期 t にいる、未成立、参加者）。items：残っている品。
    solver k は乱数列 [seed, 7, k, t] から、全買い手ぶんの一様乱数 u と標準正規 z を引く
    （引く数は状態に依らない。S 個の解は S+1 個の解の先頭 S 個と同じ）。
    見る買い手：buyers のうち u が小さい m = max(1, ⌊view·|buyers| + 1/2⌋) 人（view を下げると、
    見る買い手は view が高いときの部分集合）。順番：各買い手の、バッチの最初に残っている品での
    最良の選択肢の余剰 × (1 + jitter·z) の降順（同点は買い手の番号順。選択肢が無い買い手は何も取らない）。
    各買い手は順に、まだ残っている品で最良の選択肢（_Options.best）を取る。
    prices（定価。§4.1 "posted"）は _Options に渡す（選択肢を定価の規則で絞る）。
    info（dict）を渡すと、補充（refill）に使う opts・first・seen（どれかの solver に見られた買い手の集合）を入れる。
    """
    opts = _Options(world, t, buyers, items, prices)
    n = world.n_buyers
    elig = np.flatnonzero(buyers)
    first = {int(i): opts.best(int(i), items) for i in elig}
    m = max(1, int(np.floor(view * len(elig) + 0.5)))
    sols = []
    seen_any: set[int] = set()
    for k in range(n_solvers):
        rng = np.random.default_rng([seed, SOLVER_STREAM, k, t])
        u = rng.random(n)
        z = rng.standard_normal(n)
        seen = [int(i) for i in np.sort(elig[np.argsort(u[elig], kind="stable")[:m]])
                if first[int(i)] is not None]
        seen_any.update(seen)
        key = np.array([first[i][1] * (1.0 + jitter * z[i]) for i in seen])
        avail = items.copy()
        sol = []
        for q in np.argsort(-key, kind="stable"):
            i = seen[q]
            # 最初の最良がまだ残っていれば、それが今も最良（選択肢は減るだけ）
            got = first[i] if avail[list(first[i][0])].all() else opts.best(i, avail)
            if got is None:
                continue
            avail[list(got[0])] = False
            sol.append(((i, got[0]), got[1]))
        sols.append(sol)
    if info is not None:
        info.update(opts=opts, first=first, seen=seen_any)
    return sols


def adopt(solutions) -> int:
    """宣言上の余剰の和が最大の解の番号（同点は番号の小さい solver）。"""
    totals = [sum(s for _, s in sol) for sol in solutions]
    return int(np.argmax(totals))


def merge(solutions) -> list[tuple[tuple[int, tuple[int, ...]], float]]:
    """解の組み合わせ "merge"（設計 §4.1）：解を宣言上の余剰の和の降順（同点は番号の小さい solver）に、
    各解の中の取引を宣言上の余剰の降順（同点は解の中の順）に見て、買い手も品もまだ使われていなければ採用する。
    返り値は採用した順。"""
    totals = [sum(s for _, s in sol) for sol in solutions]
    used_buyers: set[int] = set()
    used_items: set[int] = set()
    out = []
    for k in sorted(range(len(solutions)), key=lambda k: -totals[k]):
        for (i, items), s in sorted(solutions[k], key=lambda tr: -tr[1]):
            if i in used_buyers or used_items.intersection(items):
                continue
            used_buyers.add(i)
            used_items.update(items)
            out.append(((i, items), s))
    return out


def refill(merged, items: np.ndarray, info: dict
           ) -> list[tuple[tuple[int, tuple[int, ...]], float]]:
    """merge の後の補充（設計 §4.1）：どれかの solver に見られたのに採用されなかった買い手が、
    バッチの最初の最良の選択肢の宣言上の余剰の降順（同点は買い手の番号順）に、merge の後に残っている品で
    最良の選択肢（_Options.best）を1回だけ取る。返り値は取った順。"""
    opts, first = info["opts"], info["first"]
    used = {i for (i, _), _ in merged}
    avail = items.copy()
    for (_, its), _ in merged:
        avail[list(its)] = False
    rest = sorted((i for i in info["seen"] if i not in used), key=lambda i: (-first[i][1], i))
    out = []
    for i in rest:
        got = opts.best(i, avail)
        if got is None:
            continue
        avail[list(got[0])] = False
        out.append(((i, got[0]), got[1]))
    return out


def solve_greedy(world: "World", t: int, buyers: np.ndarray, items: np.ndarray,
                 n_solvers: int, view: float, seed: int, how: str = "merge",
                 prices: np.ndarray | None = None
                 ) -> list[tuple[tuple[int, tuple[int, ...]], float]]:
    """S 個の貪欲 solver の競争で採用された取引（買い手の昇順）。設計 §4 軸7・§4.1。

    how="merge"：解を組み合わせ（merge）、見られたのに採用されなかった買い手に補充（refill）させる。
    "best"：宣言上の余剰の和が最大の解だけ（adopt）。
    """
    info: dict = {}
    sols = greedy_solutions(world, t, buyers, items, n_solvers, view, seed, prices=prices, info=info)
    if how == "merge":
        merged = merge(sols)
        return sorted(merged + refill(merged, items, info))
    if how == "best":
        return sorted(sols[adopt(sols)])
    raise ValueError(f"軸7の solver_merge は \"merge\" か \"best\"（{how!r}）")
