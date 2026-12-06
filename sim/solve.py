"""勝者決定。入札候補（買い手、品のタプル、余剰）を受け、選ばれた候補の番号を返す。

厳密解：組の候補が無ければ linear_sum_assignment（速い）、あれば MILP（scipy.optimize.milp）。
乱択の貪欲 solver は後で足す（設計 §4 軸7）。候補を受ける solver は同じ形：
solve(bids, n_buyers, n_items) -> list[int]。
組を列挙しない買い手×品の MILP（solve_buyer_item）は World を直接受ける（設計 §4 軸3）。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from .world import World


class Bid(NamedTuple):
    buyer: int
    items: tuple[int, ...]
    surplus: float  # 勝者決定が最大にする値（インテント型では宣言上の余剰）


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


def solve_buyer_item(world: "World", budget: np.ndarray | None = None
                     ) -> list[tuple[int, tuple[int, ...]]]:
    """組を列挙しない買い手×品の MILP で、余剰の和が最大の（買い手、品のタプル）の組（§4 軸3）。

    変数：x_ij（買い手 i が品 j を取る。使える組だけ作る）、y_i（組の買い手 i の組が成立）。
    制約：組の買い手 i の欲しい各種類 τ で Σ_{j∈τ} x_ij = y_i、単品の買い手は Σ_j x_ij ≤ 1、
    各品は Σ_i x_ij ≤ 1。budget を渡すと Σ_j c_j x_ij ≤ budget_i（単品の買い手は c_j > budget_i の
    変数を作らないことで表す）。
    目的：Σ 単品の余剰 x_ij + Σ_組の買い手 [ y_i·k·v_i·(1+γ) − Σ_j (不満_ij + c_j) x_ij ]
    （World の組の価値の定義 k·v·(1+γ) − Σ不満 から費用の和を引いたもの）。
    値は world の値（インテント型では宣言の値）。返り値は買い手の昇順、品は種類の昇順。
    """
    n_s = world.n_sellers
    c = world.c
    g = world.gain_matrix()
    pen, ok = world.penalty_matrix(), world.feasible_matrix()
    wanted = world.want[:, world.item_type] & ok  # 種類が欲しいもので、必須条件を満たす品

    var_buyer, var_item, obj = [], [], []       # x_ij の変数（y_i は後ろに置く）
    single = ~world.is_bundle
    use = single[:, None] & (g > 0)
    if budget is not None:
        use &= c[None, :] <= budget[:, None]
    si, sj = np.nonzero(use)
    var_buyer.extend(si.tolist())
    var_item.extend(sj.tolist())
    obj.extend(g[si, sj].tolist())
    bundle = np.flatnonzero(world.is_bundle)
    bi, bj = np.nonzero(wanted[bundle])
    bi = bundle[bi]
    var_buyer.extend(bi.tolist())
    var_item.extend(bj.tolist())
    obj.extend((-(pen[bi, bj] + c[bj])).tolist())
    n_x = len(var_buyer)
    var_buyer, var_item = np.array(var_buyer, dtype=int), np.array(var_item, dtype=int)
    y_col = {int(i): n_x + r for r, i in enumerate(bundle)}
    k = world.bundle_size
    obj.extend((k[bundle] * world.v[bundle] * (1.0 + world.complementarity)).tolist())
    n_var = n_x + len(bundle)
    if n_var == 0:
        return []

    rows, cols, vals, lo, hi = [], [], [], [], []
    # 各品は高々1回
    rows.extend(var_item.tolist())
    cols.extend(range(n_x))
    vals.extend([1.0] * n_x)
    lo.extend([-np.inf] * n_s)
    hi.extend([1.0] * n_s)
    r = n_s
    # 単品の買い手は高々1品
    n_single_x = len(si)
    single_row = {int(i): r + q for q, i in enumerate(np.flatnonzero(single))}
    rows.extend(single_row[int(i)] for i in si)
    cols.extend(range(n_single_x))
    vals.extend([1.0] * n_single_x)
    lo.extend([-np.inf] * len(single_row))
    hi.extend([1.0] * len(single_row))
    r += len(single_row)
    # 組の買い手：欲しい各種類で Σ x = y（その種類に使える品が無ければ y = 0 になる）
    col_of = np.arange(n_single_x, n_x)
    for i in bundle:
        mine = col_of[bi == i]
        for tau in np.flatnonzero(world.want[i]):
            sel = mine[world.item_type[var_item[mine]] == tau]
            rows.extend([r] * (len(sel) + 1))
            cols.extend(sel.tolist() + [y_col[int(i)]])
            vals.extend([1.0] * len(sel) + [-1.0])
            lo.append(0.0)
            hi.append(0.0)
            r += 1
        if budget is not None:
            rows.extend([r] * len(mine))
            cols.extend(mine.tolist())
            vals.extend(c[var_item[mine]].tolist())
            lo.append(-np.inf)
            hi.append(float(budget[i]))
            r += 1

    a = csr_matrix((vals, (rows, cols)), shape=(r, n_var))
    res = milp(c=-np.array(obj), constraints=LinearConstraint(a, lo, hi),
               integrality=np.ones(n_var), bounds=Bounds(0.0, 1.0),
               options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(f"MILP が最適解を返さなかった: {res.message}")
    chosen = np.flatnonzero(res.x[:n_x] > 0.5)
    got: dict[int, list[int]] = {}
    for q in chosen:
        got.setdefault(int(var_buyer[q]), []).append(int(var_item[q]))
    return [(i, tuple(sorted(got[i], key=lambda j: (world.item_type[j], j)))) for i in sorted(got)]
