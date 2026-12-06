"""勝者決定。入札候補（買い手、品のタプル、余剰）を受け、選ばれた候補の番号を返す。

厳密解：組の候補が無ければ linear_sum_assignment（速い）、あれば MILP（scipy.optimize.milp）。
乱択の貪欲 solver は後で足す（設計 §4 軸7）。どの solver も同じ形：
solve(bids, n_buyers, n_items) -> list[int]。
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csr_matrix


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
