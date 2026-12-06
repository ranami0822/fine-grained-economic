"""勝者決定。入札候補（買い手、品のタプル、余剰）を受け、選ばれた候補の番号を返す。

今は単品の厳密解（linear_sum_assignment）だけ。組（MILP）と乱択の貪欲 solver は後で足す
（設計 §4 軸3・軸7）。どの solver も同じ形：solve(bids, n_buyers, n_items) -> list[int]。
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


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
        raise NotImplementedError("組の勝者決定（MILP）は未実装（軸3）")
    w = np.zeros((n_buyers, n_items))
    index = np.full((n_buyers, n_items), -1, dtype=int)
    for k, b in enumerate(bids):
        j = b.items[0]
        if b.surplus > w[b.buyer, j]:
            w[b.buyer, j] = b.surplus
            index[b.buyer, j] = k
    rows, cols = linear_sum_assignment(-w)
    return [int(index[i, j]) for i, j in zip(rows, cols) if w[i, j] > 0]
