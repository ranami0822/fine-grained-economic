"""市場モデルの土台（LLMなしの単純なエージェント）。お金は抽象ポイント。

買い手 i: 価値 v、希望の仕様 t∈[0,1]、ずれへの不満の強さ lam、予算 b。
売り手 j: 費用 c、提供する仕様 s∈[0,1]、在庫は1個。
取引の利得（全体の余剰への寄与） g_ij = v_i - lam_i*|t_i - s_j| - c_j。
買い手の効用 = v_i - lam_i*|t_i - s_j| - 価格。価格は予算 b_i 以下でなければならない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Market:
    v: np.ndarray      # 買い手の価値
    t: np.ndarray      # 買い手の希望仕様
    lam: np.ndarray    # ずれへの不満の強さ
    b: np.ndarray      # 買い手の予算
    c: np.ndarray      # 売り手の費用
    s: np.ndarray      # 売り手の仕様

    @property
    def n_buyers(self) -> int:
        return len(self.v)

    @property
    def n_sellers(self) -> int:
        return len(self.c)

    def gain_matrix(self) -> np.ndarray:
        """g[i, j]：買い手 i と売り手 j が取引したときの余剰。"""
        mismatch = np.abs(self.t[:, None] - self.s[None, :])
        return self.v[:, None] - self.lam[:, None] * mismatch - self.c[None, :]


def make_market(n_buyers: int, n_sellers: int, seed: int,
                lam_mean: float = 1.0, value_sigma: float = 0.5,
                budget_ratio: tuple[float, float] = (0.5, 1.5)) -> Market:
    rng = np.random.default_rng(seed)
    v = rng.lognormal(mean=0.0, sigma=value_sigma, size=n_buyers)
    lo, hi = budget_ratio
    b = v * rng.uniform(lo, hi, size=n_buyers)
    t = rng.uniform(0, 1, size=n_buyers)
    lam = rng.exponential(lam_mean, size=n_buyers)
    c = rng.lognormal(mean=-0.5, sigma=value_sigma, size=n_sellers)
    s = rng.uniform(0, 1, size=n_sellers)
    return Market(v=v, t=t, lam=lam, b=b, c=c, s=s)


def efficient_matching(m: Market) -> list[tuple[int, int]]:
    """余剰を最大にする割当（利得が正の組だけ）。比較の上限（ベンチマーク）。"""
    g = m.gain_matrix()
    rows, cols = linear_sum_assignment(-np.maximum(g, 0.0))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if g[i, j] > 0]
