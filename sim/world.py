"""世界（買い手・売り手・入札候補）。既存の make_market の上に軸の値を足す。

軸1（好みのばらつきと利幅）は既存の値を変換するだけ。軸2（条件の次元）は乱数列
np.random.default_rng([seed, 2]) を使う。変換と追加の引きは、パラメータが切の値と違うときだけ
行う（切のとき既存の値とビット単位で同じにするため）。設計：sim-design.md §3・§4。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import Market, make_market
from .scenario import Scenario, check_implemented
from .solve import Bid

SPEC_DIMS_STREAM = 2  # 軸2の乱数列の番号


@dataclass(frozen=True, eq=False)
class World:
    market: Market     # 元になった既存の市場（変換前）
    v: np.ndarray      # (n_buyers,) 価値
    b: np.ndarray      # (n_buyers,) 予算
    t: np.ndarray      # (n_buyers, D) 希望仕様。次元0は既存の t（軸1の変換後）
    w: np.ndarray      # (n_buyers, D) ずれへの不満の重み。次元0は既存の lam（軸1の変換後）
    hard: np.ndarray   # (n_buyers, D) bool。True の次元は必須条件（不満の項なし）
    c: np.ndarray      # (n_sellers,) 費用（軸1の変換後）
    s: np.ndarray      # (n_sellers, D) 仕様
    hard_tol: float    # 必須条件の許容幅 τ

    @property
    def n_buyers(self) -> int:
        return len(self.v)

    @property
    def n_sellers(self) -> int:
        return len(self.c)

    @property
    def spec_dims(self) -> int:
        return self.t.shape[1]

    @property
    def lam(self) -> np.ndarray:
        return self.w[:, 0]

    def feasible_matrix(self) -> np.ndarray:
        """ok[i, j]：品 j が買い手 i の必須条件をすべて満たすか。"""
        gap = np.abs(self.t[:, None, :] - self.s[None, :, :])
        return ~np.any(self.hard[:, None, :] & (gap > self.hard_tol), axis=2)

    def value_matrix(self) -> np.ndarray:
        """val[i, j]：買い手 i が品 j を受け取ったときの価値。使えない品は 0。"""
        gap = np.abs(self.t[:, None, :] - self.s[None, :, :])
        penalty = np.where(self.hard[:, None, :], 0.0, self.w[:, None, :] * gap).sum(axis=2)
        return np.where(self.feasible_matrix(), self.v[:, None] - penalty, 0.0)

    def gain_matrix(self) -> np.ndarray:
        """g[i, j]：取引の余剰 = 価値 − 費用。"""
        return self.value_matrix() - self.c[None, :]

    def bids(self) -> list[Bid]:
        """入札候補：この世界の値で余剰が正の（買い手、品）の組。行優先の順。"""
        g = self.gain_matrix()
        return [Bid(int(i), (int(j),), float(g[i, j])) for i, j in zip(*np.nonzero(g > 0))]


def make_world(scenario: Scenario, seed: int) -> World:
    m = make_market(scenario.n_buyers, scenario.n_sellers, seed,
                    lam_mean=scenario.lam_mean, value_sigma=scenario.value_sigma,
                    budget_ratio=scenario.budget_ratio)
    return world_from_market(m, scenario, seed)


def world_from_market(m: Market, scenario: Scenario, seed: int) -> World:
    """既存の Market に軸を足して World にする（make_market の乱数は使い直さない）。"""
    check_implemented(scenario)
    sc = scenario
    lam_bar = sc.lam_mean

    # 軸1：既存の値の変換（切の値なら触らない）
    t0, lam, c = m.t, m.lam, m.c
    if sc.pref_concentration != 0.0:
        t0 = (1.0 - sc.pref_concentration) * t0 + sc.pref_concentration * 0.5
    if sc.lam_spread != 1.0:
        lam = lam_bar * (1.0 + sc.lam_spread * (lam / lam_bar - 1.0))
    if sc.margin_shift != 0.0:
        c = c * np.exp(sc.margin_shift)

    # 軸2：次元 d≥1 と必須条件（乱数列 k=2）
    d_extra = sc.spec_dims - 1
    t, s, w = t0[:, None], m.s[:, None], lam[:, None]
    hard = np.zeros((m.n_buyers, sc.spec_dims), dtype=bool)
    if d_extra > 0 or sc.hard_share != 0.0:
        rng = np.random.default_rng([seed, SPEC_DIMS_STREAM])
        t_x = rng.uniform(0, 1, size=(m.n_buyers, d_extra))
        s_x = rng.uniform(0, 1, size=(m.n_sellers, d_extra))
        w_x = rng.exponential(lam_bar, size=(m.n_buyers, d_extra))
        if sc.lam_spread != 1.0:
            w_x = lam_bar * (1.0 + sc.lam_spread * (w_x / lam_bar - 1.0))
        hard = rng.uniform(0, 1, size=(m.n_buyers, sc.spec_dims)) < sc.hard_share
        t = np.hstack([t, t_x])
        s = np.hstack([s, s_x])
        w = np.hstack([w, w_x])

    return World(market=m, v=m.v, b=m.b, t=t, w=w, hard=hard, c=c, s=s,
                 hard_tol=sc.hard_tol)
