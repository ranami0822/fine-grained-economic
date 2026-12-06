"""世界（買い手・売り手・入札候補）。既存の make_market の上に軸の値を足す。

軸1（好みのばらつきと利幅）は既存の値を変換するだけ。軸2（条件の次元）は乱数列
np.random.default_rng([seed, 2])、軸3（組み合わせ）は [seed, 3] を使う。変換と追加の引きは、
パラメータが切の値と違うときだけ行う（切のとき既存の値とビット単位で同じにするため）。
設計：sim-design.md §3・§4。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .market import Market, make_market
from .scenario import Scenario, axis_is_off, check_implemented
from .solve import Bid

SPEC_DIMS_STREAM = 2  # 軸2の乱数列の番号
BUNDLE_STREAM = 3     # 軸3の乱数列の番号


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
    item_type: np.ndarray   # (n_sellers,) 品の種類 0..K-1
    want: np.ndarray        # (n_buyers, K) bool。単品の買い手は1種類、組の買い手は k 種類が True
    is_bundle: np.ndarray   # (n_buyers,) bool。組の買い手か
    complementarity: float  # γ：組の価値 = k·v·(1+γ) − Σ不満の項
    bundle_candidates: int  # M：宣言の表現力。0 は打ち切りなし、M≥1 は各種類の上位 M 品の直積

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

    @property
    def bundle_size(self) -> np.ndarray:
        """(n_buyers,) 欲しい品の数（単品の買い手は 1、組の買い手は k）。"""
        return self.want.sum(axis=1)

    @property
    def budget(self) -> np.ndarray:
        """(n_buyers,) 実際の予算：単品の買い手は b、組の買い手は b·k（§4 軸3）。"""
        return np.where(self.is_bundle, self.b * self.bundle_size, self.b)

    def penalty_matrix(self) -> np.ndarray:
        """pen[i, j]：好みの次元のずれによる不満の項の和（必須の次元は含まない）。"""
        gap = np.abs(self.t[:, None, :] - self.s[None, :, :])
        return np.where(self.hard[:, None, :], 0.0, self.w[:, None, :] * gap).sum(axis=2)

    def value_matrix(self) -> np.ndarray:
        """val[i, j]：買い手 i が品 j を単品で受け取ったときの価値。

        使えない品（必須条件を満たさない、または種類が違う）は 0。組の買い手には単品の価値は無い（0）。
        """
        val = np.where(self.feasible_matrix(), self.v[:, None] - self.penalty_matrix(), 0.0)
        if self.want.shape[1] > 1 or self.is_bundle.any():
            single_ok = self.want[:, self.item_type] & ~self.is_bundle[:, None]
            val = np.where(single_ok, val, 0.0)
        return val

    def gain_matrix(self) -> np.ndarray:
        """g[i, j]：単品の取引の余剰 = 価値 − 費用。"""
        return self.value_matrix() - self.c[None, :]

    def _bundle_value(self, i: int, items, pen: np.ndarray, ok: np.ndarray) -> float:
        # 欲しい種類を1品ずつ、すべて使える品で揃えたときだけ k·v·(1+γ) − Σ不満。部分や違う種類は 0。
        items = list(items)
        types = sorted(int(x) for x in self.item_type[items])
        if types != [int(x) for x in np.flatnonzero(self.want[i])] or not ok[i, items].all():
            return 0.0
        k = len(items)
        return float(k * self.v[i] * (1.0 + self.complementarity) - pen[i, items].sum())

    def values(self, pairs) -> list[float]:
        """（買い手、品のタプル）ごとの、買い手が受け取る価値（本当の値）。"""
        return self._per_trade(pairs, self.value_matrix(), with_cost=False)

    def gains(self, pairs) -> list[float]:
        """（買い手、品のタプル）ごとの取引の余剰（本当の値）＝ 価値 − 費用の和。"""
        return self._per_trade(pairs, self.gain_matrix(), with_cost=True)

    def _per_trade(self, pairs, single: np.ndarray, with_cost: bool) -> list[float]:
        # 単品の買い手は行列の値そのもの（既存の指標とビット単位で一致させる）
        pen = ok = None
        out = []
        for i, items in pairs:
            if not self.is_bundle[i]:
                (j,) = items
                out.append(single[i, j])
                continue
            if pen is None:
                pen, ok = self.penalty_matrix(), self.feasible_matrix()
            x = self._bundle_value(i, items, pen, ok)
            out.append(x - float(self.c[list(items)].sum()) if with_cost else x)
        return out

    def bids(self) -> list[Bid]:
        """入札候補：この世界の値で余剰が正の候補。

        単品の買い手：（買い手、品）、行優先の順。組の買い手：欲しい各種類で単品の余剰
        （v − 不満 − 費用、使える品だけ）が大きい上位 M 品の直積（M^k 通り）。単品の候補の後に、
        買い手の昇順で並べる。品のタプルは種類の昇順。
        M=0（打ち切りなし）で組の買い手がいるときは列挙しない（solve.solve_buyer_item を使う）。
        """
        g = self.gain_matrix()
        out = [Bid(int(i), (int(j),), float(g[i, j])) for i, j in zip(*np.nonzero(g > 0))]
        if not self.is_bundle.any():
            return out
        if self.bundle_candidates < 1:
            raise ValueError("M=0（打ち切りなし）の組の候補は列挙しない。solve.solve_buyer_item を使う")
        pen, ok = self.penalty_matrix(), self.feasible_matrix()
        for i in np.flatnonzero(self.is_bundle):
            top = []
            for tau in np.flatnonzero(self.want[i]):
                cand = np.flatnonzero((self.item_type == tau) & ok[i])
                score = -pen[i, cand] - self.c[cand]
                top.append(cand[np.argsort(-score, kind="stable")[:self.bundle_candidates]])
            for items in itertools.product(*top):
                items = tuple(int(j) for j in items)
                surplus = self._bundle_value(i, items, pen, ok) - float(self.c[list(items)].sum())
                if surplus > 0:
                    out.append(Bid(int(i), items, surplus))
        return out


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

    # 軸3：品の種類、買い手の欲しい種類、組の買い手（乱数列 k=3）
    item_type = np.zeros(m.n_sellers, dtype=int)
    want = np.ones((m.n_buyers, 1), dtype=bool)
    is_bundle = np.zeros(m.n_buyers, dtype=bool)
    if not axis_is_off(sc, "bundle"):
        K, k = sc.n_types, sc.bundle_size
        if sc.bundle_share > 0 and not 2 <= k <= K:
            raise ValueError(f"bundle_size は 2 以上 n_types 以下（k={k}, K={K}）")
        rng = np.random.default_rng([seed, BUNDLE_STREAM])
        item_type = rng.integers(0, K, size=m.n_sellers)
        single_type = rng.integers(0, K, size=m.n_buyers)
        is_bundle = rng.uniform(0, 1, size=m.n_buyers) < sc.bundle_share
        # 異なる k 種類を一様に：一様乱数の並べ替えの先頭 k 個（全員分引く。β や k で他の値が変わらない）
        order = np.argsort(rng.uniform(0, 1, size=(m.n_buyers, K)), axis=1)
        want = np.zeros((m.n_buyers, K), dtype=bool)
        want[np.arange(m.n_buyers), single_type] = True
        rows = np.flatnonzero(is_bundle)
        want[rows] = False
        want[rows[:, None], order[rows, :k]] = True

    return World(market=m, v=m.v, b=m.b, t=t, w=w, hard=hard, c=c, s=s,
                 hard_tol=sc.hard_tol, item_type=item_type, want=want, is_bundle=is_bundle,
                 complementarity=sc.complementarity,
                 bundle_candidates=sc.bundle_candidates_per_type)
