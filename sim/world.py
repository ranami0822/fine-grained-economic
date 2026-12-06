"""世界（買い手・売り手・入札候補）。既存の make_market の上に軸の値を足す。

軸1（好みのばらつきと利幅）は既存の値を変換するだけ。軸2（条件の次元）は乱数列
np.random.default_rng([seed, 2])、軸3（組み合わせ）は [seed, 3]、軸4（時期と減衰）は [seed, 4] を使う。変換と追加の引きは、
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
TIMING_STREAM = 4     # 軸4の乱数列の番号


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
    arrive: np.ndarray      # (n_buyers,) 買い手の到着期 a_i ∈ {0..T-1}
    listed: np.ndarray      # (n_sellers,) 品の出品期 a_j ∈ {0..T-1}
    expire: np.ndarray      # (n_sellers,) 品の期限 e_j = min(a_j + L − 1, T − 1)（L が None なら T − 1。§4.1）
    deadline: np.ndarray    # (n_buyers,) 買い手の期限 d_i = min(a_i + P − 1, T − 1)
    decay: float            # δ：期 t の取引の価値の項に δ^(t − a_i) をかける（不満・費用にはかけない）
    n_periods: int          # T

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

    def single_usable(self) -> np.ndarray:
        """use[i, j]：単品の買い手 i が品 j を使えるか（必須条件を満たし、種類が欲しいもの）。"""
        use = self.feasible_matrix()
        if self.want.shape[1] > 1 or self.is_bundle.any():
            use = use & self.want[:, self.item_type] & ~self.is_bundle[:, None]
        return use

    def decay_factor(self, i: int, t: int) -> float:
        """δ^(t − a_i)：期 t の取引の価値の項にかける係数（§4 軸4）。"""
        return 1.0 if self.decay == 1.0 else float(self.decay ** (t - self.arrive[i]))

    def live(self, t: int) -> np.ndarray:
        """(n_sellers,) bool：期 t に取引できる品（出品済みで期限内。a_j ≤ t ≤ e_j。§4.1）。"""
        return (self.listed <= t) & (t <= self.expire)

    def earliest_period(self, i: int, items) -> int:
        """買い手 i が品の組を取引できる最も早い期 max(a_i, 品の出品期の最大)。"""
        return int(max(self.arrive[i], self.listed[list(items)].max()))

    def value_matrix(self, period=None) -> np.ndarray:
        """val[i, j]：買い手 i が品 j を単品で受け取ったときの価値。

        使えない品（必須条件を満たさない、または種類が違う）は 0。組の買い手には単品の価値は無い（0）。
        period（スカラーか (n_buyers, n_sellers) に広がる配列）を渡すと、価値の項 v を期 period の
        δ^(period − a_i) で減衰させる。None は減衰なし（到着した期の値）。
        """
        v = self.v[:, None]
        if period is not None and self.decay != 1.0:
            v = v * self.decay ** (np.asarray(period) - self.arrive[:, None])
        return np.where(self.single_usable(), v - self.penalty_matrix(), 0.0)

    def gain_matrix(self, period=None) -> np.ndarray:
        """g[i, j]：単品の取引の余剰 = 価値 − 費用（period は value_matrix と同じ）。"""
        return self.value_matrix(period) - self.c[None, :]

    def _bundle_value(self, i: int, items, pen: np.ndarray, ok: np.ndarray,
                      factor: float = 1.0) -> float:
        # 欲しい種類を1品ずつ、すべて使える品で揃えたときだけ k·v·(1+γ)·factor − Σ不満。
        # 部分や違う種類は 0。factor は減衰 δ^(t − a_i)（不満にはかけない）。
        items = list(items)
        types = sorted(int(x) for x in self.item_type[items])
        if types != [int(x) for x in np.flatnonzero(self.want[i])] or not ok[i, items].all():
            return 0.0
        k = len(items)
        return float(k * self.v[i] * (1.0 + self.complementarity) * factor - pen[i, items].sum())

    def values(self, pairs, periods=None) -> list[float]:
        """（買い手、品のタプル）ごとの、買い手が受け取る価値（本当の値、期の減衰込み）。

        periods：各取引の期。None は各取引の最も早い取引可能期（earliest_period）。そのとき、
        最も早い取引可能期が品の期限 e_j を過ぎる組は取引できないので、価値 0 とする（§4.1）。
        """
        return self._per_trade(pairs, periods, with_cost=False)

    def gains(self, pairs, periods=None) -> list[float]:
        """（買い手、品のタプル）ごとの取引の余剰（本当の値）＝ 価値 − 費用の和。periods は values と同じ。"""
        return self._per_trade(pairs, periods, with_cost=True)

    def _per_trade(self, pairs, periods, with_cost: bool) -> list[float]:
        # 単品の買い手で減衰が無い（係数 1）ときは行列の値そのもの（既存の指標とビット単位で一致させる）
        single = self.gain_matrix() if with_cost else self.value_matrix()
        pen = ok = use = None
        out = []
        for q, (i, items) in enumerate(pairs):
            t = self.earliest_period(i, items) if periods is None else int(periods[q])
            if periods is None and t > self.expire[list(items)].min():
                out.append(-float(self.c[list(items)].sum()) if with_cost else 0.0)
                continue
            f = self.decay_factor(i, t)
            if not self.is_bundle[i] and f == 1.0:
                (j,) = items
                out.append(single[i, j])
                continue
            if pen is None:
                pen, ok, use = self.penalty_matrix(), self.feasible_matrix(), self.single_usable()
            if not self.is_bundle[i]:
                (j,) = items
                x = float(self.v[i] * f - pen[i, j]) if use[i, j] else 0.0
            else:
                x = self._bundle_value(i, items, pen, ok, f)
            out.append(x - float(self.c[list(items)].sum()) if with_cost else x)
        return out

    def pair_periods(self, at: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(period, valid)：(n_buyers, n_sellers) の、組（i, j）を評価する期と、取引できるか。

        at=None（比較の上限）：最も早い取引可能期 max(a_i, a_j)、それが買い手の期限 d_i と品の期限 e_j
        以内なら取引できる。
        at=t（オンラインの期 t）：期 t。買い手が期 t にいて（a_i ≤ t ≤ d_i）品が期 t に取引できる
        （a_j ≤ t ≤ e_j）なら。
        """
        shape = (self.n_buyers, self.n_sellers)
        if at is None:
            period = np.maximum(self.arrive[:, None], self.listed[None, :])
            return period, (period <= self.deadline[:, None]) & (period <= self.expire[None, :])
        present = (self.arrive <= at) & (at <= self.deadline)
        return np.full(shape, at), present[:, None] & self.live(at)[None, :]

    def bids(self, at: int | None = None, buyers: np.ndarray | None = None,
             items: np.ndarray | None = None) -> list[Bid]:
        """入札候補：この世界の値で余剰が正の候補。

        単品の買い手：（買い手、品）、行優先の順。組の買い手：欲しい各種類で単品の余剰
        （v − 不満 − 費用、使える品だけ）が大きい上位 M 品（到着期に固定。下記）の直積（M^k 通り）。単品の候補の後に、
        買い手の昇順で並べる。品のタプルは種類の昇順。
        M=0（打ち切りなし）で組の買い手がいるときは列挙しない（solve.solve_buyer_item を使う）。
        軸4：at=None は各候補を最も早い取引可能期で評価し、期限を過ぎる候補は除く（比較の上限）。
        at=t は期 t にいる買い手と出品済みの品だけ、期 t の値で（オンライン）。buyers・items（bool）は
        さらに絞る（未成立の買い手、残っている品）。組の上位 M 品は、買い手の到着期 a_i に、その時点で
        取引できる（出品済みで期限内。live(a_i)）使える品の中から1回だけ選んで固定する（設計 §4 軸3 の追記）。
        at=None の組の期は a_i（候補はすべて a_i に取引できる）なので、品の期限は満たされる。
        後から出品された品や、売れた品の代わりは候補に入らない。組は、固定した候補のうち、
        いま取れる品（at や items で絞った後）だけで作れるものを使う。
        """
        period, valid = self.pair_periods(at)
        if buyers is not None:
            valid &= buyers[:, None]
        if items is not None:
            valid &= items[None, :]
        g = self.gain_matrix() if self.decay == 1.0 else self.gain_matrix(period)
        out = [Bid(int(i), (int(j),), float(g[i, j])) for i, j in zip(*np.nonzero(valid & (g > 0)))]
        if not self.is_bundle.any():
            return out
        if self.bundle_candidates < 1:
            raise ValueError("M=0（打ち切りなし）の組の候補は列挙しない。solve.solve_buyer_item を使う")
        pen, ok = self.penalty_matrix(), self.feasible_matrix()
        for i in np.flatnonzero(self.is_bundle):
            top = []
            for tau in np.flatnonzero(self.want[i]):
                cand = np.flatnonzero((self.item_type == tau) & ok[i] & self.live(int(self.arrive[i])))
                score = -pen[i, cand] - self.c[cand]
                top.append(cand[np.argsort(-score, kind="stable")[:self.bundle_candidates]])
            for combo in itertools.product(*top):
                combo = tuple(int(j) for j in combo)
                if not valid[i, list(combo)].all():
                    continue
                t = self.earliest_period(i, combo) if at is None else at
                surplus = (self._bundle_value(i, combo, pen, ok, self.decay_factor(i, t))
                           - float(self.c[list(combo)].sum()))
                if surplus > 0:
                    out.append(Bid(int(i), combo, surplus))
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

    # 軸4：買い手の到着・品の出品・期限（乱数列 k=4。乱数は T だけに依る）
    T = sc.n_periods
    arrive = np.zeros(m.n_buyers, dtype=int)
    listed = np.zeros(m.n_sellers, dtype=int)
    if not axis_is_off(sc, "timing"):
        patience = T if sc.patience is None else sc.patience
        if T < 1 or patience < 1 or sc.batch_interval < 1 or not 0.0 < sc.decay <= 1.0:
            raise ValueError(f"軸4のパラメータが範囲外（T={T}, P={patience}, "
                             f"batch_interval={sc.batch_interval}, δ={sc.decay}）")
        rng = np.random.default_rng([seed, TIMING_STREAM])
        arrive = rng.integers(0, T, size=m.n_buyers)
        listed = rng.integers(0, T, size=m.n_sellers)
        deadline = np.minimum(arrive + patience - 1, T - 1)
    else:
        deadline = np.zeros(m.n_buyers, dtype=int)
    # 品の期限（§4.1。乱数は引かない）
    if sc.item_lifetime is None:
        expire = np.full(m.n_sellers, T - 1, dtype=int)
    else:
        if isinstance(sc.item_lifetime, bool) or not isinstance(sc.item_lifetime, (int, np.integer)):
            raise ValueError(f"軸4の item_lifetime は整数か None（L={sc.item_lifetime!r}）")
        if sc.item_lifetime < 1:
            raise ValueError(f"軸4の item_lifetime は 1 以上（L={sc.item_lifetime}）")
        expire = np.minimum(listed + sc.item_lifetime - 1, T - 1)

    return World(market=m, v=m.v, b=m.b, t=t, w=w, hard=hard, c=c, s=s,
                 hard_tol=sc.hard_tol, item_type=item_type, want=want, is_bundle=is_bundle,
                 complementarity=sc.complementarity,
                 bundle_candidates=sc.bundle_candidates_per_type,
                 arrive=arrive, listed=listed, expire=expire, deadline=deadline,
                 decay=float(sc.decay),
                 n_periods=T)
