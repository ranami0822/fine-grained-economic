"""作り直しのモデル：需要度と資産から、システムが分配と金額を決める。設計：sim-design-need.md。

これまでの World（sim/world.py）とは別の世界 NeedWorld を作る。市場の原理（一番高い値段に応じる、
支払う意思の大きい人に配る、欲しさから価格を決める）は need_solver では使わない。市場の原理は
比べる相手（market_fcfs・market_asset_order）にだけ現れる。

仕組みはすべて (world, scenario, seed) -> NeedResult。
- need_solver：§3。分配は MILP（Σ d_i f_ij x_ij の最大化）、金額は累進の規則と水を満たす形の支払い。
- market_fcfs：§3.4 先着順（無作為の順）。定価 c_j(1+markup) が cap_i 以下で、合い具合が最大で正の品を買う。
- market_asset_order：§3.4 同じ買い方を資産の多い順に。

乱数列（np.random.default_rng([seed, 番号])）：
- 20：買い手の需要度と資産（正規コピュラ）
- 21：仕様（買い手の t・重み・必須条件、売り手の s）
- 22：売り手の費用・残り数・目標金額の倍率・資産
- 23：先着順の順番（market_fcfs）
番号は sim/world.py（2〜4）・sim/engine.py（5・6・8）と重ならないように選んだ。

合い具合 f_ij（§2）：sim/world.py の World は Market を土台にしているので流用せず、同じ考え方を
ここで単純に実装する。t_i, s_j ∈ [0,1]^D、重み w_id、必須の次元は |t_id − s_jd| > hard_tol なら f = 0。
好みの次元（必須でない次元）だけで f = max(0, 1 − Σ w_id |t_id − s_jd| / Σ w_id)。World と同じく
必須の次元は不満の項に入れない。すべての次元が必須の買い手は、満たせば f = 1。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import beta, norm, spearmanr

NEED_STREAM = 20    # 買い手の需要度と資産
SPEC_STREAM = 21    # 仕様
SELLER_STREAM = 22  # 売り手
FCFS_STREAM = 23    # 先着順の順番

FUND_MARGIN = 1e-7  # §3.1 お金の制約の右辺の余裕（MILP の許容誤差で Σcap がわずかに Σc を下回らないように）
TARGET_GRID = 101   # collect="target" で R を探す格子の点の数
MILP_TIME_LIMIT = 60.0  # §3.1 の MILP の時間の上限（秒）。超えたら「時間切れ」として結果に記録する


@dataclass(frozen=True)
class NeedScenario:
    n_buyers: int = 60
    n_sellers: int = 60
    # 買い手
    need_asset_corr: float = 0.0  # ρ：需要度と資産の相関（正規コピュラ）
    asset_sigma: float = 1.0      # 資産の対数正規の σ（中央値 1）
    cap_frac: float = 0.3         # κ：払える上限 cap_i = κ·A_i
    # 仕様（今の Scenario の既定値と同じ）
    spec_dims: int = 1
    hard_share: float = 0.0
    hard_tol: float = 0.2
    # 売り手
    cost_low: float = 0.1         # 費用 c_j ~ 一様(cost_low, cost_high)
    cost_high: float = 0.5
    stock_extra_mean: float = 1.0  # 残り数 k_j = 1 + Poisson(stock_extra_mean)
    target_ratio_max: float = 2.0  # 目標金額 G_j = c_j·k_j × 一様(1, target_ratio_max)
    seller_asset_sigma: float = 1.0  # 売り手の資産 B_j の対数正規の σ（中央値 1）
    # システムの金額（§3.2）
    price_eta: float = 1.0        # η
    price_eps: float = 0.05       # ε
    price_need: bool = True       # False：ω から需要度の項 (1 − d + ε) を外す（plan.md H-14。資産だけの累進）
    collect: str = "cost"         # "cost" か "target"
    # 比べる相手（§3.4）
    markup: float = 0.2

    def __post_init__(self):
        bad = []
        if self.n_buyers < 1 or self.n_sellers < 1:
            bad.append("n_buyers・n_sellers は 1 以上")
        if not -1.0 <= self.need_asset_corr <= 1.0:
            bad.append("need_asset_corr は [-1, 1]")
        if self.asset_sigma < 0 or self.seller_asset_sigma < 0:
            bad.append("asset_sigma・seller_asset_sigma は 0 以上")
        if not 0.0 < self.cap_frac <= 1.0:
            bad.append("cap_frac は (0, 1]")
        if self.spec_dims < 1:
            bad.append("spec_dims は 1 以上")
        if not 0.0 <= self.hard_share <= 1.0:
            bad.append("hard_share は [0, 1]")
        if self.hard_tol < 0:
            bad.append("hard_tol は 0 以上")
        if not 0.0 < self.cost_low <= self.cost_high:
            bad.append("0 < cost_low ≤ cost_high")
        if self.stock_extra_mean < 0:
            bad.append("stock_extra_mean は 0 以上")
        if self.target_ratio_max < 1.0:
            bad.append("target_ratio_max は 1 以上")
        if self.price_eta < 0:
            bad.append("price_eta は 0 以上")
        if self.price_eps <= 0:
            bad.append("price_eps は正")
        if self.collect not in ("cost", "target"):
            bad.append('collect は "cost" か "target"')
        if self.markup < 0:
            bad.append("markup は 0 以上")
        if bad:
            raise ValueError("NeedScenario の値が不正：" + "、".join(bad))


@dataclass(frozen=True, eq=False)
class NeedWorld:
    d: np.ndarray      # (n_buyers,) 需要度 ∈ (0, 1]
    A: np.ndarray      # (n_buyers,) 資産 > 0
    cap: np.ndarray    # (n_buyers,) 払える上限 κ·A_i
    t: np.ndarray      # (n_buyers, D) 希望仕様
    w: np.ndarray      # (n_buyers, D) ずれへの敏感さ
    hard: np.ndarray   # (n_buyers, D) bool。必須の次元
    hard_tol: float
    c: np.ndarray      # (n_sellers,) 1個あたりの費用
    k: np.ndarray      # (n_sellers,) int 残り数 ≥ 1
    G: np.ndarray      # (n_sellers,) 目標金額
    B: np.ndarray      # (n_sellers,) 資産 > 0
    s: np.ndarray      # (n_sellers, D) 仕様

    @property
    def n_buyers(self) -> int:
        return len(self.d)

    @property
    def n_sellers(self) -> int:
        return len(self.c)

    def fit_matrix(self) -> np.ndarray:
        """f[i, j] ∈ [0, 1]：合い具合（モジュールの説明を参照）。"""
        gap = np.abs(self.t[:, None, :] - self.s[None, :, :])
        ok = ~np.any(self.hard[:, None, :] & (gap > self.hard_tol), axis=2)
        soft_w = np.where(self.hard, 0.0, self.w)            # (n_buyers, D)
        pen = (soft_w[:, None, :] * gap).sum(axis=2)
        tot = soft_w.sum(axis=1)[:, None]
        f = np.where(tot > 0, 1.0 - pen / np.where(tot > 0, tot, 1.0), 1.0)
        return np.where(ok, np.maximum(f, 0.0), 0.0)


@dataclass(frozen=True, eq=False)
class NeedResult:
    assign: np.ndarray   # (n_buyers,) int。受け取った売り手の番号、無ければ −1
    price: np.ndarray    # (n_buyers,) 払った額（受け取らなかった買い手は 0）
    payout: np.ndarray   # (n_sellers,) 受け取った額
    empty: bool = False  # §3.3「成立なし」：お金の制約を満たす分配が無く、誰も受け取らなかった
    collected: float = 0.0  # 集めた額 R
    info: dict = field(default_factory=dict)

    @property
    def sold(self) -> np.ndarray:
        """(n_sellers,) 売った数。"""
        n_sellers = len(self.payout)
        a = self.assign[self.assign >= 0]
        return np.bincount(a, minlength=n_sellers)


def make_need_world(sc: NeedScenario, seed: int) -> NeedWorld:
    """§2 の世界。乱数列はモジュールの説明を参照。"""
    n, m, dims = sc.n_buyers, sc.n_sellers, sc.spec_dims
    rng = np.random.default_rng([seed, NEED_STREAM])
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    rho = sc.need_asset_corr
    za = rho * z1 + np.sqrt(1.0 - rho * rho) * z2
    u = np.clip(norm.cdf(z1), 1e-12, 1.0 - 1e-12)
    d = beta.ppf(u, 2.0, 2.0)
    A = np.exp(sc.asset_sigma * za)

    rng = np.random.default_rng([seed, SPEC_STREAM])
    t = rng.uniform(0.0, 1.0, size=(n, dims))
    w = rng.uniform(0.5, 1.5, size=(n, dims))
    hard = rng.uniform(0.0, 1.0, size=(n, dims)) < sc.hard_share
    s = rng.uniform(0.0, 1.0, size=(m, dims))

    rng = np.random.default_rng([seed, SELLER_STREAM])
    c = rng.uniform(sc.cost_low, sc.cost_high, size=m)
    k = 1 + rng.poisson(sc.stock_extra_mean, size=m)
    G = c * k * rng.uniform(1.0, sc.target_ratio_max, size=m)
    B = np.exp(sc.seller_asset_sigma * rng.standard_normal(m))
    return NeedWorld(d=d, A=A, cap=sc.cap_frac * A, t=t, w=w, hard=hard, hard_tol=sc.hard_tol,
                     c=c, k=k.astype(int), G=G, B=B, s=s)


# ---- §3.1 分配 ----

def allocate(world: NeedWorld, funding: bool = True) -> np.ndarray:
    """Σ d_i f_ij x_ij を最大にする分配。assign（無ければ −1）を返す（allocate_info の assign）。"""
    return allocate_info(world, funding)[0]


def allocate_info(world: NeedWorld, funding: bool = True) -> tuple[np.ndarray, dict]:
    """Σ d_i f_ij x_ij を最大にする分配と、解いたときの情報。

    変数は f_ij > 0 の組だけ（合わない品を、お金の制約を緩めるためだけに渡すことはしない）。
    funding=False はお金の制約なしの上限（§4 の分母）。価格・予算・資産の大小は目的に入れない。
    MILP は時間の上限 MILP_TIME_LIMIT 秒で打ち切る。情報 status："ok"、"no_fit"（合う組が無い）、
    "timeout"（時間内に解が無い。assign はすべて −1）、"timeout_feasible"（時間内の最良の解。最適とは限らない）。
    お金の制約は解いたあとに正確に確かめ直し、許容誤差で破れていたら、目的への寄与（d·f）の小さい順に
    cap − c が負の受け取りを外して直す（"repaired" に外した数）。
    """
    n, m = world.n_buyers, world.n_sellers
    f = world.fit_matrix()
    ii, jj = np.nonzero(f > 0)
    assign = np.full(n, -1, dtype=int)
    info = {"status": "ok", "gap": 0.0, "repaired": 0}
    if len(ii) == 0:
        info["status"] = "no_fit"
        return assign, info
    nv = len(ii)
    obj = world.d[ii] * f[ii, jj]
    rows = [np.zeros((n, nv)), np.zeros((m, nv))]
    rows[0][ii, np.arange(nv)] = 1.0
    rows[1][jj, np.arange(nv)] = 1.0
    lo = [np.full(n, -np.inf), np.full(m, -np.inf)]
    hi = [np.ones(n), world.k.astype(float)]
    if funding:
        rows.append((world.cap[ii] - world.c[jj])[None, :])
        lo.append(np.array([FUND_MARGIN]))
        hi.append(np.array([np.inf]))
    res = milp(c=-obj, constraints=LinearConstraint(np.vstack(rows), np.concatenate(lo), np.concatenate(hi)),
               integrality=np.ones(nv), bounds=Bounds(0.0, 1.0),
               options={"mip_rel_gap": 0.0, "time_limit": MILP_TIME_LIMIT, "disp": False})
    if res.x is None:
        if res.status == 1:  # 時間・繰り返しの上限
            info["status"] = "timeout"
            return assign, info
        if funding and res.status == 2:  # お金の制約を満たす分配が無い（x = 0 も許容誤差で落ちたとき）
            return assign, info
        raise RuntimeError(f"MILP が解けなかった：{res.message}")
    if res.status == 1:
        info["status"] = "timeout_feasible"
    info["gap"] = float(getattr(res, "mip_gap", 0.0) or 0.0)
    x = np.round(res.x).astype(bool)
    assign[ii[x]] = jj[x]
    if funding:
        win = np.flatnonzero(assign >= 0)
        slack = float((world.cap[win] - world.c[assign[win]]).sum())
        if slack < 0:
            neg = [i for i in win if world.cap[i] - world.c[assign[i]] < 0]
            neg.sort(key=lambda i: (world.d[i] * f[i, assign[i]], i))
            for i in neg:
                if slack >= 0:
                    break
                slack -= world.cap[i] - world.c[assign[i]]
                assign[i] = -1
                info["repaired"] += 1
    return assign, info


# ---- §3.2 金額 ----

def price_weights(world: NeedWorld, sc: NeedScenario) -> np.ndarray:
    """ω_i = (A_i / 資産の中央値)^η × (1 − d_i + ε)。中央値は世界の買い手全員の資産。
    price_need=False のときは需要度の項を外し ω_i = (A_i / 資産の中央値)^η（plan.md H-14）。"""
    w = (world.A / np.median(world.A)) ** sc.price_eta
    return w * (1.0 - world.d + sc.price_eps) if sc.price_need else w


def progressive_prices(cap: np.ndarray, omega: np.ndarray, R: float) -> np.ndarray:
    """p_i = min(cap_i, λ·ω_i)、Σp = R になる λ を二分法で決める。R ≤ Σcap が前提。"""
    if len(cap) == 0 or R <= 0:
        return np.zeros(len(cap))
    if R >= cap.sum():
        return cap.copy()
    lo, hi = 0.0, float(np.max(cap / omega))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if np.minimum(cap, mid * omega).sum() < R:
            lo = mid
        else:
            hi = mid
    p_lo, p_hi = np.minimum(cap, lo * omega), np.minimum(cap, hi * omega)
    return p_lo if abs(p_lo.sum() - R) < abs(p_hi.sum() - R) else p_hi


def water_fill(base: np.ndarray, target: np.ndarray, assets: np.ndarray, extra: float,
               eligible: np.ndarray) -> np.ndarray:
    """§3.2 売り手に渡す額：base（売った数×費用）に、残り extra を、目標に届いていない eligible な売り手へ
    資産の少ない順に、目標に届くまで足す。"""
    pay = base.astype(float).copy()
    for j in np.argsort(assets, kind="stable"):
        if extra <= 0:
            break
        if not eligible[j]:
            continue
        add = min(extra, max(0.0, target[j] - pay[j]))
        pay[j] += add
        extra -= add
    return pay


def gini(x: np.ndarray) -> float:
    """非負の値のジニ係数 Σ_i Σ_j |x_i − x_j| / (2 n² 平均)。全員 0 なら 0。"""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float(np.sum((2 * ranks - n - 1) * x) / (n * x.sum()))


def money_after(world: NeedWorld, res: NeedResult) -> np.ndarray:
    """取引のあとのお金だけ（参考）：買い手 A_i − p_i、売り手 B_j + 受け取った額。"""
    return np.concatenate([world.A - res.price, world.B + res.payout])


def wealth_before(world: NeedWorld) -> np.ndarray:
    """取引の前の豊かさ（§3.3。品も数える。品は費用 c_j で数える）：買い手 A_i、売り手 B_j + k_j c_j。"""
    return np.concatenate([world.A, world.B + world.k * world.c])


def _wealth(world: NeedWorld, assign: np.ndarray, price: np.ndarray, payout: np.ndarray) -> np.ndarray:
    win = assign >= 0
    got = np.zeros(world.n_buyers)
    got[win] = world.c[assign[win]]
    sold = np.bincount(assign[win], minlength=world.n_sellers)
    return np.concatenate([world.A - price + got, world.B + (world.k - sold) * world.c + payout])


def wealth_after(world: NeedWorld, res: NeedResult) -> np.ndarray:
    """取引のあとの豊かさ（§3.3。品も数える）：買い手 A_i − p_i + 受け取った品の費用、
    売り手 B_j + 残った品の費用 + 受け取った額。"""
    return _wealth(world, res.assign, res.price, res.payout)


def _settle(world: NeedWorld, assign: np.ndarray, omega: np.ndarray, R: float):
    win = assign >= 0
    price = np.zeros(world.n_buyers)
    price[win] = progressive_prices(world.cap[win], omega[win], R)
    sold = np.bincount(assign[win], minlength=world.n_sellers)
    base = sold * world.c
    payout = water_fill(base, world.G, world.B, price.sum() - base.sum(), sold > 0)
    return price, payout


def search_R(world: NeedWorld, assign: np.ndarray, omega: np.ndarray, r_cost: float, r_max: float,
             g_ref: float) -> float:
    """collect="target" の R：[r_cost, r_max] で、取引後のジニ係数（品も数える）が g_ref 以下になる最大の R。
    格子（TARGET_GRID 点）で満たす最大の点を探し、次の格子点とのあいだを二分法で詰める
    （ジニ係数は R に単調とは限らないので近似）。満たす点が無ければ r_cost。"""
    def ok(r):
        p, pay = _settle(world, assign, omega, r)
        return gini(_wealth(world, assign, p, pay)) <= g_ref + 1e-12

    grid = np.linspace(r_cost, r_max, TARGET_GRID)
    good = [g for g in grid if ok(g)]
    if not good:
        return r_cost
    R = float(good[-1])
    if R < r_max:
        lo, hi = R, float(grid[np.searchsorted(grid, R, side="right")])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        R = lo
    return R


def need_solver(world: NeedWorld, sc: NeedScenario, seed: int) -> NeedResult:
    """§3 システムが分配と金額を決める。市場の原理は使わない。

    collect="target" のとき R は [Σc, min(売った売り手の Σ目標, 受け取った買い手の Σcap)] で、
    取引後のジニ係数が同じ世界の先着順以下になる最大の R。格子（TARGET_GRID 点）で満たす最大の点を探し、
    次の格子点とのあいだを二分法で詰める（ジニ係数は R に単調とは限らないので近似）。
    満たす点が無ければ R = Σc（合意なしは need_evaluate が数える）。
    """
    assign, ainfo = allocate_info(world, funding=True)
    win = assign >= 0
    if not win.any():
        return NeedResult(assign=assign, price=np.zeros(world.n_buyers), payout=np.zeros(world.n_sellers),
                          empty=True, collected=0.0,
                          info={"R_cost": 0.0, "milp_status": ainfo["status"], "milp_gap": ainfo["gap"],
                                "repaired": ainfo["repaired"]})
    omega = price_weights(world, sc)
    sold = np.bincount(assign[win], minlength=world.n_sellers)
    r_cost = float((sold * world.c).sum())
    R = r_cost
    if sc.collect == "target":
        r_max = max(r_cost, min(float(world.G[sold > 0].sum()), float(world.cap[win].sum())))
        g_ref = gini(wealth_after(world, market_fcfs(world, sc, seed)))
        R = search_R(world, assign, omega, r_cost, r_max, g_ref)
    price, payout = _settle(world, assign, omega, R)
    return NeedResult(assign=assign, price=price, payout=payout, collected=float(price.sum()),
                      info={"R_cost": r_cost, "R_target": R, "milp_status": ainfo["status"],
                            "milp_gap": ainfo["gap"], "repaired": ainfo["repaired"]})


# ---- §3.4 比べる相手（今の市場） ----

def _market(world: NeedWorld, sc: NeedScenario, order: np.ndarray) -> NeedResult:
    f = world.fit_matrix()
    posted = world.c * (1.0 + sc.markup)
    left = world.k.copy()
    assign = np.full(world.n_buyers, -1, dtype=int)
    price = np.zeros(world.n_buyers)
    payout = np.zeros(world.n_sellers)
    for i in order:
        cand = np.where((left > 0) & (posted <= world.cap[i]) & (f[i] > 0), f[i], -np.inf)
        j = int(np.argmax(cand))
        if not np.isfinite(cand[j]):
            continue
        assign[i], price[i] = j, posted[j]
        payout[j] += posted[j]
        left[j] -= 1
    return NeedResult(assign=assign, price=price, payout=payout, collected=float(price.sum()))


def market_fcfs(world: NeedWorld, sc: NeedScenario, seed: int) -> NeedResult:
    """先着順：買い手が無作為の順（乱数列 [seed, 23]）に、定価が cap_i 以下で合い具合が最大で正の品を買う。"""
    order = np.random.default_rng([seed, FCFS_STREAM]).permutation(world.n_buyers)
    return _market(world, sc, order)


def market_asset_order(world: NeedWorld, sc: NeedScenario, seed: int) -> NeedResult:
    """資産順：同じ買い方を資産の多い順に（同じ資産は番号順）。"""
    return _market(world, sc, np.argsort(-world.A, kind="stable"))


NEED_MECHANISMS = {
    "need_solver": need_solver,
    "market_fcfs": market_fcfs,
    "market_asset_order": market_asset_order,
}


# ---- §4 指標 ----

def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    # 2人未満は nan。どちらかが定数なら 0（順位の関係なし。市場の定価では価格/費用が一定）。
    if len(x) < 2:
        return float("nan")
    if np.ptp(x) <= 1e-12 * np.max(np.abs(x)) or np.ptp(y) <= 1e-12 * np.max(np.abs(y)):
        return 0.0
    return float(spearmanr(x, y)[0])


def need_evaluate(world: NeedWorld, sc: NeedScenario, res: NeedResult, seed: int) -> dict:
    """§4 の指標を平らな dict で返す。

    市場の余剰（参考）は出さない：この世界に価値 v が無く、代わりに払える上限を価値に置くと、
    豊かな人に配るほど高く数える物差しになるため（2026-12-06 のレビュー）。
    """
    f = world.fit_matrix()
    win = res.assign >= 0
    wi = np.flatnonzero(win)
    wj = res.assign[win]
    met = float((world.d[wi] * f[wi, wj]).sum())
    upper_assign = allocate(world, funding=False)
    ui = np.flatnonzero(upper_assign >= 0)
    upper = float((world.d[ui] * f[ui, upper_assign[ui]]).sum())
    ratio = np.full(world.n_buyers, np.nan)
    ratio[wi] = res.price[wi] / world.c[wj]

    out = {
        "n_trades": int(win.sum()),
        "no_allocation": int(res.empty),
        # 成立なしの理由（need_solver だけ）：合う組が無い／MILP の時間切れ
        "no_fit": int(res.info.get("milp_status") == "no_fit"),
        "milp_timeout": int(str(res.info.get("milp_status", "")).startswith("timeout")),
        "funding_repaired": int(res.info.get("repaired", 0)),
        # お金の制約の余裕 Σ(cap − c)（受け取った人）と、制約が分配を変えたか（上限より目的が小さい）
        "funding_slack": float((world.cap[wi] - world.c[wj]).sum()),
        "funding_changed": int(met < upper - 1e-9),
        "need_met_share": met / upper if upper > 0 else float("nan"),
        "unmet_need_share": float(world.d[~win].sum() / world.d.sum()),
        "collected": float(res.price.sum()),
        "cost_of_sold": float(world.c[wj].sum()),
    }
    # 資産の四分位（q1 が最も少ない）
    q = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    for b in range(4):
        in_q = q == b
        out[f"trade_rate_q{b + 1}"] = float(win[in_q].mean()) if in_q.any() else float("nan")
        r = ratio[in_q & win]
        out[f"price_cost_q{b + 1}"] = float(r.mean()) if len(r) else float("nan")
    out["price_cost_mean"] = float(ratio[wi].mean()) if len(wi) else float("nan")
    out["prog_corr_asset"] = _rank_corr(ratio[wi], world.A[wi])
    out["prog_corr_need"] = _rank_corr(ratio[wi], world.d[wi])

    # 貧富の差（§3.3）：品も豊かさに数える（品は費用で数える）。お金だけの値は参考
    fcfs = market_fcfs(world, sc, seed)
    g_fcfs = gini(wealth_after(world, fcfs))
    out["gini_before"] = gini(wealth_before(world))
    out["gini_after"] = gini(wealth_after(world, res))
    out["gini_fcfs"] = g_fcfs
    out["gini_money_after"] = gini(money_after(world, res))
    out["gini_money_fcfs"] = gini(money_after(world, fcfs))

    attain = np.minimum(1.0, res.payout / world.G)
    poor_half = np.argsort(world.B, kind="stable")[: world.n_sellers // 2] if world.n_sellers >= 2 \
        else np.arange(world.n_sellers)
    out["target_attain_mean"] = float(attain.mean())
    out["target_attain_poor_half"] = float(attain[poor_half].mean())

    sold = res.sold
    buyers_ok = bool(np.all(res.price <= world.cap + 1e-12))
    sellers_ok = bool(np.all(res.payout >= sold * world.c - 1e-12))
    gini_ok = out["gini_after"] <= g_fcfs + 1e-12
    out["buyers_ok"] = int(buyers_ok)
    out["sellers_ok"] = int(sellers_ok)
    out["gini_ok"] = int(gini_ok)
    out["agreement"] = int(buyers_ok and sellers_ok and gini_ok)
    return out
