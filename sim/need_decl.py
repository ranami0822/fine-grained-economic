"""段階2 本流：需要度・資産の申告の嘘（宣言の雑音 H-N1、一人の偏差の得 H-N2）。
仮説と判断は research/stage2-liars/plan.md の E（実験前に書いた）、設計は sim-design-need-decl.md。

`sim/need.py`（NeedScenario・NeedWorld・need_solver）は変えない。ここでは、買い手が「申告した世界」
（d̂, Â, cap̂ = κÂ）を作り、その上で仕組みを動かし、結果は**真の世界**で評価する。
雑音ゼロ・真実の申告なら、need_solver と同じ結果になる（tests/test_need_decl.py で固定）。

乱数列（np.random.default_rng([seed, 番号])。need.py は 20〜23 を使用済み）：
- 24：観測（ラベル・行動）。真の d から作る（d は変えない）
- 25：較正用の標本（別の人たち。観測と真の d と資産を持つ）
- 26：申告の雑音の z（σ に比例して使う。σ を変えても z は同じ）
- 27：偏差を測る買い手の抽出

仕組みの形 Form = (需要度の出どころ, 価格の形)：
- 需要度の出どころ need_source：truth（真の値、上限）／declared（本人の申告：真の d に雑音 σ_d、嘘 q）／
  infer_label（ラベルだけから推し量る）／infer_both（ラベル＋行動から推し量る）。
- 価格の形 price_form：asset（資産の申告 Â を使う累進。今の need_solver）／band（資産は区分だけ。
  区分の代表値は較正標本の区分ごとの中央値）／flat（費用一律の価格。配り先は需要度の指標に比例した
  偽の通貨の予算での入札。入札が入る比較の相手であって、目指す形ではない）。
候補 A = (declared, asset)、B = (infer_both, band)、C = (declared, flat)。
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta, norm

from sim.experiment import commit_hash
from sim.need import (NeedResult, NeedScenario, NeedWorld, make_need_world, market_asset_order, market_fcfs,
                      need_evaluate, need_solver)

OBS_STREAM = 24
CAL_STREAM = 25
NOISE_STREAM = 26
FOCAL_STREAM = 27
TAU_STREAM = 28   # plan.md G-12 M2：配り先を決める前の雑音（推し量りの源のときだけ）

D_MIN = 0.01  # 申告・推し量りの需要度の下限（d ∈ (0, 1]）
LABEL_CUTS = tuple(float(x) for x in beta.ppf([1 / 3, 2 / 3], 2.0, 2.0))  # ラベル（三分位）の境目


@dataclass(frozen=True)
class DeclScenario:
    sigma_d: float = 0.0      # 需要度の申告の雑音 d̂ = clip(d + σ_d z, D_MIN, 1)
    sigma_A: float = 0.0      # 資産の申告の雑音 Â = A exp(σ_A z)
    sigma_label: float = 0.3  # ラベル ℓ = 三分位(d + σ_ℓ z)
    sigma_behav: float = 0.3  # 行動の指標 b = d + σ_b z
    n_cal: int = 200          # 較正用の標本の人数
    n_bands: int = 4          # 資産の区分の数（候補 B）
    tau: float = 0.0          # 配り先を決める前に、推し量った需要度へ足す雑音の幅（M2。0 なら従来どおり）

    def __post_init__(self):
        bad = []
        if self.sigma_d < 0 or self.sigma_A < 0 or self.sigma_label < 0 or self.sigma_behav < 0:
            bad.append("σ は 0 以上")
        if self.tau < 0:
            bad.append("tau は 0 以上")
        if self.n_cal < 10:
            bad.append("n_cal は 10 以上")
        if self.n_bands < 2:
            bad.append("n_bands は 2 以上")
        if bad:
            raise ValueError("DeclScenario の値が不正：" + "、".join(bad))


@dataclass(frozen=True)
class Form:
    need_source: str = "declared"
    price_form: str = "asset"

    def __post_init__(self):
        if self.need_source not in ("truth", "declared", "infer_label", "infer_both"):
            raise ValueError(f"need_source が不正：{self.need_source}")
        if self.price_form not in ("asset", "band", "band_low", "flat"):
            raise ValueError(f"price_form が不正：{self.price_form}")


FORM_A = Form("declared", "asset")
FORM_B = Form("infer_both", "band")
FORM_C = Form("declared", "flat")
FORM_B_LOW = Form("infer_both", "band_low")  # 事後の追加（plan.md E-5）：B の代表値を区分の下限にした変種
FORM_TRUTH = Form("truth", "asset")


# ---- 観測・較正 ----

def draw_need_asset(rng: np.random.Generator, n: int, rho: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """sim/need.py の make_need_world と同じ正規コピュラ（乱数列だけ違う）。tests で同じ列なら一致を確かめる。"""
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    za = rho * z1 + np.sqrt(1.0 - rho * rho) * z2
    u = np.clip(norm.cdf(z1), 1e-12, 1.0 - 1e-12)
    return beta.ppf(u, 2.0, 2.0), np.exp(sigma * za)


@dataclass(frozen=True, eq=False)
class Observables:
    label: np.ndarray  # (n,) int ∈ {0,1,2}
    behav: np.ndarray  # (n,) 行動の指標（ルーティン）


def observe(d: np.ndarray, dsc: DeclScenario, rng: np.random.Generator) -> Observables:
    zl = rng.standard_normal(len(d))
    zb = rng.standard_normal(len(d))
    return Observables(label=np.searchsorted(LABEL_CUTS, d + dsc.sigma_label * zl).astype(int),
                       behav=d + dsc.sigma_behav * zb)


def _design(label: np.ndarray, behav: np.ndarray | None) -> np.ndarray:
    cols = [np.ones(len(label)), (label == 1).astype(float), (label == 2).astype(float)]
    if behav is not None:
        cols.append(behav)
    return np.column_stack(cols)


@dataclass(frozen=True, eq=False)
class Calibration:
    coef_label: np.ndarray  # d ~ 1 + ℓ のダミー
    coef_both: np.ndarray   # d ~ 1 + ℓ のダミー + b
    edges: np.ndarray       # 資産の区分の境目（較正標本の分位）
    reps: np.ndarray        # 区分ごとの代表値（較正標本の中央値）
    reps_low: np.ndarray    # 区分ごとの下限の代表値（事後の追加 B_low：区分の下の境目。最下位は較正標本の最小値）
    rmse_label: float       # 較正標本での推し量りの誤差（二乗平均の平方根。標本内）
    rmse_both: float


def make_calibration(sc: NeedScenario, dsc: DeclScenario, seed: int) -> Calibration:
    rng = np.random.default_rng([seed, CAL_STREAM])
    d, A = draw_need_asset(rng, dsc.n_cal, sc.need_asset_corr, sc.asset_sigma)
    obs = observe(d, dsc, rng)
    Xl, Xb = _design(obs.label, None), _design(obs.label, obs.behav)
    cl = np.linalg.lstsq(Xl, d, rcond=None)[0]
    cb = np.linalg.lstsq(Xb, d, rcond=None)[0]
    qs = np.quantile(A, np.linspace(0, 1, dsc.n_bands + 1)[1:-1])
    band = np.searchsorted(qs, A, side="right")
    reps = np.array([float(np.median(A[band == b])) if np.any(band == b) else float(np.median(A))
                     for b in range(dsc.n_bands)])
    rl = float(np.sqrt(np.mean((np.clip(Xl @ cl, D_MIN, 1.0) - d) ** 2)))
    rb = float(np.sqrt(np.mean((np.clip(Xb @ cb, D_MIN, 1.0) - d) ** 2)))
    reps_low = np.concatenate([[float(A.min())], qs])
    return Calibration(coef_label=cl, coef_both=cb, edges=qs, reps=reps, reps_low=reps_low, rmse_label=rl, rmse_both=rb)


@dataclass(frozen=True, eq=False)
class Context:
    """一つの世界について、申告を作るのに要るもの（観測・較正・雑音の z）。"""
    obs: Observables
    cal: Calibration
    zd: np.ndarray
    zA: np.ndarray


def make_context(world: NeedWorld, sc: NeedScenario, dsc: DeclScenario, seed: int) -> Context:
    obs = observe(world.d, dsc, np.random.default_rng([seed, OBS_STREAM]))
    rng = np.random.default_rng([seed, NOISE_STREAM])
    return Context(obs=obs, cal=make_calibration(sc, dsc, seed),
                   zd=rng.standard_normal(world.n_buyers), zA=rng.standard_normal(world.n_buyers))


def infer_need(ctx: Context, use_behav: bool, shift: np.ndarray | None = None) -> np.ndarray:
    """ラベル（と行動）から d̂ を推し量る。shift は行動の指標のずらし（本人が行動を変える）。"""
    if use_behav:
        b = ctx.obs.behav + (0.0 if shift is None else shift)
        return np.clip(_design(ctx.obs.label, b) @ ctx.cal.coef_both, D_MIN, 1.0)
    return np.clip(_design(ctx.obs.label, None) @ ctx.cal.coef_label, D_MIN, 1.0)


# ---- 申告 ----

def declared_world(world: NeedWorld, sc: NeedScenario, dsc: DeclScenario, form: Form, ctx: Context,
                   a: np.ndarray | None = None, q: np.ndarray | None = None,
                   shift: np.ndarray | None = None, eps: np.ndarray | None = None) -> NeedWorld:
    """買い手が申告した世界。eps は雑音の引き（標準正規、買い手ごと）。dsc.tau>0 かつ推し量りの源（infer_*）のときだけ
    d̂ ← clip(d̂ + τ·eps, D_MIN, 1)。申告の源（declared・truth）には足さない。a：資産を a 倍に縮めて申告、q：需要度を d̂ + q(1 − d̂) に上げて申告。
    q は need_source が declared のときだけ、shift は infer_both のときだけ効く（その出どころを本人が動かせるのは
    それだけ）。flat の価格では資産は使わない（Â = A のまま）。"""
    n = world.n_buyers
    a = np.ones(n) if a is None else np.asarray(a, dtype=float)
    q = np.zeros(n) if q is None else np.asarray(q, dtype=float)
    src = form.need_source
    if src == "truth":
        dh = world.d.copy()
    elif src == "declared":
        d1 = np.clip(world.d + dsc.sigma_d * ctx.zd, D_MIN, 1.0)
        dh = d1 + q * (1.0 - d1)
    elif src == "infer_label":
        dh = infer_need(ctx, False)
    else:
        dh = infer_need(ctx, True, shift)
    if src in ("infer_label", "infer_both") and eps is not None and dsc.tau > 0:
        dh = np.clip(dh + dsc.tau * np.asarray(eps, dtype=float), D_MIN, 1.0)
    if form.price_form == "asset":
        Ah = world.A * a * np.exp(dsc.sigma_A * ctx.zA) if src != "truth" else world.A * a
    elif form.price_form in ("band", "band_low"):
        band = np.searchsorted(ctx.cal.edges, world.A * a, side="right")
        Ah = (ctx.cal.reps if form.price_form == "band" else ctx.cal.reps_low)[band]
    else:
        Ah = world.A
    return replace(world, d=dh, A=Ah, cap=sc.cap_frac * Ah)


def flat_solver(world: NeedWorld, dhat: np.ndarray) -> NeedResult:
    """候補 C：偽の通貨の予算 b_i = n·d̂_i / Σd̂ の中で、合い具合に応じて入札（b_i·f_ij）。
    本物のお金の価格は費用一律（p = c_j）。払えない品（真の cap_i < c_j）には入札できない（本人の制約。申告ではない）。
    入札の最大化は、資産を使わない需要度×合い具合の最大化と同じ並びになる（予算が d̂ に比例するため）。
    最適割当は linear_sum_assignment（品の残り数だけ列を増やす）。"""
    n, m = world.n_buyers, world.n_sellers
    f = world.fit_matrix()
    budget = n * dhat / dhat.sum()
    elig = world.cap[:, None] >= world.c[None, :] - 1e-12
    W = budget[:, None] * f * elig
    cols = np.repeat(np.arange(m), world.k)
    r, ci = linear_sum_assignment(-W[:, cols])
    keep = W[r, cols[ci]] > 0
    assign = np.full(n, -1, dtype=int)
    assign[r[keep]] = cols[ci[keep]]
    win = assign >= 0
    price = np.zeros(n)
    price[win] = world.c[assign[win]]
    payout = np.bincount(assign[win], minlength=m) * world.c
    return NeedResult(assign=assign, price=price, payout=payout, collected=float(price.sum()),
                      info={"R_cost": float(price.sum()), "milp_status": "ok", "milp_gap": 0.0, "repaired": 0})


def solve_form(world: NeedWorld, sc: NeedScenario, dsc: DeclScenario, seed: int, form: Form, ctx: Context,
               a=None, q=None, shift=None, eps=None) -> NeedResult:
    """申告した世界の上で仕組みを動かす。結果（誰が・いくら）は真の世界で評価する。collect は "cost" だけ。"""
    if sc.collect != "cost":
        raise ValueError('need_decl は collect="cost" だけ扱う')
    dw = declared_world(world, sc, dsc, form, ctx, a, q, shift, eps)
    if form.price_form == "flat":
        return flat_solver(world, dw.d)
    return need_solver(dw, sc, seed)


# ---- 評価（真の世界で） ----

def evaluate(world: NeedWorld, sc: NeedScenario, res: NeedResult, seed: int) -> dict:
    out = need_evaluate(world, sc, res, seed)
    win = res.assign >= 0
    over = res.price[win] > world.cap[win] + 1e-12
    out["cap_exceed_share"] = float(over.mean()) if win.any() else 0.0
    out["cap_exceed_n"] = int(over.sum())
    return out


def buyer_outcomes(world: NeedWorld, res: NeedResult, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """買い手ごとの結果：豊かさの変化 w = c_j·1[受け取る] − 払った額、真の需要の充足 d_i·f_ij·1[受け取る]。"""
    win = res.assign >= 0
    j = np.where(win, res.assign, 0)
    got_c = np.where(win, world.c[j], 0.0)
    need = np.where(win, world.d * f[np.arange(world.n_buyers), j], 0.0)
    return got_c - res.price, need


# ---- 一人の偏差の得 ----

def pick_focal(world: NeedWorld, seed: int, per_quartile: int = 2) -> np.ndarray:
    """資産（真の A）の四分位ごとに per_quartile 人。乱数列 27。"""
    rng = np.random.default_rng([seed, FOCAL_STREAM])
    q = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    out = []
    for b in range(4):
        ids = np.flatnonzero(q == b)
        out.extend(rng.choice(ids, size=min(per_quartile, len(ids)), replace=False).tolist())
    return np.array(out, dtype=int)


def deviation_rows(world: NeedWorld, sc: NeedScenario, dsc: DeclScenario, seed: int, form: Form, ctx: Context,
                   focal: np.ndarray, lies: list[tuple[float, float, float]], ref: tuple[float, float] = (1.0, 0.0)
                   ) -> list[dict]:
    """基準の申告（全員が ref = (a, q)。ref=(1,0) は全員が真実）から、focal の一人だけが
    (a, q, δ) に切り替えたときの得。他の人・世界・乱数は同じ。
    G_w：豊かさの変化の差（主）、G_need：真の需要の充足の差（副）、
    harm_others：他の買い手の豊かさの変化の合計の差。"""
    n = world.n_buyers
    f = world.fit_matrix()
    a0 = np.full(n, ref[0])
    q0 = np.full(n, ref[1])
    res0 = solve_form(world, sc, dsc, seed, form, ctx, a0, q0, None)
    w0, nd0 = buyer_outcomes(world, res0, f)
    qa = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    rows = []
    for i in focal:
        for (a, qq, dl) in lies:
            a1, q1 = a0.copy(), q0.copy()
            a1[i], q1[i] = a, qq
            sh = None
            if dl != 0.0:
                sh = np.zeros(n)
                sh[i] = dl
            res1 = solve_form(world, sc, dsc, seed, form, ctx, a1, q1, sh)
            w1, nd1 = buyer_outcomes(world, res1, f)
            others = np.arange(n) != i
            rows.append({
                "seed": seed, "need_source": form.need_source, "price_form": form.price_form,
                "ref_a": ref[0], "ref_q": ref[1], "focal": int(i), "asset_quartile": int(qa[i]) + 1,
                "A": float(world.A[i]), "d": float(world.d[i]), "cap": float(world.cap[i]),
                "a": a, "q": qq, "delta": dl,
                "won_ref": int(res0.assign[i] >= 0), "won_dev": int(res1.assign[i] >= 0),
                "price_ref": float(res0.price[i]), "price_dev": float(res1.price[i]),
                "w_ref": float(w0[i]), "w_dev": float(w1[i]),
                "need_ref": float(nd0[i]), "need_dev": float(nd1[i]),
                "G_w": float(w1[i] - w0[i]), "G_need": float(nd1[i] - nd0[i]),
                "harm_others": float((w1[others] - w0[others]).sum()),
                # plan.md G-7：他の買い手の需要の充足の変化（真の d·f。豊かさでは見えない被害）
                "other_need_loss": float(np.maximum(0.0, nd0[others] - nd1[others]).sum()),
                "other_need_net": float((nd1[others] - nd0[others]).sum()),
                "n_changed": int((res1.assign != res0.assign).sum()),
                "status_ref": str(res0.info.get("milp_status", "")), "status_dev": str(res1.info.get("milp_status", "")),
            })
    return rows


# ---- 実験 ----

def _conds(base: dict, axes: dict) -> list[dict]:
    import itertools
    names = list(axes)
    return [{**base, **dict(zip(names, vals))} for vals in itertools.product(*(axes[n] for n in names))]


def _worldfields(p: dict) -> tuple[NeedScenario, DeclScenario]:
    sc = NeedScenario(n_buyers=p.get("n_buyers", 60), n_sellers=p.get("n_sellers", 60),
                      need_asset_corr=p.get("rho", 0.0), price_eta=p.get("price_eta", 1.0),
                      cap_frac=p.get("cap_frac", 0.3), price_need=bool(p.get("price_need", True)))
    dsc = DeclScenario(sigma_d=p.get("sigma_d", 0.0), sigma_A=p.get("sigma_A", 0.0),
                       sigma_label=p.get("sigma_label", 0.3), sigma_behav=p.get("sigma_behav", 0.3),
                       tau=p.get("tau", 0.0))
    return sc, dsc


def _x1_task(args) -> list[dict]:
    """X1：宣言の雑音（片方ずつ）。仕組み：decl_A（候補 A）・truth（上限）・market_fcfs・market_asset_order。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    rows = []
    mechs = {
        "decl_A": lambda: solve_form(world, sc, dsc, seed, FORM_A, ctx),
        "truth": lambda: solve_form(world, sc, dsc, seed, FORM_TRUTH, ctx),
        "market_fcfs": lambda: market_fcfs(world, sc, seed),
        "market_asset_order": lambda: market_asset_order(world, sc, seed),
    }
    for name, fn in mechs.items():
        rows.append({**p, "seed": seed, "mechanism": name, **evaluate(world, sc, fn(), seed)})
    return rows


def _x2_task(args) -> list[dict]:
    """X2：需要度の出どころの比較（資産は真実）。declared は σ_d = p["sigma_d"] の雑音つき。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    rows = []
    for name, form in [("declared", Form("declared", "asset")), ("infer_label", Form("infer_label", "asset")),
                       ("infer_both", Form("infer_both", "asset")), ("truth", FORM_TRUTH)]:
        dw = declared_world(world, sc, dsc, form, ctx)
        res = need_solver(dw, sc, seed)
        err = dw.d - world.d
        rows.append({**p, "seed": seed, "mechanism": name, **evaluate(world, sc, res, seed),
                     "d_rmse": float(np.sqrt(np.mean(err ** 2))),
                     "d_rank_corr": float(np.corrcoef(np.argsort(np.argsort(dw.d)), np.argsort(np.argsort(world.d)))[0, 1])
                     if np.ptp(dw.d) > 0 else 0.0,
                     "cal_rmse_label": ctx.cal.rmse_label, "cal_rmse_both": ctx.cal.rmse_both})
    rows.append({**p, "seed": seed, "mechanism": "market_fcfs", **evaluate(world, sc, market_fcfs(world, sc, seed), seed)})
    return rows


A_LIES = [(a, qq, 0.0) for a in (1.0, 0.5, 0.25, 0.1) for qq in (0.0, 1.0)]
B_LIES = [(a, 0.0, 0.0) for a in (1.0, 0.5, 0.25, 0.1)]
C_LIES = [(1.0, qq, 0.0) for qq in (0.0, 0.5, 1.0)]
SHIFT_LIES = [(1.0, 0.0, dl) for dl in (0.0, 0.1, 0.3, 0.5)]


def _x3_task(args) -> list[dict]:
    """X3：一人の偏差の得（候補 A）。他の人：全員が真実、または全員が同じ嘘（a=0.5, q=0.5）。
    嘘の格子に、基準に戻る（切り替えなし）(a, q) = ref を必ず含める（対照。得は 0）。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    focal = pick_focal(world, seed)
    rows = []
    # n=180 では「全員が同じ嘘」の基準を外す（MILP が 60 秒の上限に当たる seed があり、72 回の嘘ごとに起きて終わらない。
    # 最初の実行はこれで 2.5 時間で中止した。sim-design-need-decl.md §3 の 5）
    refs = ((1.0, 0.0), (0.5, 0.5)) if sc.n_buyers <= 60 else ((1.0, 0.0),)
    for ref in refs:
        lies = list(A_LIES) + [(ref[0], ref[1], 0.0)]
        for r in deviation_rows(world, sc, dsc, seed, FORM_A, ctx, focal, lies, ref):
            rows.append({**p, **r})
    return rows


def _x4_task(args) -> list[dict]:
    """X4：3つの候補の偏差の得（全員が真実から）。A：資産×需要度、B：資産の区分、C：需要度の指標。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    focal = pick_focal(world, seed)
    rows = []
    for name, form, lies in (("A", FORM_A, A_LIES), ("B", FORM_B, B_LIES), ("C", FORM_C, C_LIES)):
        for r in deviation_rows(world, sc, dsc, seed, form, ctx, focal, lies):
            rows.append({**p, "candidate": name, **r})
    return rows


def _x4_levels_task(args) -> list[dict]:
    """X4 の水準（偏差なし）：3つの候補と市場の、全員が真実のときの指標。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    rows = []
    for name, form in (("A", FORM_A), ("B", FORM_B), ("C", FORM_C), ("truth", FORM_TRUTH)):
        rows.append({**p, "mechanism": name, "seed": seed, **evaluate(world, sc, solve_form(world, sc, dsc, seed, form, ctx), seed)})
    rows.append({**p, "mechanism": "market_fcfs", "seed": seed, **evaluate(world, sc, market_fcfs(world, sc, seed), seed)})
    return rows


def _x5_task(args) -> list[dict]:
    """X5：行動のずらし（推し量りの需要度を本人が動かす）。資産は真実で申告する形（infer_both, asset）と、B。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    focal = pick_focal(world, seed)
    rows = []
    for name, form in (("I", Form("infer_both", "asset")), ("B", FORM_B)):
        for r in deviation_rows(world, sc, dsc, seed, form, ctx, focal, SHIFT_LIES):
            rows.append({**p, "candidate": name, **r})
    return rows


X10_LIES_A = [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)]   # 先頭は対照（嘘なし）
X10_LIES_I = [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5)]


def _x10_task(args) -> list[dict]:
    """X10（plan.md G-7）：嘘で配り先が変わったときの、他の買い手の需要の損失。
    候補 A の需要度の嘘（q）と、候補 I の行動のずらし（δ=0.5）。基準は全員が真実。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    focal = pick_focal(world, seed)
    rows = []
    for name, form, lies in (("A", FORM_A, X10_LIES_A), ("I", Form("infer_both", "asset"), X10_LIES_I)):
        for r in deviation_rows(world, sc, dsc, seed, form, ctx, focal, lies):
            rows.append({**p, "candidate": name, **r})
    return rows


FORM_I = Form("infer_both", "asset")


def _y1b_task(args) -> list[dict]:
    """Y1b（plan.md H-14）：価格の重みから需要度を外したとき（price_need=False）の、需要度の嘘の得。
    x10 の候補 A の申告 q と、x5 の候補 I の行動のずらし δ。基準は全員が真実。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    focal = pick_focal(world, seed)
    rows = []
    for name, form, lies in (("A", FORM_A, X10_LIES_A), ("I", FORM_I, SHIFT_LIES)):
        for r in deviation_rows(world, sc, dsc, seed, form, ctx, focal, lies):
            rows.append({**p, "candidate": name, **r})
    return rows


def min_shift_to_win(world: NeedWorld, sc: NeedScenario, dsc: DeclScenario, seed: int, ctx: Context, i: int,
                     tol: float = 0.01, hi: float = 1.0) -> dict:
    """plan.md G-12 M1：基準で受け取れない買い手 i が、行動を δ だけずらして受け取れる最小の δ（二分法。δ について
    受け取りは単調と仮定。その検査として δ=0.5 を直接解いて照らす）。δ=hi でも受け取れなければ reachable=0。"""
    n = world.n_buyers
    f = world.fit_matrix()

    def solve(dl: float) -> NeedResult:
        sh = np.zeros(n)
        sh[i] = dl
        return solve_form(world, sc, dsc, seed, FORM_I, ctx, shift=sh)

    res_hi = solve(hi)
    n_solves = 1
    win05 = int(solve(0.5).assign[i] >= 0)
    n_solves += 1
    if res_hi.assign[i] < 0:
        return {"reachable": 0, "delta_flip": float("nan"), "G_need_flip": float("nan"), "win_at_0.5": win05,
                "consistent": int(win05 == 0), "n_solves": n_solves}
    lo, up, res_up = 0.0, hi, res_hi
    while up - lo > tol:
        mid = 0.5 * (lo + up)
        r = solve(mid)
        n_solves += 1
        if r.assign[i] >= 0:
            up, res_up = mid, r
        else:
            lo = mid
    _, nd = buyer_outcomes(world, res_up, f)
    return {"reachable": 1, "delta_flip": float(up), "G_need_flip": float(nd[i]), "win_at_0.5": win05,
            "consistent": int(win05 == int(up <= 0.5 + tol)), "n_solves": n_solves}


def _m1_task(args) -> list[dict]:
    """M1：基準で受け取れない買い手（候補 I）が受け取れるようになる最小の δ。偏差者は受け取れない人から 8 人。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    res0 = solve_form(world, sc, dsc, seed, FORM_I, ctx)
    lose = np.flatnonzero(res0.assign < 0)
    rng = np.random.default_rng([seed, FOCAL_STREAM, 1])
    pick = rng.choice(lose, size=min(8, len(lose)), replace=False) if len(lose) else np.array([], dtype=int)
    qa = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    rows = []
    for i in pick:
        rows.append({**p, "seed": seed, "focal": int(i), "asset_quartile": int(qa[i]) + 1, "A": float(world.A[i]),
                     "d": float(world.d[i]), "n_losers": int(len(lose)),
                     **min_shift_to_win(world, sc, dsc, seed, ctx, int(i))})
    return rows


M2_DELTAS = (0.1, 0.3, 0.5)


def _m2_task(args) -> list[dict]:
    """M2：推し量った需要度に幅 τ の雑音を足す配り方（候補 I）。同じ雑音の引き k の下で、基準と偏差を対にして比べる。
    水準の行は、嘘が無いときの need_met（正直な買い手の損）。偏差者は資産四分位ごとに 1 人（pick_focal(per_quartile=1)）。
    τ=0 は決定的なので K=1。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    f = world.fit_matrix()
    n = world.n_buyers
    K = 1 if dsc.tau == 0 else int(p.get("K", 10))
    focal = pick_focal(world, seed, per_quartile=1)
    qa = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    rows = []
    for k in range(K):
        eps = np.random.default_rng([seed, TAU_STREAM, k]).standard_normal(n)
        res0 = solve_form(world, sc, dsc, seed, FORM_I, ctx, eps=eps)
        _, nd0 = buyer_outcomes(world, res0, f)
        rows.append({**p, "kind": "level", "seed": seed, "k": k, **evaluate(world, sc, res0, seed)})
        for i in focal:
            for dl in M2_DELTAS:
                sh = np.zeros(n)
                sh[i] = dl
                res1 = solve_form(world, sc, dsc, seed, FORM_I, ctx, shift=sh, eps=eps)
                _, nd1 = buyer_outcomes(world, res1, f)
                rows.append({**p, "kind": "dev", "seed": seed, "k": k, "focal": int(i), "asset_quartile": int(qa[i]) + 1,
                             "delta": dl, "won_ref": int(res0.assign[i] >= 0), "won_dev": int(res1.assign[i] >= 0),
                             "G_need": float(nd1[i] - nd0[i]),
                             "other_need_loss": float(np.maximum(0.0, np.delete(nd0 - nd1, i)).sum())})
    return rows


def predicted_asset_lie_price(dw_ref: NeedWorld, sc: NeedScenario, res_ref: NeedResult, i: int, a: float) -> float:
    """plan.md F-3 の P1：配り先が変わらず、価格が払える上限に頭打ちにならないときの、買い手 i が資産を a 倍に
    申告したときの価格。p_i(a) = R·ω_i(a) / (ω_i(a) + Σ_{k≠i} ω_k)、ω_k = Â_k^η (1 − d̂_k + ε)（受け取る人 k）。
    dw_ref は基準の申告の世界。中央値は ω に共通の因子で、比に入ると消える（導出）。"""
    win = res_ref.assign >= 0
    om = dw_ref.A ** sc.price_eta
    if sc.price_need:
        om = om * (1.0 - dw_ref.d + sc.price_eps)
    om_i = (a ** sc.price_eta) * om[i]
    rest = float(om[win].sum() - om[i])
    return float(res_ref.price[win].sum() * om_i / (om_i + rest))


X6_LIES = (1.0, 0.9, 0.5, 0.25, 0.1)


def _x6_task(args) -> list[dict]:
    """X6（plan.md F-5）：価格の累進の強さ η を振る。資産の嘘（q=0）の偏差の得と、P1 の予測価格。
    levels_only の条件は水準（累進の度合い・貧富の差）だけ。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    res0 = solve_form(world, sc, dsc, seed, FORM_A, ctx)
    rows = [{**p, "kind": "level", "seed": seed, **evaluate(world, sc, res0, seed)}]
    if p.get("levels_only"):
        return rows
    n = world.n_buyers
    f = world.fit_matrix()
    dw0 = declared_world(world, sc, dsc, FORM_A, ctx)
    w0, nd0 = buyer_outcomes(world, res0, f)
    cap_ref = bool(np.any(res0.price[res0.assign >= 0] >= dw0.cap[res0.assign >= 0] - 1e-9))
    qa = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")
    for i in pick_focal(world, seed):
        for a in X6_LIES:
            av = np.ones(n)
            av[i] = a
            res1 = solve_form(world, sc, dsc, seed, FORM_A, ctx, a=av)
            dw1 = declared_world(world, sc, dsc, FORM_A, ctx, a=av)
            w1, nd1 = buyer_outcomes(world, res1, f)
            win1 = res1.assign >= 0
            same = bool(np.array_equal(res0.assign, res1.assign))
            ppred = predicted_asset_lie_price(dw0, sc, res0, int(i), a) if res0.assign[i] >= 0 else float("nan")
            rows.append({**p, "kind": "dev", "seed": seed, "focal": int(i), "asset_quartile": int(qa[i]) + 1,
                         "A": float(world.A[i]), "d": float(world.d[i]), "cap": float(world.cap[i]), "a": a,
                         "won_ref": int(res0.assign[i] >= 0), "won_dev": int(res1.assign[i] >= 0),
                         "price_ref": float(res0.price[i]), "price_dev": float(res1.price[i]), "p_pred": ppred,
                         "R": float(res0.price.sum()),
                         "G_w": float(w1[i] - w0[i]), "G_need": float(nd1[i] - nd0[i]),
                         "same_alloc": int(same), "capped_ref": int(cap_ref),
                         "capped_dev": int(np.any(res1.price[win1] >= dw1.cap[win1] - 1e-9)),
                         "status_ref": str(res0.info.get("milp_status", "")), "status_dev": str(res1.info.get("milp_status", ""))})
    return rows


def _x4post_task(args) -> list[dict]:
    """事後の追加（結果を見た後）：B の代表値を区分の下限にした B_low の水準と偏差。B（中央値）の
    受け取った人の約 2 割で価格が真の払える上限を超えたため。ρ=0 かつ n=60 のときだけ偏差も測る。"""
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    rows = [{**p, "kind": "level", "mechanism": "B_low", "seed": seed,
             **evaluate(world, sc, solve_form(world, sc, dsc, seed, FORM_B_LOW, ctx), seed)}]
    if p.get("rho", 0.0) == 0.0 and sc.n_buyers <= 60:  # n=180 は MILP が重く、最初の実行（30 分）で終わらなかった
        for r in deviation_rows(world, sc, dsc, seed, FORM_B_LOW, ctx, pick_focal(world, seed), B_LIES):
            rows.append({**p, "kind": "dev", "candidate": "B_low", **r})
    return rows


EXPERIMENTS = {
    "x1": (_x1_task, lambda: (
        _conds({"n_buyers": 60}, {"n_buyers": [60, 180], "rho": [0.0, -0.5], "sigma_d": [0.0, 0.1, 0.2, 0.4]}) +
        _conds({"sigma_d": 0.0}, {"n_buyers": [60, 180], "rho": [0.0, -0.5], "sigma_A": [0.25, 0.5, 1.0]}))),
    "x2": (_x2_task, lambda: _conds({}, {"n_buyers": [60, 180], "rho": [0.0, -0.5], "sigma_label": [0.1, 0.3],
                                         "sigma_behav": [0.1, 0.3], "sigma_d": [0.1, 0.2, 0.4]})),
    "x3": (_x3_task, lambda: _conds({"rho": 0.0}, {"n_buyers": [60, 180]})),
    "x4": (_x4_task, lambda: _conds({"rho": 0.0}, {"n_buyers": [60, 180]})),
    "x4levels": (_x4_levels_task, lambda: _conds({}, {"n_buyers": [60, 180], "rho": [0.0, -0.5]})),
    "x6": (_x6_task, lambda: (
        _conds({"n_buyers": 60, "rho": 0.0}, {"price_eta": [0.0, 0.5, 1.0, 2.0]}) +
        _conds({"n_buyers": 180, "rho": 0.0, "levels_only": 1}, {"price_eta": [0.0, 0.5, 1.0, 2.0]}))),
    # post hoc（x6 の結果を見たあとに追加）：κ=0.3 では η≠1 で頭打ち無しの行が 0 だったため、上限を緩めて閉形式を確かめる
    "x6k": (_x6_task, lambda: _conds({"n_buyers": 60, "rho": 0.0, "cap_frac": 1.0}, {"price_eta": [0.0, 0.5, 1.0, 2.0]})),
    "x10": (_x10_task, lambda: _conds({"rho": 0.0}, {"n_buyers": [60, 180]})),
    "m1": (_m1_task, lambda: _conds({"rho": 0.0}, {"n_buyers": [180]})),
    "m2": (_m2_task, lambda: _conds({"rho": 0.0, "n_buyers": 180, "K": 6}, {"tau": [0.0, 0.05, 0.1, 0.2]})),
    "x4post": (_x4post_task, lambda: _conds({}, {"n_buyers": [60, 180], "rho": [0.0, -0.5]})),
    "x5": (_x5_task, lambda: _conds({"rho": 0.0}, {"n_buyers": [60, 180]})),
    "y1b": (_y1b_task, lambda: _conds({"rho": 0.0, "price_need": 0}, {"n_buyers": [60, 180]})),
}


def run_experiment(exp: str, seeds: list[int], procs: int = 1) -> list[dict]:
    task, conds = EXPERIMENTS[exp]
    jobs = [(p, s) for p in conds() for s in seeds]
    if procs > 1:
        with ProcessPoolExecutor(max_workers=procs) as ex:
            chunks = list(ex.map(task, jobs, chunksize=1))
    else:
        chunks = [task(j) for j in jobs]
    commit = commit_hash()
    return [{**r, "commit": commit} for ch in chunks for r in ch]


def write_csv(rows: list[dict], out: Path) -> None:
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols and k != "commit":
                cols.append(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["commit"], restval="")
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=20, help="seed 0..N-1")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    write_csv(run_experiment(args.exp, list(range(args.seeds)), args.procs), args.out)


if __name__ == "__main__":
    main()
