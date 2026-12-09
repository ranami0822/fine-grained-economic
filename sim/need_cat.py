"""仕組み v1 の比べ（plan.md I、設計 research/stage2-liars/mechanism-v1.md）。
カテゴリごとの需要度の模型で、「推し量りだけ」「トークンを正直に使う」「トークンを一点に集中」を need_met_share で比べる。

実行：`python -m sim.need_cat --seeds 20 --out research/stage2-liars/results/I-v1/v1.csv`
集計：`python -m sim.need_cat --summarize research/stage2-liars/results/I-v1/v1.csv --md research/stage2-liars/results/I-v1/summary-v1.md`

価格は入れない（資産だけの累進で配り先に効かない。mechanism-v1 D-v1-4）。一人は一つのカテゴリで高々一つ受け取るので、
配り先はカテゴリごとの独立な割当に分かれ、linear_sum_assignment で厳密に解ける。
"""
from __future__ import annotations
import argparse
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

WORLD_STREAM, OBS_STREAM, CAL_STREAM, FCFS_STREAM = 40, 41, 42, 43
D_MIN = 0.05
N_CAL = 2000


@dataclass(frozen=True)
class CatScenario:
    n_buyers: int = 120
    n_cat: int = 4
    sellers_per_cat: int = 6
    scarcity: float = 0.3          # カテゴリごとの品の総数 = ceil(scarcity · n)
    sigma: float = 0.3             # ラベル・行動の雑音（同じ σ）
    p_spike: float = 0.2           # 急な上乗せ（本人だけが知る）の確率
    spike_low: float = 0.2
    spike_high: float = 0.5
    fit_low: float = 0.2


@dataclass
class CatWorld:
    d: np.ndarray        # (n, K) 真の需要
    label: np.ndarray    # (n, K)
    behav: np.ndarray    # (n, K)
    f: np.ndarray        # (n, K·S) 合い具合
    seller_cat: np.ndarray  # (K·S,) 売り手のカテゴリ
    units: np.ndarray    # (K·S,) 売り手の品の数


def _true_need(rng: np.random.Generator, n: int, K: int, sc: CatScenario):
    b = rng.beta(2.0, 2.0, size=(n, K))
    spike = rng.uniform(size=(n, K)) < sc.p_spike
    u = rng.uniform(sc.spike_low, sc.spike_high, size=(n, K))
    return b, np.clip(b + spike * u, D_MIN, 1.0)


def split_units(total: int, s: int) -> np.ndarray:
    base = np.full(s, total // s)
    base[: total % s] += 1
    return base


def make_world(sc: CatScenario, seed: int) -> CatWorld:
    rng = np.random.default_rng([seed, WORLD_STREAM])
    n, K, S = sc.n_buyers, sc.n_cat, sc.sellers_per_cat
    b, d = _true_need(rng, n, K, sc)
    f = rng.uniform(sc.fit_low, 1.0, size=(n, K * S))
    z = np.random.default_rng([seed, OBS_STREAM]).standard_normal(size=(2, n, K))
    units = np.tile(split_units(math.ceil(sc.scarcity * n), S), K)
    return CatWorld(d=d, label=b + sc.sigma * z[0], behav=b + sc.sigma * z[1], f=f,
                    seller_cat=np.repeat(np.arange(K), S), units=units)


def calibrate(sc: CatScenario, seed: int) -> np.ndarray:
    """較正標本（乱数列 42）で d を (1, ラベル, 行動) に最小二乗で当てはめた係数。"""
    rng = np.random.default_rng([seed, CAL_STREAM])
    b, d = _true_need(rng, N_CAL, 1, sc)
    z = rng.standard_normal(size=(2, N_CAL, 1))
    X = np.column_stack([np.ones(N_CAL), (b + sc.sigma * z[0]).ravel(), (b + sc.sigma * z[1]).ravel()])
    coef, *_ = np.linalg.lstsq(X, d.ravel(), rcond=None)
    return coef


def calibrate_with_resid(sc: CatScenario, seed: int) -> tuple[np.ndarray, float]:
    """calibrate と同じ較正標本で、係数と残差の標準偏差 s_res（推し量りの誤差の大きさ。plan.md J-2）。"""
    rng = np.random.default_rng([seed, CAL_STREAM])
    b, d = _true_need(rng, N_CAL, 1, sc)
    z = rng.standard_normal(size=(2, N_CAL, 1))
    X = np.column_stack([np.ones(N_CAL), (b + sc.sigma * z[0]).ravel(), (b + sc.sigma * z[1]).ravel()])
    coef, *_ = np.linalg.lstsq(X, d.ravel(), rcond=None)
    return coef, float(np.std(d.ravel() - X @ coef))


def infer(world: CatWorld, coef: np.ndarray) -> np.ndarray:
    return np.clip(coef[0] + coef[1] * world.label + coef[2] * world.behav, D_MIN, 1.0)


def tokens(world: CatWorld, how: str) -> np.ndarray:
    """none：0／honest：真の需要に比例（和 1）／concentrate：真の需要が最大のカテゴリに 1。"""
    n, K = world.d.shape
    if how == "none":
        return np.zeros((n, K))
    if how == "honest":
        return world.d / world.d.sum(axis=1, keepdims=True)
    if how == "concentrate":
        t = np.zeros((n, K))
        t[np.arange(n), world.d.argmax(axis=1)] = 1.0
        return t
    raise ValueError(how)


def boosted(dhat: np.ndarray, t: np.ndarray, beta: float) -> np.ndarray:
    return np.minimum(1.0, dhat + beta * t)


def allocate(world: CatWorld, need: np.ndarray, use_fit: bool = True) -> np.ndarray:
    """カテゴリごとに Σ need_ik·f_ij を最大にする割当（use_fit=False なら Σ need_ik）。
    返り値 (n, K)：受け取る売り手の番号（無ければ −1）。"""
    n, K = need.shape
    out = np.full((n, K), -1, dtype=int)
    for k in range(K):
        sel = np.flatnonzero(world.seller_cat == k)
        cols = np.repeat(sel, world.units[sel])
        W = need[:, [k]] * (world.f[:, cols] if use_fit else np.ones((n, len(cols))))
        r, c = linear_sum_assignment(-W)
        out[r, k] = cols[c]
    return out


def need_met(world: CatWorld, assign: np.ndarray) -> float:
    i, k = np.nonzero(assign >= 0)
    return float((world.d[i, k] * world.f[i, assign[i, k]]).sum())


def fcfs(world: CatWorld, seed: int) -> np.ndarray:
    """先着順：無作為の順（乱数列 43）に、各カテゴリで合い具合が最も良い残りの品を一つ取る。"""
    n, K = world.d.shape
    order = np.random.default_rng([seed, FCFS_STREAM]).permutation(n)
    left = world.units.copy()
    out = np.full((n, K), -1, dtype=int)
    for i in order:
        for k in range(K):
            sel = np.flatnonzero((world.seller_cat == k) & (left > 0))
            if len(sel):
                j = sel[np.argmax(world.f[i, sel])]
                out[i, k] = j
                left[j] -= 1
    return out


def metrics(world: CatWorld, assign: np.ndarray) -> dict:
    """m1 = Σ d·f、m2 = Σ d（受け取った分。合い具合を数えない）、m3 = Σ √d·f（plan.md J-1）。"""
    i, k = np.nonzero(assign >= 0)
    d, f = world.d[i, k], world.f[i, assign[i, k]]
    return {"m1": float((d * f).sum()), "m2": float(d.sum()), "m3": float((np.sqrt(d) * f).sum())}


def metric_optima(world: CatWorld) -> dict:
    return {"m1": metrics(world, allocate(world, world.d))["m1"],
            "m2": metrics(world, allocate(world, world.d, use_fit=False))["m2"],
            "m3": metrics(world, allocate(world, np.sqrt(world.d)))["m3"]}


MIX_STREAM = 44


def mixed_tokens(world: CatWorld, seed: int, phi: float) -> np.ndarray:
    """集中する人の割合 φ（乱数列 44 の並べ替えの先頭。φ について入れ子）、残りはトークンを使わない。"""
    n = world.d.shape[0]
    t = tokens(world, "concentrate")
    use = np.zeros(n, dtype=bool)
    use[np.random.default_rng([seed, MIX_STREAM]).permutation(n)[: int(round(phi * n))]] = True
    return t * use[:, None]


BETAS = (0.1, 0.3, 0.5)
SIGMAS = (0.1, 0.3)
SPIKES = (0.0, 0.2)


def run_one(sc: CatScenario, seed: int) -> list[dict]:
    w = make_world(sc, seed)
    up = need_met(w, allocate(w, w.d))
    dhat = infer(w, calibrate(sc, seed))
    base = {"sigma": sc.sigma, "p_spike": sc.p_spike, "seed": seed, "upper": up}
    rows = [{**base, "strategy": "fcfs", "beta": 0.0, "share": need_met(w, fcfs(w, seed)) / up},
            {**base, "strategy": "infer_only", "beta": 0.0, "share": need_met(w, allocate(w, dhat)) / up},
            {**base, "strategy": "truth", "beta": 0.0, "share": 1.0}]
    for beta in BETAS:
        for how in ("honest", "concentrate"):
            a = allocate(w, boosted(dhat, tokens(w, how), beta))
            rows.append({**base, "strategy": how, "beta": beta, "share": need_met(w, a) / up})
    return rows


def run(seeds: list[int]) -> list[dict]:
    rows = []
    for sigma, p in itertools.product(SIGMAS, SPIKES):
        sc = CatScenario(sigma=sigma, p_spike=p)
        for s in seeds:
            rows += run_one(sc, s)
    return rows


J1_K, J1_S, J1_N = (2, 4, 8), (0.1, 0.3, 0.6), (60, 240)
J1_PHI = (0.25, 0.5, 0.75)
J1_SIGMA_SWEEP = (0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0)
J2_C = (1.0, 1.5, 2.0)
J_BETA = 0.3


def _rows_for(sc: CatScenario, seed: int, exp: str, strategies: list[tuple[str, float, np.ndarray | None]],
              w: CatWorld, dhat: np.ndarray, opt: dict, extra: dict) -> list[dict]:
    base = {"exp": exp, "n_buyers": sc.n_buyers, "K": sc.n_cat, "s": sc.scarcity, "sigma": sc.sigma,
            "p_spike": sc.p_spike, "seed": seed, **extra}
    out = []
    for name, beta, t in strategies:
        if name == "fcfs":
            a = fcfs(w, seed)
        elif t is None:
            a = allocate(w, dhat)
        else:
            a = allocate(w, boosted(dhat, t, beta))
        m = metrics(w, a)
        out.append({**base, "strategy": name, "beta": beta,
                    **{f"share_{k}": m[k] / opt[k] for k in ("m1", "m2", "m3")}})
    return out


def run_j1_one(sc: CatScenario, seed: int, mix: bool) -> list[dict]:
    w = make_world(sc, seed)
    dhat = infer(w, calibrate(sc, seed))
    opt = metric_optima(w)
    st = [("fcfs", 0.0, None), ("infer_only", 0.0, None),
          ("honest", J_BETA, tokens(w, "honest")), ("concentrate", J_BETA, tokens(w, "concentrate"))]
    if mix:
        st += [(f"mix{phi}", J_BETA, mixed_tokens(w, seed, phi)) for phi in J1_PHI]
    return _rows_for(sc, seed, "j1", st, w, dhat, opt, {})


def run_j1(seeds: list[int]) -> list[dict]:
    rows = []
    for K, s_, sigma, p in itertools.product(J1_K, J1_S, SIGMAS, SPIKES):
        sc = CatScenario(n_cat=K, scarcity=s_, sigma=sigma, p_spike=p)
        mix = K == 4 and s_ == 0.3
        for sd in seeds:
            rows += run_j1_one(sc, sd, mix)
    for n, sigma, p in itertools.product(J1_N, SIGMAS, SPIKES):
        sc = CatScenario(n_buyers=n, sigma=sigma, p_spike=p)
        for sd in seeds:
            rows += run_j1_one(sc, sd, False)
    for sigma in J1_SIGMA_SWEEP:
        sc = CatScenario(sigma=sigma, p_spike=0.2)
        for sd in seeds:
            w = make_world(sc, sd)
            dhat = infer(w, calibrate(sc, sd))
            st = [("fcfs", 0.0, None), ("infer_only", 0.0, None), ("concentrate", J_BETA, tokens(w, "concentrate"))]
            rows += _rows_for(sc, sd, "j1_sigma", st, w, dhat, metric_optima(w), {})
    return rows


def run_j2(seeds: list[int]) -> list[dict]:
    rows = []
    for sigma, p in itertools.product(SIGMAS, SPIKES):
        sc = CatScenario(sigma=sigma, p_spike=p)
        for sd in seeds:
            w = make_world(sc, sd)
            coef, s_res = calibrate_with_resid(sc, sd)
            dhat = infer(w, coef)
            opt = metric_optima(w)
            st = [("infer_only", 0.0, None), ("concentrate", J_BETA, tokens(w, "concentrate")),
                  ("honest", J_BETA, tokens(w, "honest"))]
            for c in J2_C:
                st += [(f"concentrate_c{c}", c * s_res, tokens(w, "concentrate")),
                       (f"honest_c{c}", c * s_res, tokens(w, "honest"))]
            rows += _rows_for(sc, sd, "j2", st, w, dhat, opt, {"s_res": s_res})
    return rows


TOKCAL_STREAM = 45


def calibrate_token_shift(sc: CatScenario, seed: int, coef: np.ndarray) -> tuple[float, float]:
    """plan.md J-2b：較正標本（乱数列 45、N_CAL 人 × K）で、真の需要が最大のカテゴリの d − d̂ の平均 β_top と、
    それ以外のカテゴリの平均 β_non。トークンを「ここがいちばん要る」という信号とみなしたときの条件つき期待値。"""
    rng = np.random.default_rng([seed, TOKCAL_STREAM])
    b, d = _true_need(rng, N_CAL, sc.n_cat, sc)
    z = rng.standard_normal(size=(2, N_CAL, sc.n_cat))
    dh = np.clip(coef[0] + coef[1] * (b + sc.sigma * z[0]) + coef[2] * (b + sc.sigma * z[1]), D_MIN, 1.0)
    top = np.zeros_like(d, dtype=bool)
    top[np.arange(N_CAL), d.argmax(axis=1)] = True
    r = d - dh
    return float(r[top].mean()), float(r[~top].mean())


def boosted_shift(dhat: np.ndarray, t: np.ndarray, b_top: float, b_non: float) -> np.ndarray:
    """トークンを使う人（t の和 > 0）だけ、t のカテゴリに b_top、他のカテゴリに b_non を足す（t は 0/1 の集中）。"""
    users = t.sum(axis=1) > 0
    return np.clip(dhat + t * b_top + (1.0 - t) * users[:, None] * b_non, D_MIN, 1.0)


def declared_raw(world: CatWorld, sc: CatScenario, seed: int) -> np.ndarray:
    """J1b：較正しない申告 clip(d + σ·z, 0.05, 1)。z は観測の乱数列 41 の一つ目（ラベルと同じ z）。"""
    z = np.random.default_rng([seed, OBS_STREAM]).standard_normal(size=(2,) + world.d.shape)
    return np.clip(world.d + sc.sigma * z[0], D_MIN, 1.0)


def run_j2b(seeds: list[int]) -> list[dict]:
    rows = []
    for K, s_, sigma, p in itertools.product(J1_K, J1_S, SIGMAS, SPIKES):
        sc = CatScenario(n_cat=K, scarcity=s_, sigma=sigma, p_spike=p)
        for sd in seeds:
            w = make_world(sc, sd)
            coef, s_res = calibrate_with_resid(sc, sd)
            dhat = infer(w, coef)
            bt, bn = calibrate_token_shift(sc, sd, coef)
            t = tokens(w, "concentrate")
            opt = metric_optima(w)
            base = {"exp": "j2b", "n_buyers": sc.n_buyers, "K": K, "s": s_, "sigma": sigma, "p_spike": p,
                    "seed": sd, "s_res": s_res, "b_top": bt, "b_non": bn}
            for name, need, beta in (("infer_only", dhat, 0.0), ("concentrate", boosted(dhat, t, J_BETA), J_BETA),
                                     ("concentrate_c1.5", boosted(dhat, t, 1.5 * s_res), 1.5 * s_res),
                                     ("concentrate_cal", boosted_shift(dhat, t, bt, bn), bt)):
                m = metrics(w, allocate(w, need))
                rows.append({**base, "strategy": name, "beta": beta,
                             **{f"share_{k}": m[k] / opt[k] for k in ("m1", "m2", "m3")}})
    for sigma in J1_SIGMA_SWEEP:
        sc = CatScenario(sigma=sigma, p_spike=0.2)
        for sd in seeds:
            w = make_world(sc, sd)
            opt = metric_optima(w)
            base = {"exp": "j1b", "n_buyers": sc.n_buyers, "K": 4, "s": 0.3, "sigma": sigma, "p_spike": 0.2, "seed": sd}
            for name, a in (("fcfs", fcfs(w, sd)), ("infer_only", allocate(w, infer(w, calibrate(sc, sd)))),
                            ("declared_raw", allocate(w, declared_raw(w, sc, sd)))):
                m = metrics(w, a)
                rows.append({**base, "strategy": name, "beta": 0.0,
                             **{f"share_{k}": m[k] / opt[k] for k in ("m1", "m2", "m3")}})
    return rows


FITNOISE_STREAM = 46
J1C_SIGMA_F = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)


def noisy_fit_world(world: CatWorld, seed: int, sigma_f: float) -> CatWorld:
    """plan.md J-2c：仕組みが使う合い具合 f̂ = clip(f + σ_f·z, 0, 1)（乱数列 46）。配る計算だけに使い、評価は真の f。"""
    from dataclasses import replace
    z = np.random.default_rng([seed, FITNOISE_STREAM]).standard_normal(size=world.f.shape)
    return replace(world, f=np.clip(world.f + sigma_f * z, 0.0, 1.0))


def run_j1c(seeds: list[int]) -> list[dict]:
    rows = []
    sc = CatScenario(sigma=0.3, p_spike=0.2)
    for sd in seeds:
        w = make_world(sc, sd)
        coef, s_res = calibrate_with_resid(sc, sd)
        dhat = infer(w, coef)
        need_v1 = boosted(dhat, tokens(w, "concentrate"), 1.5 * s_res)
        opt = metric_optima(w)
        mf = metrics(w, fcfs(w, sd))
        for sf in J1C_SIGMA_F:
            wn = noisy_fit_world(w, sd, sf)
            base = {"exp": "j1c", "n_buyers": sc.n_buyers, "K": sc.n_cat, "s": sc.scarcity, "sigma": sc.sigma,
                    "p_spike": sc.p_spike, "seed": sd, "sigma_f": sf}
            for name, m in (("fcfs", mf), ("infer_only", metrics(w, allocate(wn, dhat))),
                            ("v1_concentrate", metrics(w, allocate(wn, need_v1)))):
                rows.append({**base, "strategy": name, "beta": 1.5 * s_res if name.startswith("v1") else 0.0,
                             **{f"share_{k}": m[k] / opt[k] for k in ("m1", "m2", "m3")}})
    return rows


def summarize_j(d, by: list[str]):
    """J の表：share_m1〜m3 の平均と、同じ seed・条件の推し量りだけとの差（m1、ポイント）と 95% t 区間。"""
    import pandas as pd
    from scipy import stats
    keys = [c for c in ["exp", "n_buyers", "K", "s", "sigma", "p_spike"] if c in d.columns]
    io = d[d["strategy"] == "infer_only"][keys + ["seed", "share_m1"]].rename(columns={"share_m1": "io"})
    x = d.merge(io, on=keys + ["seed"])
    x["diff_pt"] = 100 * (x["share_m1"] - x["io"])
    out = []
    for key, g in x.groupby(by + ["strategy"]):
        m = g["diff_pt"].to_numpy()
        h = float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 and m.std() > 0 else 0.0
        out.append({**dict(zip(by + ["strategy"], key if isinstance(key, tuple) else (key,))), "n": len(g),
                    "m1": float(g["share_m1"].mean()), "m2": float(g["share_m2"].mean()),
                    "m3": float(g["share_m3"].mean()), "diff_pt": float(m.mean()), "ci95": h,
                    "beta": float(g["beta"].mean())})
    return pd.DataFrame(out)


def summarize(d):
    """使い方ごとの need_met_share の平均と、同じ seed の推し量りだけとの差（ポイント）の平均と 95% t 区間。"""
    import pandas as pd
    from scipy import stats
    io = d[d["strategy"] == "infer_only"][["sigma", "p_spike", "seed", "share"]].rename(columns={"share": "io"})
    x = d.merge(io, on=["sigma", "p_spike", "seed"])
    x["diff_pt"] = 100 * (x["share"] - x["io"])
    out = []
    for key, g in x.groupby(["sigma", "p_spike", "strategy", "beta"]):
        m = g["diff_pt"].to_numpy()
        h = float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 and m.std() > 0 else 0.0
        out.append({**dict(zip(["sigma", "p_spike", "strategy", "beta"], key)), "n": len(g),
                    "share": float(g["share"].mean()), "diff_pt": float(m.mean()), "ci95": h})
    return pd.DataFrame(out)


def _md(df) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument("--summarize")
    ap.add_argument("--md")
    ap.add_argument("--exp", default="i", choices=["i", "j1", "j2", "j2b", "j1c"])
    a = ap.parse_args(argv)
    if a.summarize and a.exp == "j1c":
        import pandas as pd
        d = pd.read_csv(a.summarize)
        t = d.groupby(["sigma_f", "strategy"])[["share_m1", "share_m2", "share_m3"]].mean().reset_index()
        text = (f"# plan.md J-2c：合い具合の推し量りの誤差\n\nコマンド：`python -m sim.need_cat --exp j1c --summarize {a.summarize}"
                + (f" --md {a.md}" if a.md else "") + "`\n\nK=4・s=0.3・σ=0.3・急 0.2・n=120、seed 0〜19。先着順は真の f で選ぶ。\n\n"
                + _md(t.pivot_table(index="sigma_f", columns="strategy", values=["share_m1", "share_m2", "share_m3"]).reset_index())
                + "\n")
        if a.md:
            Path(a.md).write_text(text, encoding="utf-8")
        print(text)
        return
    if a.summarize and a.exp == "j2b":
        import pandas as pd
        d = pd.read_csv(a.summarize)
        t = summarize_j(d[d["exp"] == "j2b"], ["K", "s", "sigma", "p_spike"])
        pv = t[t["strategy"] != "infer_only"].pivot_table(index=["K", "s", "sigma", "p_spike"], columns="strategy",
                                                          values="diff_pt").reset_index()
        agg = t[t["strategy"] != "infer_only"].groupby("strategy")["diff_pt"].agg(["mean", "min"]).reset_index()
        sw = summarize_j(d[d["exp"] == "j1b"], ["sigma"]).pivot_table(index="sigma", columns="strategy",
                                                                       values="m1").reset_index()
        text = (f"# plan.md J-2b：上乗せの較正と、生の申告の境目\n\nコマンド：`python -m sim.need_cat --exp j2b --summarize {a.summarize}"
                + (f" --md {a.md}" if a.md else "") + "`\n\n## J2b：集中の差（m1、推し量りだけとの差、ポイント。36 条件）\n\n" + _md(pv)
                + "\n\n## J2b：36 条件の平均と最小\n\n" + _md(agg)
                + "\n\n## J1b：生の申告（較正なし）の m1（K=4・s=0.3・急 0.2）\n\n" + _md(sw) + "\n")
        if a.md:
            Path(a.md).write_text(text, encoding="utf-8")
        print(text)
        return
    if a.summarize and a.exp in ("j1", "j2"):
        import pandas as pd
        d = pd.read_csv(a.summarize)
        parts = []
        if a.exp == "j1":
            for exp, by, title in (("j1", ["K", "s", "sigma", "p_spike"], "K・s の軸（n=120）"),
                                   ("j1", ["n_buyers", "sigma", "p_spike"], "n の軸（K=4・s=0.3）"),
                                   ("j1_sigma", ["sigma"], "雑音の境目（K=4・s=0.3・急 0.2）")):
                x = d[d["exp"] == exp]
                if by[0] == "K":
                    x = x[x["n_buyers"] == 120]
                if by[0] == "n_buyers":
                    x = x[(x["K"] == 4) & (x["s"] == 0.3)]
                parts.append(f"## {title}\n\n" + _md(summarize_j(x, by)))
        else:
            parts.append("## J2（K=4・s=0.3・n=120）\n\n" + _md(summarize_j(d, ["sigma", "p_spike"])))
        text = (f"# plan.md J：{a.exp}\n\nコマンド：`python -m sim.need_cat --exp {a.exp} --summarize {a.summarize}"
                + (f" --md {a.md}" if a.md else "") + "`\n\nm1〜m3 は各物差しでの最適に対する割合の平均。diff_pt は m1 での推し量りだけとの差（ポイント）、ci95 は seed の 95% t 区間の半幅。beta は使った上乗せの上限の平均。\n\n"
                + "\n\n".join(parts) + "\n")
        if a.md:
            Path(a.md).write_text(text, encoding="utf-8")
        print(text)
        return
    if a.summarize:
        import pandas as pd
        t = summarize(pd.read_csv(a.summarize))
        text = ("# plan.md I：仕組み v1 の比べ\n\nコマンド：`python -m sim.need_cat --summarize " + a.summarize
                + (f" --md {a.md}" if a.md else "") + "`\n\ndiff_pt は同じ seed の推し量りだけとの差（ポイント）。ci95 は seed の 95% t 区間の半幅。\n\n"
                + _md(t) + "\n")
        if a.md:
            Path(a.md).write_text(text, encoding="utf-8")
        print(text)
        return
    import csv, subprocess
    rows = {"i": run, "j1": run_j1, "j2": run_j2, "j2b": run_j2b, "j1c": run_j1c}[a.exp](list(range(a.seeds)))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        wr = csv.DictWriter(fh, fieldnames=cols + ["commit"], restval="")
        wr.writeheader()
        wr.writerows({**r, "commit": commit} for r in rows)


if __name__ == "__main__":
    main()
