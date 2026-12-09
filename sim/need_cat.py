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


def allocate(world: CatWorld, need: np.ndarray) -> np.ndarray:
    """カテゴリごとに Σ need_ik·f_ij を最大にする割当。返り値 (n, K)：受け取る売り手の番号（無ければ −1）。"""
    n, K = need.shape
    out = np.full((n, K), -1, dtype=int)
    for k in range(K):
        sel = np.flatnonzero(world.seller_cat == k)
        cols = np.repeat(sel, world.units[sel])
        W = need[:, [k]] * world.f[:, cols]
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
    a = ap.parse_args(argv)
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
    rows = run(list(range(a.seeds)))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["commit"])
        wr.writeheader()
        wr.writerows({**r, "commit": commit} for r in rows)


if __name__ == "__main__":
    main()
