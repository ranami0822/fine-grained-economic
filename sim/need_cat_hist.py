"""plan.md J-7（J3）：複数期の v1。履歴の推し量りと、トークンの期限・繰り越し。
期の進行と買い手の状態（行動の平滑値・トークンの残り）は Mesa、配り先・推し量り・トークンの規則は自前（CLAUDE.md の Mesa の規則）。

実行：`python -m sim.need_cat_hist --seeds 20 --out research/stage2-liars/results/J-close/j3.csv`
集計：`python -m sim.need_cat_hist --summarize research/stage2-liars/results/J-close/j3.csv --md research/stage2-liars/results/J-close/summary-j3.md`
"""
from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import mesa
import numpy as np

from sim.need_cat import D_MIN, N_CAL, CatWorld, allocate, metrics, split_units

WORLD_STREAM, OBS_STREAM, CAL_STREAM, MESA_STREAM = 50, 51, 52, 53
STRATEGIES = ("S0_single", "S0_hist", "S1_concentrate", "S2_spike_only", "S3_carry")
BANK_CAP = 3


@dataclass(frozen=True)
class HistScenario:
    n_buyers: int = 120
    n_cat: int = 4
    sellers_per_cat: int = 6
    scarcity: float = 0.3
    sigma: float = 0.3
    p_spike: float = 0.2
    spike_low: float = 0.2
    spike_high: float = 0.5
    fit_low: float = 0.2
    T: int = 12
    drift: float = 0.0
    lam: float = 0.7
    c_beta: float = 1.5


def simulate_needs(rng: np.random.Generator, n: int, K: int, sc: HistScenario):
    """土台 b（漂いあり）と急な上乗せから、各期の真の需要 d_t（T, n, K）と土台 b_t を作る。"""
    b = np.empty((sc.T, n, K))
    b[0] = rng.beta(2.0, 2.0, size=(n, K))
    for t in range(1, sc.T):
        b[t] = np.clip(b[t - 1] + sc.drift * rng.standard_normal(size=(n, K)), 0.0, 1.0)
    spike = rng.uniform(size=(sc.T, n, K)) < sc.p_spike
    u = rng.uniform(sc.spike_low, sc.spike_high, size=(sc.T, n, K))
    return b, np.clip(b + spike * u, D_MIN, 1.0), spike


def observe(rng: np.random.Generator, b: np.ndarray, sc: HistScenario):
    """ラベル（最初の土台 + 雑音、一度だけ）と各期の行動（その期の土台 + 雑音）、行動の指数平滑。"""
    label = b[0] + sc.sigma * rng.standard_normal(size=b.shape[1:])
    behav = b + sc.sigma * rng.standard_normal(size=b.shape)
    ewma = np.empty_like(behav)
    ewma[0] = behav[0]
    for t in range(1, sc.T):
        ewma[t] = sc.lam * ewma[t - 1] + (1.0 - sc.lam) * behav[t]
    return label, behav, ewma


def calibrate(sc: HistScenario, seed: int) -> dict:
    """期 t ごとに、較正標本（乱数列 52、N_CAL 人 × 1 カテゴリ）で d_t を (1, ラベル, x_t) に最小二乗で当てる。
    x_t は一期だけ（行動 b_t）か履歴（平滑値）。返り値：{"single"|"hist": [(coef, s_res) × T]}。"""
    rng = np.random.default_rng([seed, CAL_STREAM])
    b, d, _ = simulate_needs(rng, N_CAL, 1, sc)
    label, behav, ewma = observe(rng, b, sc)
    out = {}
    for name, x in (("single", behav), ("hist", ewma)):
        fits = []
        for t in range(sc.T):
            X = np.column_stack([np.ones(N_CAL), label.ravel(), x[t].ravel()])
            coef, *_ = np.linalg.lstsq(X, d[t].ravel(), rcond=None)
            fits.append((coef, float(np.std(d[t].ravel() - X @ coef))))
        out[name] = fits
    return out


class Buyer(mesa.Agent):
    """買い手の状態：トークンの残り。行動の観測は模型がまとめて持つ（配列）。"""

    def __init__(self, model: "HistModel"):
        super().__init__(model)
        self.bank = 0

    def use_tokens(self, t: int, strategy: str) -> np.ndarray:
        i = self.unique_id - 1
        m = self.model
        d, spike = m.d[t, i], m.spike[t, i]
        out = np.zeros(m.sc.n_cat)
        if strategy == "S1_concentrate":
            out[d.argmax()] = 1.0
        elif strategy == "S2_spike_only":
            if spike.any():
                out[np.where(spike, d, -1.0).argmax()] = 1.0
        elif strategy == "S3_carry":
            self.bank = min(BANK_CAP, self.bank + 1)
            if spike.any():
                out[np.where(spike, d, -1.0).argmax()] = float(self.bank)
                self.bank = 0
        return out


class HistModel(mesa.Model):
    def __init__(self, sc: HistScenario, seed: int, strategy: str, cal: dict):
        super().__init__(rng=np.random.default_rng([seed, MESA_STREAM]))
        self.sc, self.strategy, self.cal = sc, strategy, cal
        n, K, S = sc.n_buyers, sc.n_cat, sc.sellers_per_cat
        wr = np.random.default_rng([seed, WORLD_STREAM])
        self.b, self.d, self.spike = simulate_needs(wr, n, K, sc)
        self.f = wr.uniform(sc.fit_low, 1.0, size=(sc.T, n, K * S))
        self.label, self.behav, self.ewma = observe(np.random.default_rng([seed, OBS_STREAM]), self.b, sc)
        self.seller_cat = np.repeat(np.arange(K), S)
        self.units = np.tile(split_units(math.ceil(sc.scarcity * n), S), K)
        Buyer.create_agents(self, n)
        self.t = 0
        self.shares: list[float] = []

    def step(self) -> None:
        t, sc = self.t, self.sc
        kind = "single" if self.strategy == "S0_single" else "hist"
        coef, s_res = self.cal[kind][t]
        x = self.behav[t] if kind == "single" else self.ewma[t]
        dhat = np.clip(coef[0] + coef[1] * self.label + coef[2] * x, D_MIN, 1.0)
        tok = np.array([a.use_tokens(t, self.strategy) for a in sorted(self.agents, key=lambda a: a.unique_id)])
        need = np.minimum(1.0, dhat + sc.c_beta * s_res * tok)
        w = CatWorld(d=self.d[t], label=self.label, behav=self.behav[t], f=self.f[t],
                     seller_cat=self.seller_cat, units=self.units)
        got = metrics(w, allocate(w, need))["m1"]
        opt = metrics(w, allocate(w, self.d[t]))["m1"]
        self.shares.append(got / opt)
        self.t += 1


def run_one(sc: HistScenario, seed: int) -> list[dict]:
    cal = calibrate(sc, seed)
    rows = []
    for st in STRATEGIES:
        m = HistModel(sc, seed, st, cal)
        for _ in range(sc.T):
            m.step()
        for t, sh in enumerate(m.shares):
            rows.append({"drift": sc.drift, "seed": seed, "strategy": st, "t": t + 1, "share_m1": sh,
                         "s_res_hist": cal["hist"][t][1], "s_res_single": cal["single"][t][1]})
    return rows


def run(seeds: list[int]) -> list[dict]:
    rows = []
    for drift in (0.0, 0.05):
        for sd in seeds:
            rows += run_one(HistScenario(drift=drift), sd)
    return rows


def summarize(d):
    """t=2〜12 の平均の m1 と、同じ seed の S0_hist との差（ポイント）・95% t 区間。"""
    import pandas as pd
    from scipy import stats
    x = d[d["t"] >= 2].groupby(["drift", "seed", "strategy"])["share_m1"].mean().reset_index()
    ref = x[x["strategy"] == "S0_hist"][["drift", "seed", "share_m1"]].rename(columns={"share_m1": "ref"})
    x = x.merge(ref, on=["drift", "seed"])
    x["diff_pt"] = 100 * (x["share_m1"] - x["ref"])
    out = []
    for (dr, st), g in x.groupby(["drift", "strategy"]):
        m = g["diff_pt"].to_numpy()
        h = float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))) if m.std() > 0 else 0.0
        out.append({"drift": dr, "strategy": st, "m1": float(g["share_m1"].mean()), "diff_vs_S0_hist_pt": float(m.mean()),
                    "ci95": h})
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
        d = pd.read_csv(a.summarize)
        bt = d.groupby(["drift", "strategy", "t"])["share_m1"].mean().unstack("t").reset_index()
        text = ("# plan.md J-7：複数期の v1（J3）\n\nコマンド：`python -m sim.need_cat_hist --summarize " + a.summarize
                + (f" --md {a.md}" if a.md else "") + "`\n\n## t=2〜12 の平均\n\n" + _md(summarize(d))
                + "\n\n## 期ごとの m1\n\n" + _md(bt) + "\n")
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
