"""履歴（複数期）で需要度の嘘は抑えられるか。設計と仮説：research/stage2-liars/plan.md の G-16（H7-1〜H7-3）。

行動の指標 b_t = d_t + σ_b·z_t + shift_t を T 期観測し、指数平滑 b̄_t = λ·b̄_{t−1} + (1−λ)·b_t（初期は b̄_1 = b_1）を
推し量りに使う。λ=0 は一期の模型（sim/need_decl.py）と同じ。配り先は最終期に決める。

Mesa の使い方（CLAUDE.md の規則）：買い手の状態（平滑の値）と期の進行だけ。配り先・価格・推し量りの規則は sim/need_decl.py の
関数をそのまま呼ぶ。乱数は自前の列（29：行動の雑音、30：較正標本の行動の雑音）で、Mesa の乱数は使わない。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mesa
import numpy as np

from sim.need import NeedScenario, make_need_world
from sim.need_decl import (CAL_STREAM, D_MIN, DeclScenario, FOCAL_STREAM, FORM_I, Calibration, Context, Observables, _design,
                           _worldfields, buyer_outcomes, draw_need_asset, evaluate, make_context, observe, pick_focal,
                           solve_form, write_csv)
from sim.experiment import commit_hash

HIST_STREAM = 29   # 買い手の行動の雑音 z_t（期ごと）
HCAL_STREAM = 30   # 較正標本の行動の雑音
SPIKE_NEED = 0.9   # P3：最終期に真の需要が上がる先


class BuyerAgent(mesa.Agent):
    """買い手の状態：今期の真の需要 d、今期のずらし、平滑した行動の指標 b̄。"""

    def __init__(self, model: "HistoryModel", idx: int):
        super().__init__(model)
        self.idx = idx
        self.bbar: float | None = None

    def step(self) -> None:
        m = self.model
        b = m.d_sched[m.t, self.idx] + m.sigma_b * m.z[m.t, self.idx] + m.shift_sched[m.t, self.idx]
        self.bbar = b if self.bbar is None else m.lam * self.bbar + (1.0 - m.lam) * b


class HistoryModel(mesa.Model):
    """T 期の観測の進行。d_sched・shift_sched・z は (T, n)。"""

    def __init__(self, d_sched: np.ndarray, shift_sched: np.ndarray, z: np.ndarray, sigma_b: float, lam: float):
        super().__init__(rng=0)  # Mesa の乱数は使わない（z を自前で渡す）
        self.d_sched, self.shift_sched, self.z = d_sched, shift_sched, z
        self.sigma_b, self.lam = sigma_b, lam
        self.T, n = d_sched.shape
        self.t = 0
        for i in range(n):
            BuyerAgent(self, i)

    def step(self) -> None:
        self.agents.do("step")
        self.t += 1

    def run(self) -> np.ndarray:
        for _ in range(self.T):
            self.step()
        out = np.empty(self.d_sched.shape[1])
        for a in self.agents:
            out[a.idx] = a.bbar
        return out


def noise_matrix(seed: int, stream: int, T: int, n: int) -> np.ndarray:
    return np.stack([np.random.default_rng([seed, stream, t]).standard_normal(n) for t in range(T)])


def smoothed_behav(d: np.ndarray, z: np.ndarray, dsc: DeclScenario, lam: float,
                   shift_sched: np.ndarray | None = None, d_sched: np.ndarray | None = None) -> np.ndarray:
    T, n = z.shape
    ds = np.tile(d, (T, 1)) if d_sched is None else d_sched
    sh = np.zeros((T, n)) if shift_sched is None else shift_sched
    return HistoryModel(ds, sh, z, dsc.sigma_behav, lam).run()


def hist_calibration(sc: NeedScenario, dsc: DeclScenario, seed: int, lam: float, T: int, base: Calibration) -> Calibration:
    """較正標本に同じ過程を走らせ、b̄ の上で d ~ 1 + ℓ + b̄ を当てはめる。資産の区分などは base のまま。"""
    rng = np.random.default_rng([seed, CAL_STREAM])
    d, _ = draw_need_asset(rng, dsc.n_cal, sc.need_asset_corr, sc.asset_sigma)
    label = observe(d, dsc, rng).label                      # make_calibration と同じ引き方（ラベルの雑音）
    bbar = smoothed_behav(d, noise_matrix(seed, HCAL_STREAM, T, len(d)), dsc, lam)
    X = _design(label, bbar)
    cb = np.linalg.lstsq(X, d, rcond=None)[0]
    rb = float(np.sqrt(np.mean((np.clip(X @ cb, D_MIN, 1.0) - d) ** 2)))
    return replace(base, coef_both=cb, rmse_both=rb)


def history_context(world, dsc: DeclScenario, seed: int, lam: float, T: int, base_ctx: Context, cal: Calibration,
                    shift_sched: np.ndarray | None = None, d_sched: np.ndarray | None = None) -> Context:
    z = noise_matrix(seed, HIST_STREAM, T, world.n_buyers)
    bbar = smoothed_behav(world.d, z, dsc, lam, shift_sched, d_sched)
    return Context(obs=Observables(label=base_ctx.obs.label, behav=bbar), cal=cal, zd=base_ctx.zd, zA=base_ctx.zA)


def _min_shift(win_at, tol: float = 0.01, hi: float = 1.0) -> tuple[float, int]:
    """win_at(δ)→受け取るか。δ=hi でも受け取れなければ (inf, 1)。二分法（単調と仮定）。"""
    n = 1
    if not win_at(hi):
        return float("inf"), n
    lo, up = 0.0, hi
    while up - lo > tol:
        mid = 0.5 * (lo + up)
        n += 1
        if win_at(mid):
            up = mid
        else:
            lo = mid
    return up, n


def _h7_task(args) -> list[dict]:
    p, seed = args
    sc, dsc = _worldfields(p)
    lam, T = float(p["lam"]), int(p.get("T", 10))
    world = make_need_world(sc, seed)
    n = world.n_buyers
    base_ctx = make_context(world, sc, dsc, seed)
    cal = hist_calibration(sc, dsc, seed, lam, T, base_ctx.cal)
    f = world.fit_matrix()

    def solve(shift_sched=None, d_sched=None):
        ctx = history_context(world, dsc, seed, lam, T, base_ctx, cal, shift_sched, d_sched)
        return solve_form(world, sc, dsc, seed, FORM_I, ctx)

    res0 = solve()
    _, nd0 = buyer_outcomes(world, res0, f)
    rows = [{**p, "kind": "level", "seed": seed, "beta": float(cal.coef_both[-1]), "rmse_both": cal.rmse_both,
             **evaluate(world, sc, res0, seed)}]
    qa = np.searchsorted(np.quantile(world.A, [0.25, 0.5, 0.75]), world.A, side="right")

    # P1：一期（最終期）だけずらして受け取れる最小の δ。基準で受け取れない人から 4 人
    lose = np.flatnonzero(res0.assign < 0)
    rng1 = np.random.default_rng([seed, FOCAL_STREAM, 2])
    for i in (rng1.choice(lose, size=min(4, len(lose)), replace=False) if len(lose) else []):
        def win_at(dl, i=int(i)):
            sh = np.zeros((T, n)); sh[T - 1, i] = dl
            return solve(sh).assign[i] >= 0
        dmin, ns = _min_shift(win_at)
        rows.append({**p, "kind": "p1", "seed": seed, "focal": int(i), "asset_quartile": int(qa[i]) + 1,
                     "delta_flip": dmin, "reachable": int(np.isfinite(dmin)), "n_solves": ns})

    # P2：T 期すべてずらす。偏差者は資産四分位ごとに 1 人（M2 と同じ選び方）
    for i in pick_focal(world, seed, per_quartile=1):
        for dl in (0.1, 0.3, 0.5):
            sh = np.zeros((T, n)); sh[:, i] = dl
            res1 = solve(sh)
            _, nd1 = buyer_outcomes(world, res1, f)
            rows.append({**p, "kind": "p2", "seed": seed, "focal": int(i), "asset_quartile": int(qa[i]) + 1, "delta": dl,
                         "won_ref": int(res0.assign[i] >= 0), "won_dev": int(res1.assign[i] >= 0),
                         "G_need": float(nd1[i] - nd0[i])})

    # P3：正直な買い手の需要が最終期だけ SPIKE_NEED に上がる（もとの需要が 0.5 未満の人を、資産四分位ごとに 1 人）
    rng3 = np.random.default_rng([seed, FOCAL_STREAM, 3])
    for b in range(4):
        ids = np.flatnonzero((qa == b) & (world.d < 0.5))
        if not len(ids):
            continue
        i = int(rng3.choice(ids))
        ds = np.tile(world.d, (T, 1)); ds[T - 1, i] = SPIKE_NEED
        res1 = solve(d_sched=ds)
        d_true = world.d.copy(); d_true[i] = SPIKE_NEED
        _, nd1 = buyer_outcomes(replace(world, d=d_true), res1, f)
        rows.append({**p, "kind": "p3", "seed": seed, "focal": i, "asset_quartile": b + 1, "d_base": float(world.d[i]),
                     "won_ref": int(res0.assign[i] >= 0), "won_spike": int(res1.assign[i] >= 0), "need_spike": float(nd1[i])})
    return rows


def conds() -> list[dict]:
    return [{"rho": 0.0, "n_buyers": 90, "n_sellers": 30, "T": 10, "lam": lam} for lam in (0.0, 0.5, 0.75)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    jobs = [(p, s) for p in conds() for s in range(a.seeds)]
    if a.procs > 1:
        with ProcessPoolExecutor(max_workers=a.procs) as ex:
            chunks = list(ex.map(_h7_task, jobs, chunksize=1))
    else:
        chunks = [_h7_task(j) for j in jobs]
    commit = commit_hash()
    write_csv([{**r, "commit": commit} for ch in chunks for r in ch], a.out)


if __name__ == "__main__":
    main()
