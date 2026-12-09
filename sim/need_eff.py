"""plan.md H-19：効率の物差し。Y3（買い手の割合 φ が同じ嘘をついたときの需要の充足の割合）と、
一人の嘘で減る全体の充足（Y1b の行の集計し直し）。

実行：`python -m sim.need_eff --seeds 20 --procs 4 --out research/stage2-liars/results/H-eff/y3.csv`
集計：`python -m sim.need_eff --summarize research/stage2-liars/results/H-eff/y3.csv --y1b research/stage2-liars/results/H-nt/y1b.csv --md research/stage2-liars/results/H-eff/summary-y3.md`

need_met_share = 真の d·f の合計 ÷ 真の需要での最適（`allocate(world, funding=False)`）。最適は世界ごとに一回だけ解く。
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.need import NeedWorld, allocate, make_need_world, market_fcfs
from sim.need_decl import FORM_A, FORM_I, _worldfields, commit_hash, make_context, solve_form, write_csv

LIAR_STREAM = 31
PHIS = (0.0, 0.1, 0.3, 0.6, 1.0)
LIES = (("I", "delta", 0.1), ("I", "delta", 0.3), ("I", "delta", 0.5), ("A", "q", 0.5), ("A", "q", 1.0))


def liar_mask(n: int, seed: int, phi: float) -> np.ndarray:
    """乱数列 31 の並べ替えの先頭 round(φn) 人（φ について入れ子）。"""
    order = np.random.default_rng([seed, LIAR_STREAM]).permutation(n)
    mask = np.zeros(n, dtype=bool)
    mask[order[: int(round(phi * n))]] = True
    return mask


def need_met(world: NeedWorld, assign: np.ndarray, f: np.ndarray) -> float:
    i = np.flatnonzero(assign >= 0)
    return float((world.d[i] * f[i, assign[i]]).sum())


def upper_total(world: NeedWorld) -> float:
    return need_met(world, allocate(world, funding=False), world.fit_matrix())


def _y3_task(args) -> list[dict]:
    p, seed = args
    sc, dsc = _worldfields(p)
    world = make_need_world(sc, seed)
    ctx = make_context(world, sc, dsc, seed)
    f = world.fit_matrix()
    up = upper_total(world)
    n = world.n_buyers
    rows = [{**p, "seed": seed, "candidate": "market_fcfs", "lie": "", "level": 0.0, "phi": 0.0,
             "need_met_share": need_met(world, market_fcfs(world, sc, seed).assign, f) / up, "upper": up}]
    base = {}
    for cand, form in (("I", FORM_I), ("A", FORM_A)):
        r = solve_form(world, sc, dsc, seed, form, ctx)
        base[cand] = need_met(world, r.assign, f) / up
        rows.append({**p, "seed": seed, "candidate": cand, "lie": "", "level": 0.0, "phi": 0.0,
                     "need_met_share": base[cand], "upper": up})
    for cand, kind, level in LIES:
        form = FORM_I if cand == "I" else FORM_A
        for phi in PHIS[1:]:
            m = liar_mask(n, seed, phi)
            if kind == "delta":
                r = solve_form(world, sc, dsc, seed, form, ctx, shift=np.where(m, level, 0.0))
            else:
                r = solve_form(world, sc, dsc, seed, form, ctx, q=np.where(m, level, 0.0))
            rows.append({**p, "seed": seed, "candidate": cand, "lie": kind, "level": level, "phi": phi,
                         "need_met_share": need_met(world, r.assign, f) / up, "upper": up,
                         "status": str(r.info.get("milp_status", ""))})
    return rows


def conds() -> list[dict]:
    return [{"rho": 0.0, "price_need": 0, "n_buyers": n} for n in (60, 180)]


def run(seeds: list[int], procs: int) -> list[dict]:
    jobs = [(p, s) for p in conds() for s in seeds]
    if procs > 1:
        with ProcessPoolExecutor(max_workers=procs) as ex:
            chunks = list(ex.map(_y3_task, jobs, chunksize=1))
    else:
        chunks = [_y3_task(j) for j in jobs]
    c = commit_hash()
    return [{**r, "commit": c} for ch in chunks for r in ch]


# ---- 集計 ----

def summarize_y3(d):
    """条件ごとの need_met_share の平均と、同じ seed・候補の φ=0 からの落ち込み（ポイント）。"""
    import pandas as pd
    lie = d[d["candidate"].isin(["I", "A"])]
    b = lie[lie["phi"] == 0][["n_buyers", "seed", "candidate", "need_met_share"]].rename(columns={"need_met_share": "base"})
    x = lie[lie["phi"] > 0].merge(b, on=["n_buyers", "seed", "candidate"])
    x["drop_pt"] = 100 * (x["base"] - x["need_met_share"])
    t = x.groupby(["n_buyers", "candidate", "lie", "level", "phi"]).agg(
        share=("need_met_share", "mean"), drop_pt=("drop_pt", "mean"), drop_pt_max=("drop_pt", "max")).reset_index()
    ref = d[d["phi"] == 0].groupby(["n_buyers", "candidate"])["need_met_share"].mean().unstack()
    return t, ref


def one_liar_loss(y1b, seeds_upper: dict):
    """Y1b の一人の嘘の行：(本人の ΔN + other_need_net) ÷ 最適の合計（%）。"""
    d = y1b[(y1b["q"] > 0) | (y1b["delta"] > 0)].copy()
    d["upper"] = [seeds_upper[(n, s)] for n, s in zip(d["n_buyers"], d["seed"])]
    d["rel_pct"] = 100 * ((d["need_dev"] - d["need_ref"]) + d["other_need_net"]) / d["upper"]
    return d.groupby(["n_buyers", "candidate", "q", "delta"]).agg(
        mean_pct=("rel_pct", "mean"), worst_pct=("rel_pct", "min")).reset_index()


def _md(df) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--summarize")
    ap.add_argument("--y1b")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    if a.summarize:
        import pandas as pd
        d = pd.read_csv(a.summarize)
        t, ref = summarize_y3(d)
        text = "# H-19 Y3：大勢の嘘と効率\n\n" + "## φ=0 と先着順の市場（need_met_share の平均）\n\n" + _md(ref.reset_index()) + "\n\n"
        text += "## 嘘の割合 φ ごと（drop_pt は φ=0 からの落ち込み、ポイント）\n\n" + _md(t) + "\n"
        if a.y1b:
            up = d.drop_duplicates(["n_buyers", "seed"]).set_index(["n_buyers", "seed"])["upper"].to_dict()
            text += "\n## 一人の嘘で減る全体の充足（Y1b の行。%）\n\n" + _md(one_liar_loss(pd.read_csv(a.y1b), up)) + "\n"
        if a.md:
            Path(a.md).write_text(text, encoding="utf-8")
        print(text)
        return
    rows = run(list(range(a.seeds)), a.procs)
    write_csv(rows, Path(a.out))


if __name__ == "__main__":
    main()
