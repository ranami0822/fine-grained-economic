"""plan.md G の X9・X10 の集計。
`python -m sim.need_g_summarize --x5 research/stage2-liars/results/E-main/x5.csv --x10 research/stage2-liars/results/G-need/x10.csv --out research/stage2-liars/results/G-need`

X9：行動のずらしに費用 c(δ)=c₀·δ を付けたときの、得 G−c(δ)（x5.csv の再集計。新しいシミュレーションは無い）。
X10：嘘で他の買い手が失う需要（other_need_loss）。判定の定義は plan.md G-7 に事前に書いたとおり。
"""
from __future__ import annotations
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

C0_GRID = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
DELTAS = (0.1, 0.3, 0.5)


def md(df: pd.DataFrame, fmt: str = "{:.4g}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def seed_ci(x: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """seed ごとの平均 → 平均と 95% t 区間（seed が独立の単位）。"""
    m = x.groupby("seed")[col].mean().to_numpy()
    mu = float(m.mean())
    if len(m) < 2:
        return mu, np.nan, np.nan
    h = float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)))
    return mu, mu - h, mu + h


def x9(d: pd.DataFrame) -> str:
    parts = []
    ctrl = d[d["delta"] == 0.0]
    parts.append(f"対照（δ=0）{len(ctrl)} 行：G_w≠0 の行 {int((ctrl['G_w'].abs() > 1e-9).sum())}、G_need≠0 の行 {int((ctrl['G_need'].abs() > 1e-9).sum())}。")
    sumrows, fal = [], []
    for (n, cand), g in d[d["delta"] > 0].groupby(["n_buyers", "candidate"]):
        prim = "G_need" if n == 180 else "G_w"
        sec = "G_w" if n == 180 else "G_need"
        for meas, role in ((prim, "主"), (sec, "副")):
            means = {dl: seed_ci(g[g["delta"] == dl], meas) for dl in DELTAS}
            # 連続な c0 の下限：全 δ で平均 ≤ 0 になる最小の c0 = max_δ 平均G/δ
            c0_cont = max(0.0, max(means[dl][0] / dl for dl in DELTAS))
            c0_star = next((c for c in C0_GRID if all(means[dl][0] - c * dl <= 0 for dl in DELTAS)), None)
            gd = (g[meas] / g["delta"])
            row = {"n": n, "候補": cand, "物差し": f"{meas}（{role}）",
                   **{f"平均G(δ={dl})": means[dl][0] for dl in DELTAS},
                   "c₀ の連続な下限": c0_cont, "c₀*（格子）": c0_star if c0_star is not None else "なし",
                   "c₀* での得>0 の割合": float(((g[meas] - (c0_star or 0) * g["delta"]) > 1e-12).mean()) if c0_star is not None else np.nan,
                   "95%を0以下にする c₀（G/δ の 95 分位）": float(np.quantile(gd, 0.95))}
            sumrows.append(row)
            if role == "主":
                big = means[0.5][0]
                fal.append({"n": n, "候補": cand, "判定": ("外れ（格子で到達しない）" if c0_star is None else
                                                        ("外れ（c₀*·0.5 ≥ 10×平均G(0.5)）" if big > 0 and c0_star * 0.5 >= 10 * big else "支持"))
                            if True else "", "c₀*·0.5": (c0_star or np.nan) * 0.5, "10×平均G(0.5)": 10 * big})
    parts.append("**費用 c(δ)=c₀δ を引いた得の表**（主＝n=180 は G_need、n=60 は G_w。副はもう一方。平均は seed ごとの平均の平均）\n\n" + md(pd.DataFrame(sumrows)))
    parts.append("**H5-2 の判定（主の物差し）**\n\n" + md(pd.DataFrame(fal)))
    # 平均G(δ) の区間
    ci = []
    for (n, cand), g in d[d["delta"] > 0].groupby(["n_buyers", "candidate"]):
        prim = "G_need" if n == 180 else "G_w"
        for dl in DELTAS:
            mu, lo, hi = seed_ci(g[g["delta"] == dl], prim)
            ci.append({"n": n, "候補": cand, "物差し": prim, "δ": dl, "平均G": mu, "95%区間 下": lo, "上": hi})
    parts.append("**平均 G(δ) の区間（seed 20 個の t 区間）**\n\n" + md(pd.DataFrame(ci)))
    parts.append("**（post hoc）**\n\n" + x9_posthoc(d))
    return "\n\n".join(parts)


def x9_posthoc(d: pd.DataFrame) -> str:
    """post hoc（X9 の結果を見てから足した）：I と B の配り先が同一か、得が「受け取れなかった人が受け取れた行」に集中するか。"""
    k = ["n_buyers", "seed", "focal", "delta"]
    a = d[d["candidate"] == "I"].set_index(k).sort_index()
    b = d[d["candidate"] == "B"].set_index(k).sort_index()
    same = a.index.equals(b.index)
    out = [f"I と B の行が一対一に対応：{same}。G_need の差の最大 {(a.G_need - b.G_need).abs().max():.3g}、受け取り（won_dev）の差の最大 {(a.won_dev - b.won_dev).abs().max():.3g}、n_changed の差の最大 {(a.n_changed - b.n_changed).abs().max():.3g}（価格の形だけが違い、配り先は同じ）。"]
    rows = []
    for n, g in d[(d["candidate"] == "I") & (d["delta"] > 0)].groupby("n_buyers"):
        pos = g[g["G_need"] > 1e-12]
        flip = pos[(pos["won_ref"] == 0) & (pos["won_dev"] == 1)]
        rest = pos[pos["won_ref"] == 1]
        rows.append({"n": n, "G_need>0 の行": len(pos), "うち受け取れなかった人が受け取れた行": len(flip), "その割合": len(flip) / max(len(pos), 1),
                     "その行の平均G_need": flip["G_need"].mean() if len(flip) else np.nan,
                     "すでに受け取っていた行の平均G_need": rest["G_need"].mean() if len(rest) else np.nan})
    return out[0] + "\n\n" + md(pd.DataFrame(rows))


def x10(d: pd.DataFrame) -> str:
    rows = []
    d = d.copy()
    for (n, cand, q, dl), g in d.groupby(["n_buyers", "candidate", "q", "delta"]):
        lab = "対照（嘘なし）" if (q == 0 and dl == 0) else (f"q={q}" if q > 0 else f"δ={dl}")
        loss = seed_ci(g, "other_need_loss")
        gw, gn = g["G_w"].mean(), g["G_need"].mean()
        rows.append({"n": n, "候補": cand, "嘘": lab, "行数": len(g), "他の人の需要の損失 平均": loss[0], "95%下": loss[1], "上": loss[2],
                     "損失>0 の行の割合": float((g["other_need_loss"] > 1e-12).mean()), "差し引き other_need_net 平均": g["other_need_net"].mean(),
                     "G_w 平均": gw, "G_need 平均": gn,
                     "損失/G_need（平均の比）": (loss[0] / gn) if gn > 1e-12 else np.nan})
    t = md(pd.DataFrame(rows))
    h = []
    for (n, cand), g in d[(d["n_buyers"] == 180) & ((d["q"] > 0) | (d["delta"] > 0))].groupby(["n_buyers", "candidate"]):
        h.append({"n": n, "候補": cand, "損失の平均": g["other_need_loss"].mean(), "G_w の平均": g["G_w"].mean(),
                  "H5-4（事前登録の文）損失>G_w": "支持" if g["other_need_loss"].mean() > g["G_w"].mean() else "外れ",
                  "G_need の平均": g["G_need"].mean(), "損失>G_need（同じ単位。事前登録の判定ではない）": "はい" if g["other_need_loss"].mean() > g["G_need"].mean() else "いいえ"})
    return t + "\n\n**H5-4 の判定（n=180、嘘のある行をまとめて）**\n\n" + md(pd.DataFrame(h)) if h else t


def m1(d: pd.DataFrame) -> str:
    """H6-1：基準で受け取れない買い手の過半数は δ≤0.5 で受け取れる（最小 δ の中央値が 0.3 前後）。届かない人は δ=∞ として数える。"""
    n = len(d)
    reach = d[d["reachable"] == 1]
    within = int(((d["reachable"] == 1) & (d["delta_flip"] <= 0.5 + 1e-12)).sum())
    q = reach["delta_flip"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]) if len(reach) else pd.Series(dtype=float)
    all_med = d["delta_flip"].fillna(np.inf).median()
    head = (f"受け取れない買い手 {n} 人（seed {d['seed'].nunique()} 個）。δ=1 で届く {len(reach)} 人（{len(reach)/n:.3f}）、δ≤0.5 で受け取れる {within} 人（{within/n:.3f}）。"
            f"届かない人を ∞ として数えた中央値 {all_med:.4g}、届く人だけの中央値 {reach['delta_flip'].median():.4g}。"
            f"単調性の検査（δ=0.5 の直接の解きと二分法の結果が合う）：{int(d['consistent'].sum())}/{n}。受け取れた時の G_need の平均 {reach['G_need_flip'].mean():.4g}。")
    qt = pd.DataFrame({"分位": [0.1, 0.25, 0.5, 0.75, 0.9], "最小 δ（届く人だけ）": q.to_numpy() if len(q) else np.nan})
    byq = d.groupby("asset_quartile").apply(lambda g: pd.Series({"人数": len(g), "δ≤0.5 の割合": float(((g["reachable"] == 1) & (g["delta_flip"] <= 0.5 + 1e-12)).mean()),
                                                                  "最小 δ の中央値（届く人）": g.loc[g["reachable"] == 1, "delta_flip"].median()}), include_groups=False).reset_index()
    verdict = "支持" if within / n > 0.5 else "外れ"
    return head + f"\n\n**H6-1 の判定：{verdict}**（δ≤0.5 で受け取れる割合 {within/n:.3f}、基準は 0.5 超）\n\n" + md(qt) + "\n\n資産四分位別\n\n" + md(byq)


def m2(d: pd.DataFrame) -> str:
    """H6-2：ある τ で (a) 偏差者の E[G_need]/δ の 95 分位 ≤ 0.5、かつ (b) 正直な買い手の need_met の落ち幅 ≤ 0.05（τ=0 との差、絶対値）。"""
    lv = d[d["kind"] == "level"]
    dv = d[d["kind"] == "dev"].copy()
    base = lv[lv["tau"] == 0.0]["need_met_share"].mean()
    rows = []
    for tau, g in dv.groupby("tau"):
        e = g.groupby(["seed", "focal", "delta"]).agg(EG=("G_need", "mean"), win=("won_dev", "mean"), loss=("other_need_loss", "mean")).reset_index()
        e["EG_per_delta"] = e["EG"] / e["delta"]
        nm = lv[lv["tau"] == tau]["need_met_share"].mean()
        q95 = float(e["EG_per_delta"].quantile(0.95))
        drop = float(base - nm)
        rows.append({"τ": tau, "偏差の単位数": len(e), "平均 E[G_need]": e["EG"].mean(), "E[G]/δ の 95 分位": q95, "E[G]/δ の平均": e["EG_per_delta"].mean(),
                     "他の人の需要の損失 平均": e["loss"].mean(), "need_met（正直）": nm, "落ち幅（τ=0 との差）": drop,
                     "(a) 95分位≤0.5": "はい" if q95 <= 0.5 else "いいえ", "(b) 落ち幅≤0.05": "はい" if drop <= 0.05 else "いいえ"})
    t = pd.DataFrame(rows)
    # post hoc：seed 単位のブートストラップ（2000 回、乱数 seed 0）。95 分位は標本が粗いので不確かさを見る
    rng = np.random.default_rng(0)
    seeds = np.sort(d["seed"].unique())
    base_nm = lv[lv["tau"] == 0.0].groupby("seed")["need_met_share"].mean()
    e_all = dv.groupby(["tau", "seed", "focal", "delta"]).agg(EG=("G_need", "mean")).reset_index()
    e_all["r"] = e_all["EG"] / e_all["delta"]
    bs = []
    for tau, g in e_all.groupby("tau"):
        nm = lv[lv["tau"] == tau].groupby("seed")["need_met_share"].mean()
        by_seed = {sd: gg for sd, gg in g.groupby("seed")}
        q, mn, dr = [], [], []
        for _ in range(2000):
            sel = rng.choice(seeds, len(seeds))
            gg = pd.concat([by_seed[x] for x in sel])
            q.append(gg["r"].quantile(0.95)); mn.append(gg["EG"].mean()); dr.append(np.mean([base_nm[x] - nm[x] for x in sel]))
        bs.append({"τ": tau, "95分位 下": np.percentile(q, 2.5), "95分位 上": np.percentile(q, 97.5), "平均E[G] 下": np.percentile(mn, 2.5), "平均E[G] 上": np.percentile(mn, 97.5),
                   "落ち幅 下": np.percentile(dr, 2.5), "落ち幅 上": np.percentile(dr, 97.5)})
    ok = t[(t["τ"] > 0) & (t["(a) 95分位≤0.5"] == "はい") & (t["(b) 落ち幅≤0.05"] == "はい")]
    verdict = ("支持（τ=" + ", ".join(f"{v:g}" for v in ok["τ"]) + "）") if len(ok) else "外れ（どの τ でも (a)(b) の両方は満たさない）"
    return f"**H6-2 の判定：{verdict}**\n\n" + md(t) + "\n\n**（post hoc）seed 単位のブートストラップ 95% 区間**\n\n" + md(pd.DataFrame(bs))


def h7(d: pd.DataFrame) -> str:
    """plan.md G-16。H7-1：一期だけのずらしの最小 δ の中央値（届かない人は ∞）が λ=0 比 1.5 倍（λ=0.5）・2.5 倍（λ=0.75）以上。
    H7-2：続けるずらし（δ=0.5）の E[G_need] が λ=0.75 で λ=0 の 0.7 倍以上。H7-3：需要が急に上がった正直な買い手の受け取り割合が
    λ=0 比 0.9 倍以下（λ=0.5）・0.8 倍以下（λ=0.75）。"""
    lams = sorted(d["lam"].unique())
    lv = d[d["kind"] == "level"]
    lvl = lv.groupby("lam").agg(β=("beta", "mean"), 推し量りの誤差=("rmse_both", "mean"), need_met=("need_met_share", "mean")).reset_index()
    p1 = d[d["kind"] == "p1"].copy()
    p1["dm"] = p1["delta_flip"].replace([np.inf], np.inf)
    r1 = []
    for lam, g in p1.groupby("lam"):
        r1.append({"λ": lam, "人数": len(g), "届かない割合": float((g["reachable"] == 0).mean()), "最小 δ の中央値（届かない=∞）": float(np.median(g["delta_flip"].fillna(np.inf))),
                   "届く人だけの中央値": float(g.loc[g["reachable"] == 1, "delta_flip"].median())})
    t1 = pd.DataFrame(r1)
    m0 = float(t1.loc[t1["λ"] == 0, "最小 δ の中央値（届かない=∞）"].iloc[0])
    t1["λ=0 比"] = t1["最小 δ の中央値（届かない=∞）"] / m0
    def v1(lam, thr):
        r = t1[t1["λ"] == lam].iloc[0]
        return "支持" if (r["λ=0 比"] >= thr or r["届かない割合"] >= 0.5) else "外れ"
    p2 = d[(d["kind"] == "p2") & (d["delta"] == 0.5)]
    g2 = {lam: seed_ci(g, "G_need") for lam, g in p2.groupby("lam")}
    r2 = [{"λ": lam, "平均 E[G_need]（δ=0.5）": g2[lam][0], "95%下": g2[lam][1], "上": g2[lam][2], "λ=0 比": g2[lam][0] / g2[0.0][0]} for lam in lams]
    p2all = d[d["kind"] == "p2"].groupby(["lam", "delta"])["G_need"].mean().unstack().reset_index()
    p3 = d[d["kind"] == "p3"]
    r3 = []
    for lam, g in p3.groupby("lam"):
        r3.append({"λ": lam, "人数": len(g), "最終期に受け取れた割合": float(g["won_spike"].mean()), "需要の充足の平均": float(g["need_spike"].mean()),
                   "上がる前に受け取れていた割合": float(g["won_ref"].mean())})
    t3 = pd.DataFrame(r3)
    w0 = float(t3.loc[t3["λ"] == 0, "最終期に受け取れた割合"].iloc[0])
    t3["λ=0 比"] = t3["最終期に受け取れた割合"] / w0
    def v3(lam, thr):
        return "支持" if float(t3.loc[t3["λ"] == lam, "λ=0 比"].iloc[0]) <= thr else "外れ"
    def v2():
        return "支持" if g2[0.75][0] / g2[0.0][0] >= 0.7 else "外れ"
    judge = (f"**H7-1**：λ=0.5 は{v1(0.5, 1.5)}、λ=0.75 は{v1(0.75, 2.5)}。**H7-2**：{v2()}（λ=0.75 の比 {g2[0.75][0] / g2[0.0][0]:.3g}）。"
             f"**H7-3**：λ=0.5 は{v3(0.5, 0.9)}、λ=0.75 は{v3(0.75, 0.8)}。")
    return (judge + "\n\n水準（正直なとき）\n\n" + md(lvl) + "\n\n**P1 一期だけのずらし**\n\n" + md(t1) + "\n\n**P2 続けるずらし（δ=0.5）**\n\n" + md(pd.DataFrame(r2)) +
            "\n\nδ 別の平均 G_need\n\n" + md(p2all) + "\n\n**P3 需要が急に上がる正直な買い手**\n\n" + md(t3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x5", default="")
    ap.add_argument("--x10", default="")
    ap.add_argument("--m1", default="")
    ap.add_argument("--m2", default="")
    ap.add_argument("--h7", default="")
    ap.add_argument("--out", default="research/stage2-liars/results/G-need")
    a = ap.parse_args()
    parts = ["# G（X9・X10）の集計表"]
    if a.x5:
        parts.append("## X9 行動のずらしの費用（x5.csv の再集計）\n\n" + x9(pd.read_csv(a.x5)))
    if a.x10:
        d10 = pd.read_csv(a.x10)
        parts.append(f"## X10 他の買い手の需要の損失（{len(d10)} 行）\n\n" + x10(d10))
    if a.m1:
        parts.append("## M1 閾値を越えるのに要る最小の δ\n\n" + m1(pd.read_csv(a.m1)))
    if a.m2:
        parts.append("## M2 雑音つきの配り方\n\n" + m2(pd.read_csv(a.m2)))
    if a.h7:
        parts.append("## H7 履歴（複数期）\n\n" + h7(pd.read_csv(a.h7)))
    text = "\n\n".join(parts) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary-tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
