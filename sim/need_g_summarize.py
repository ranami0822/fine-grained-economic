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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x5", default="")
    ap.add_argument("--x10", default="")
    ap.add_argument("--out", default="research/stage2-liars/results/G-need")
    a = ap.parse_args()
    parts = ["# G（X9・X10）の集計表"]
    if a.x5:
        parts.append("## X9 行動のずらしの費用（x5.csv の再集計）\n\n" + x9(pd.read_csv(a.x5)))
    if a.x10:
        d10 = pd.read_csv(a.x10)
        parts.append(f"## X10 他の買い手の需要の損失（{len(d10)} 行）\n\n" + x10(d10))
    text = "\n\n".join(parts) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary-tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
