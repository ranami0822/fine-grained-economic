"""plan.md F の X6 / X7 の集計。`python -m sim.need_eps_summarize --dir research/stage2-liars/results/F-eps`

判定の定義は plan.md F-4 に事前に書いたとおり。事前登録の条件＝「配り先が変わらず（same_alloc）、基準でも嘘の後でも
誰も払える上限に頭打ちでない（capped_ref=0 かつ capped_dev=0）」。それ以外の集計は post hoc と明記して別の表にする。
"""
from __future__ import annotations
import argparse, os
import numpy as np, pandas as pd

KAPPA = 0.3  # --kappa で上書き（x6k は 1.0）
PSIS = (0.3, 1.0)


def load(d: str, name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(d, name))


def dev_rows(df: pd.DataFrame) -> pd.DataFrame:
    x = df[df["kind"] == "dev"].copy()
    x["dp"] = x["price_ref"] - x["price_dev"]
    x["rel"] = np.where(x["price_ref"] > 1e-12, x["dp"] / x["price_ref"].where(x["price_ref"] > 1e-12), np.nan)
    x["prereg"] = (x["same_alloc"] == 1) & (x["capped_ref"] == 0) & (x["capped_dev"] == 0) & (x["won_ref"] == 1)
    return x


def md(df: pd.DataFrame, fmt: str = "{:.4g}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def h41(x: pd.DataFrame) -> str:
    s = x[x["prereg"] & (x["a"] < 1)]
    err = (s["price_dev"] - s["p_pred"]).abs()
    ctrl = x[(x["a"] == 1)]
    rows = []
    for eta, g in s.groupby("price_eta"):
        e = (g["price_dev"] - g["p_pred"]).abs()
        rows.append({"η": eta, "行数": len(g), "最大誤差": e.max(), "1e-6を超えた行": int((e > 1e-6).sum()), "超過の割合": float((e > 1e-6).mean())})
    t = md(pd.DataFrame(rows))
    return (f"事前登録の条件（配り先が変わらず頭打ち無し・a<1）の全 {len(s)} 行の最大誤差 {err.max():.3g}、1e-6 超 {int((err>1e-6).sum())} 行。\n\n{t}\n\n"
            f"対照（a=1）{len(ctrl)} 行で価格が基準と一致しない行：{int(((ctrl['price_dev']-ctrl['price_ref']).abs()>1e-9).sum())}、G_w≠0 の行：{int((ctrl['G_w'].abs()>1e-9).sum())}。")


def h42(x: pd.DataFrame) -> str:
    s = x[x["prereg"] & (x["a"] < 1)].copy()
    s["予測 1−a^η"] = 1.0 - s["a"] ** s["price_eta"]
    g = s.groupby(["price_eta", "a"]).agg(行数=("rel", "size"), 実測の中央値=("rel", "median"), 予測=("予測 1−a^η", "first")).reset_index()
    g["差"] = g["実測の中央値"] - g["予測"]
    return md(g)


def pi_star(dp: pd.Series, A: pd.Series, psi: float) -> pd.Series:
    return dp / (dp + psi * A)


def h43(x: pd.DataFrame) -> str:
    out = []
    for label, cond in (("事前登録の条件", x["prereg"]), ("post hoc：配り先が変わらなければ頭打ちも含める", (x["same_alloc"] == 1) & (x["won_ref"] == 1))):
        s = x[cond & (x["a"] < 1) & (x["dp"] > 0)].copy()
        rows = []
        for psi in PSIS:
            s["pi"] = pi_star(s["dp"], s["A"], psi)
            bound = KAPPA / (KAPPA + psi)
            over = int((s["pi"] > bound + 1e-12).sum())
            q = s.groupby("asset_quartile")["pi"].mean()
            rows.append({"ψ": psi, "上限 κ/(κ+ψ)": bound, "行数": len(s), "π* の最大": s["pi"].max(), "上限超えの行": over,
                         "π* 平均 Q1": q.get(1, np.nan), "Q2": q.get(2, np.nan), "Q3": q.get(3, np.nan), "Q4": q.get(4, np.nan)})
        out.append(f"**{label}**\n\n" + md(pd.DataFrame(rows)))
    return "\n\n".join(out)


def h44(df: pd.DataFrame, x: pd.DataFrame) -> str:
    lv = df[df["kind"] == "level"]
    rows = []
    for (n, eta), g in lv.groupby(["n_buyers", "price_eta"]):
        r = {"n": n, "η": eta, "price/cost Q1": g["price_cost_q1"].mean(), "Q4": g["price_cost_q4"].mean(), "Q4/Q1": (g["price_cost_q4"] / g["price_cost_q1"]).mean(),
             "gini_after": g["gini_after"].mean(), "need_met": g["need_met_share"].mean(), "上限超え割合": g["cap_exceed_share"].mean() if "cap_exceed_share" in g else np.nan}
        rows.append(r)
    t1 = md(pd.DataFrame(rows))
    s = x[x["prereg"] & (x["a"] == 0.5)]
    g = s.groupby("price_eta")["rel"].agg(行数="size", 中央値="median").reset_index()
    z = x[(x["price_eta"] == 0.0) & (x["a"] < 1) & (x["same_alloc"] == 1) & (x["won_ref"] == 1)]
    z_un = z[(z["capped_dev"] == 0) & (z["capped_ref"] == 0)]
    z_nz = int((z_un["G_w"].abs() > 1e-9).sum())
    z_all_nz = int((z["G_w"].abs() > 1e-9).sum())
    # post hoc（単体テストと同じ論理）：η=0 で変わるのは i の上限だけ。i 自身が嘘の後で頭打ちでなければ価格は変わらないはず
    zf = z[z["price_dev"] < z["cap"] * z["a"] - 1e-9]  # cap は真の上限、a 倍が申告の上限
    z_f_nz = int((zf["G_w"].abs() > 1e-9).sum())
    t2 = md(g)
    ph = x[(x["same_alloc"] == 1) & (x["won_ref"] == 1) & (x["a"] == 0.5)].groupby("price_eta")["rel"].agg(行数="size", 中央値="median", 平均="mean").reset_index()
    t2 += "\n\n（post hoc）同じ集計で、頭打ちの有る行も含める（配り先が変わらない行）\n\n" + md(ph)
    return (f"水準（seed 平均）\n\n{t1}\n\na=0.5 の相対の得（事前登録の条件）の η ごとの中央値\n\n{t2}\n\n"
            f"η=0、配り先が変わらない行：事前登録の条件（誰も頭打ちでない）は {len(z_un)} 行で、そのうち G_w≠0 は {z_nz} 行。"
            f"頭打ちを含めた {len(z)} 行のうち G_w≠0 は {z_all_nz} 行（**上限の経路**。post hoc）。"
            f"post hoc：i 自身が嘘の後で頭打ちでない {len(zf)} 行のうち G_w≠0 は {z_f_nz} 行。")


def h45(x: pd.DataFrame) -> str:
    rows = []
    for psi in PSIS:
        pi = KAPPA / (KAPPA + psi)
        F = psi * x["A"]
        eg = (1 - pi) * x["G_w"] - pi * F
        x2 = x.assign(eg=eg)
        for label, cond in (("配り先が変わらず頭打ち無し（事前登録）", x2["prereg"]),
                            ("配り先が変わらない・頭打ち含む（post hoc）", (x2["same_alloc"] == 1) & (x2["won_ref"] == 1)),
                            ("配り先が変わる（受け取りが変わる）", (x2["same_alloc"] == 0) & (x2["won_ref"] == 1))):
            s = x2[cond & (x2["a"] < 1)]
            rows.append({"ψ": psi, "区分": label, "行数": len(s), "期待の得>0 の行": int((s["eg"] > 1e-12).sum()),
                         "最大": s["eg"].max() if len(s) else np.nan})
    return md(pd.DataFrame(rows))


def x3_h45(path: str, psi_list=PSIS) -> str:
    """E の x3（候補 A、n=180、基準は全員正直）の資産の嘘（q=0）の行で、配り先が変わる（他の人の受け取りが変わる）嘘の期待の得。"""
    d = pd.read_csv(path)
    s = d[(d["need_source"] == "declared") & (d["price_form"] == "asset") & (d["q"] == 0) & (d["a"] < 1) & (d["ref_a"] == 1) & (d["ref_q"] == 0)].copy()
    s["dp"] = s["price_ref"] - s["price_dev"]
    rows = []
    for nb, sn in s.groupby("n_buyers"):
        for psi in psi_list:
            pi = KAPPA / (KAPPA + psi)
            sn = sn.assign(eg=(1 - pi) * sn["G_w"] - pi * psi * sn["A"])
            for label, c in (("他の人の受け取りが変わらない（n_changed=0）", sn["n_changed"] == 0), ("他の人の受け取りが変わる（n_changed>0）", sn["n_changed"] > 0)):
                t = sn[c]
                rows.append({"n": int(nb), "ψ": psi, "区分": label, "行数": len(t), "G_w>0 の行": int((t["G_w"] > 1e-12).sum()),
                             "期待の得>0 の行": int((t["eg"] > 1e-12).sum()), "最大": t["eg"].max() if len(t) else np.nan})
    return md(pd.DataFrame(rows)) if len(s) else "（該当行なし）"


def main() -> None:
    global KAPPA
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="research/stage2-liars/results/F-eps")
    ap.add_argument("--file", default="x6.csv")
    ap.add_argument("--kappa", type=float, default=0.3)
    ap.add_argument("--x3", default="", help="E の x3.csv（H4-5 の配り先が変わる側。事前登録の再集計）")
    a = ap.parse_args()
    KAPPA = a.kappa
    df = load(a.dir, a.file)
    x = dev_rows(df)
    n_to = int((df.get("milp_timeout", 0) == 1).sum()) if "milp_timeout" in df else 0
    parts = [f"# F（X6/X7）の集計表（{a.file}、κ={KAPPA}）\n\n行数 {len(df)}（偏差 {len(x)}）、MILP 上限に当たった行 {n_to}。",
             "## H4-1 閉形式（P1）\n\n" + h41(x), "## H4-2 相対の得\n\n" + h42(x), "## H4-3 監査の下限 π*\n\n" + h43(x),
             "## H4-4 η の交換\n\n" + h44(df, x), "## H4-5 監査つきの期待の得\n\n" + h45(x)]
    if a.x3:
        parts.append("## H4-5（続き）E の x3（n=180、基準は全員正直）の資産の嘘\n\n" + x3_h45(a.x3))
    text = "\n\n".join(parts) + "\n"
    with open(os.path.join(a.dir, "summary-" + os.path.splitext(a.file)[0] + ".md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
