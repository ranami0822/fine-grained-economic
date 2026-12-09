"""plan.md H-10（Y1）：転売できない場合の需要の嘘の得。既存の偏差の行（x10.csv・x5.csv）の集計し直し。
新しいシミュレーションは無い。

`python -m sim.need_nt_summarize --file research/stage2-liars/results/G-need/x10.csv --file research/stage2-liars/results/E-main/x5.csv --out research/stage2-liars/results/H-nt`

得の定義（H-10）：G_nt(v) = −Δp + v·ΔN。Δp = price_dev − price_ref、ΔN = need_dev − need_ref（本人の真の d·f）。
v_ref：正直な基準で受け取った focal の c_j/(d_i f_ij) の中央値（c_j = w_ref + price_ref。focal は四分位ごとの標本）。
"""
from __future__ import annotations
import argparse, os
import numpy as np, pandas as pd

TOL = 1e-9
KEYS = ["source_file", "need_source", "price_form", "n_buyers"]


def add_cols(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["dp"] = d["price_dev"] - d["price_ref"]
    d["dN"] = d["need_dev"] - d["need_ref"]
    d["is_lie"] = (d["q"] > 0) | (d["delta"] > 0)
    d["same_need"] = d["dN"].abs() <= TOL
    d["new_win"] = (d["won_ref"] == 0) & (d["won_dev"] == 1)
    return d


def v_ref_table(d: pd.DataFrame) -> pd.DataFrame:
    """正直な行（q=0, δ=0, a=1）で受け取った focal の c/(d f) の中央値。"""
    t = d[(~d["is_lie"]) & (d["a"] == 1.0) & (d["won_ref"] == 1) & (d["need_ref"] > TOL)].copy()
    t["c"] = t["w_ref"] + t["price_ref"]
    t["c_per_need"] = t["c"] / t["need_ref"]
    return t.groupby(KEYS)["c_per_need"].median().rename("v_ref").reset_index()


def g_nt(dp: np.ndarray, dN: np.ndarray, v: float) -> np.ndarray:
    return -dp + v * dN


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    d = add_cols(d)
    d = d.merge(v_ref_table(d), on=KEYS, how="left")
    lie = d[d["is_lie"] & (d["a"] == 1.0)]
    rows = []
    for key, g in lie.groupby(KEYS + ["q", "delta"]):
        vr = float(g["v_ref"].iloc[0])
        same = g[g["same_need"]]
        both = same[(same["won_ref"] == 1) & (same["won_dev"] == 1)]  # H-10 の文の「同じものを受け取った行」
        nw = g[g["new_win"]]
        vstar = (nw["price_dev"] / nw["need_dev"]).to_numpy() if len(nw) else np.array([])
        gv = g_nt(g["dp"].to_numpy(), g["dN"].to_numpy(), vr)
        rows.append({
            **dict(zip(KEYS + ["q", "delta"], key)),
            "n": len(g), "v_ref": vr,
            "share_Gw_pos": float((g["G_w"] > TOL).mean()),
            "n_sameN": len(same),
            "share_sameN_dp_neg": float((same["dp"] < -TOL).mean()) if len(same) else np.nan,
            "n_bothwon_sameN": len(both),
            "share_bothwon_dp_neg": float((both["dp"] < -TOL).mean()) if len(both) else np.nan,
            "n_newwin": len(nw),
            "median_vstar": float(np.median(vstar)) if len(vstar) else np.nan,
            "share_Gnt0_pos": float((g_nt(g["dp"].to_numpy(), g["dN"].to_numpy(), 0.0) > TOL).mean()),
            "share_Gntref_pos": float((gv > TOL).mean()),
            "mean_Gw": float(g["G_w"].mean()),
            "mean_Gnt_ref": float(gv.mean()),
            "mean_dp_sameN": float(same["dp"].mean()) if len(same) else np.nan,
        })
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    parts = []
    for f in a.file:
        x = pd.read_csv(f)
        x["source_file"] = os.path.basename(f)
        if "n_buyers" not in x:
            x["n_buyers"] = 60
        parts.append(x)
    s = summarize(pd.concat(parts, ignore_index=True))
    os.makedirs(a.out, exist_ok=True)
    s.to_csv(os.path.join(a.out, "summary-nt.csv"), index=False)
    with open(os.path.join(a.out, "summary-nt.md"), "w", encoding="utf-8") as fh:
        fh.write("# H-10 Y1：転売できない場合の得（集計し直し）\n\n")
        fh.write("コマンド：`python -m sim.need_nt_summarize " + " ".join(f"--file {f}" for f in a.file) + f" --out {a.out}`\n\n")
        fh.write(md(s) + "\n")
    print(md(s))


if __name__ == "__main__":
    main()
