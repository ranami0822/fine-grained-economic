"""段階2 本流の結果（results/E-main/*.csv）を、仮説ごとの表（markdown）にまとめる。

使い方：python -m sim.need_decl_summarize --dir research/stage2-liars/results/E-main
どの表も、**seed を単位に集計してから**平均と 95% 信頼区間（t 分布）を出す（同じ世界の中の買い手・嘘は独立でない）。
判定語を機械的に出しているのは X1（H3-1）と X2（H3-3 の順序）だけ。ほかの仮説の判定は、表の値を plan.md の E-2 の「外れた判定」に人が当てて E-6 に書いた。
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as tdist

KAPPA = 0.3
D_LOW, D_HIGH = (float(x) for x in beta.ppf([0.25, 0.75], 2.0, 2.0))  # 需要度の下位・上位 1/4 の境目（Beta(2,2)）


def load(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if v == "":
                    out[k] = None
                    continue
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
            rows.append(out)
    return rows


def ci(vals) -> tuple[float, float, float]:
    """(平均, 下限, 上限)。nan は除く。2 個未満なら区間は nan。"""
    x = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def fmt(c, nd=3) -> str:
    m, lo, hi = c
    if not np.isfinite(m):
        return "nan"
    if not np.isfinite(lo):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def per_seed(rows: list[dict], fn) -> dict[int, float]:
    """seed ごとに fn(その seed の行) を求める。"""
    by = defaultdict(list)
    for r in rows:
        by[int(r["seed"])].append(r)
    return {s: fn(rs) for s, rs in sorted(by.items())}


def group(rows: list[dict], keys: list[str]) -> dict[tuple, list[dict]]:
    g = defaultdict(list)
    for r in rows:
        g[tuple(0.0 if r[k] is None else r[k] for k in keys)].append(r)
    return dict(sorted(g.items(), key=lambda kv: tuple(str(x) for x in kv[0])))


def table(header: list[str], body: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for b in body:
        lines.append("| " + " | ".join(str(x) for x in b) + " |")
    return "\n".join(lines)


def mean_metric(rows, col):
    ps = per_seed(rows, lambda rs: float(np.nanmean([r[col] for r in rs if r[col] is not None] or [np.nan])))
    return ci(ps.values())


# ---- X1：宣言の雑音（H3-1・H3-2） ----

def s_x1(rows: list[dict]) -> str:
    out = ["## X1 宣言の雑音（H3-1・H3-2）",
           "需要度の充足 = need_met_share（真の d で数える。上限は 1）。差 = 候補 A − 先着順（同じ世界・同じ seed の対）。",
           "cap_exceed = 受け取った買い手のうち、価格が**真の**払える上限を超えた割合。agree = 合意（buyers_ok かつ sellers_ok かつ gini_ok）の割合。",
           "H3-1 の判定：差の 95% 区間の上端が 0 以下なら「先着順を下回った」（予想が外れ）。H3-2 の判定：σ_A=0.5 で cap_exceed < 0.01 なら外れ。"]
    body = []
    keys = ["n_buyers", "rho", "sigma_d", "sigma_A"]
    for k, rs in group(rows, keys).items():
        by = {m: [r for r in rs if r["mechanism"] == m] for m in ("decl_A", "truth", "market_fcfs", "market_asset_order")}
        ds = per_seed(by["decl_A"], lambda x: x[0]["need_met_share"])
        fs = per_seed(by["market_fcfs"], lambda x: x[0]["need_met_share"])
        diff = ci([ds[s] - fs[s] for s in ds])
        verdict = "先着順を下回った" if np.isfinite(diff[2]) and diff[2] <= 0 else ""
        body.append([*(f"{x:g}" for x in k), fmt(mean_metric(by["truth"], "need_met_share")),
                     fmt(mean_metric(by["decl_A"], "need_met_share")), fmt(mean_metric(by["market_fcfs"], "need_met_share")),
                     fmt(diff), verdict,
                     fmt(mean_metric(by["decl_A"], "cap_exceed_share")), fmt(mean_metric(by["decl_A"], "agreement"), 2),
                     fmt(mean_metric(by["decl_A"], "unmet_need_share"))])
    out.append(table(["n", "ρ", "σ_d", "σ_A", "真の値(上限)", "A", "先着順", "差 A−先着順", "判定", "cap_exceed", "agree", "unmet"], body))
    return "\n\n".join(out)


# ---- X2：推し量り（H3-3） ----

def s_x2(rows: list[dict]) -> str:
    out = ["## X2 需要度の出どころ（H3-3）",
           "資産は真実で申告。declared は σ_d の雑音つき申告。d_rmse = 申告または推し量りの d̂ と真の d の二乗平均の平方根。",
           "H3-3 の判定：順序が ラベルだけ < ラベル+行動 < 真の値 でなければ外れ。"]
    body = []
    for k, rs in group(rows, ["n_buyers", "rho", "sigma_label", "sigma_behav"]).items():
        def m(name, col="need_met_share", sd=None):
            sel = [r for r in rs if r["mechanism"] == name and (sd is None or r["sigma_d"] == sd)]
            return mean_metric(sel, col)
        il, ib = m("infer_label"), m("infer_both")
        order = "OK" if il[0] < ib[0] < m("truth")[0] else "順序が外れ"
        body.append([*(f"{x:g}" for x in k), fmt(m("market_fcfs")), fmt(il), fmt(ib), fmt(m("truth")), order,
                     fmt(m("infer_label", "d_rmse"), 3), fmt(m("infer_both", "d_rmse"), 3),
                     *[f"{fmt(m('declared', sd=s))} / rmse {m('declared', 'd_rmse', s)[0]:.3f}" for s in (0.1, 0.2, 0.4)]])
    out.append(table(["n", "ρ", "σ_ℓ", "σ_b", "先着順", "ラベルだけ", "ラベル+行動", "真の値", "順序", "rmse(label)",
                      "rmse(both)", "宣言 σ_d=0.1", "宣言 σ_d=0.2", "宣言 σ_d=0.4"], body))
    return "\n\n".join(out)


# ---- X3：一人の偏差（候補 A。H3-4・5・6・8） ----

def _share_pos(rs, col="G_w", eps=1e-12):
    return float(np.mean([r[col] > eps for r in rs])) if rs else float("nan")


def s_x3(rows: list[dict]) -> str:
    out = ["## X3 一人の偏差の得（候補 A、全員が真実／全員が同じ嘘 a=0.5, q=0.5 の基準から）",
           "G_w = 豊かさの変化の差（主）、G_need = 真の需要の充足の差（副）。harm = 他の買い手の豊かさの変化の合計の差。",
           "正の割合・平均は seed ごとに集計してから、seed を通した平均と 95% 区間。四分位 = 真の資産（1 が最も貧しい）。"]
    # H3-4 / H3-5 / H3-6：基準が全員真実のとき
    ref_t = [r for r in rows if r["ref_a"] == 1.0 and r["ref_q"] == 0.0 and not (r["a"] == 1.0 and r["q"] == 0.0)]
    body = []
    for k, rs in group(ref_t, ["n_buyers", "a", "q", "asset_quartile"]).items():
        won = [r for r in rs if r["won_ref"] == 1]
        body.append([*(f"{x:g}" for x in k),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(won, lambda x: _share_pos(x)).values()), 2) if won else "nan",
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_need"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["harm_others"] for r in x]))).values()), 4)])
    out.append("### H3-4：全員が真実のとき、嘘に切り替えた一人の得（基準＝全員が真実）\n\n" +
               table(["n", "a", "q", "資産四分位", "G_w 平均", "G_w>0 の割合", "(基準で受け取る人の中で)G_w>0 の割合", "G_need 平均", "harm 平均"], body))
    # H3-5：需要度の群別（q=1, a=1）
    body = []
    sel = [r for r in ref_t if r["a"] == 1.0 and r["q"] == 1.0]
    for n, rs in group(sel, ["n_buyers"]).items():
        for name, f in (("下位 1/4 (d<%.2f)" % D_LOW, lambda r: r["d"] < D_LOW),
                        ("中間", lambda r: D_LOW <= r["d"] <= D_HIGH),
                        ("上位 1/4 (d>%.2f)" % D_HIGH, lambda r: r["d"] > D_HIGH)):
            g = [r for r in rs if f(r)]
            if not g:
                continue
            flip = [r for r in g if r["won_ref"] == 0]
            body.append([f"{n[0]:g}", name, len(g),
                         fmt(ci(per_seed(g, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                         fmt(ci(per_seed(g, lambda x: float(np.mean([r["G_need"] for r in x]))).values()), 4),
                         fmt(ci(per_seed(g, lambda x: _share_pos(x, "G_need")).values()), 2),
                         len(flip), fmt(ci(per_seed(flip, lambda x: float(np.mean([r["won_dev"] for r in x]))).values()), 2) if flip else "-",
                         fmt(ci(per_seed(g, lambda x: float(np.mean([r["price_dev"] - r["price_ref"] for r in x if r["won_ref"] and r["won_dev"]] or [np.nan]))).values()), 4)])
    out.append("### H3-5：需要度を最大に申告（q=1, a=1）したときの得（基準＝全員が真実）\n\n" +
               table(["n", "真の需要度の群", "行数", "G_w 平均", "G_need 平均", "G_need>0 の割合", "基準で受け取れない人の数", "その人が受け取れた割合", "(受け取り続ける人の)価格の変化"], body))
    # H3-6：基準が全員同じ嘘
    ref_l = [r for r in rows if r["ref_a"] == 0.5 and r["ref_q"] == 0.5 and not (r["a"] == 0.5 and r["q"] == 0.5)]
    body = []
    for k, rs in group(ref_l, ["n_buyers", "a", "q"]).items():
        body.append([*(f"{x:g}" for x in k), len(rs),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x, "G_need")).values()), 2)])
    out.append("### H3-6：全員が同じ嘘（a=0.5, q=0.5）のとき、一人が別の申告に切り替えた得（真実に戻る＝a=1, q=0）\n"
               "判定：真実に戻って G_w>0 の買い手が 10% を超えたら「均衡のように安定する」という予想が外れ。\n\n" +
               table(["n", "a", "q", "行数", "G_w 平均", "G_w>0 の割合", "G_need>0 の割合"], body))
    # H3-8：最良の嘘と、罰が払える力に収まるか（基準が全員真実）
    body = []
    best = {}
    for r in ref_t:
        key = (r["n_buyers"], r["seed"], r["focal"])
        if key not in best or r["G_w"] > best[key]["G_w"]:
            best[key] = r
    for k, rs in group(list(best.values()), ["n_buyers", "asset_quartile"]).items():
        pos = [r for r in rs if r["G_w"] > 1e-12]
        body.append([*(f"{x:g}" for x in k), len(rs),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(pos, lambda x: float(np.mean([(r["G_w"] * 3) > r["cap"] for r in x]))).values()), 2) if pos else "nan",
                     fmt(ci(per_seed(pos, lambda x: float(np.mean([(r["G_w"] * 3) > r["A"] for r in x]))).values()), 2) if pos else "nan",
                     fmt(ci(per_seed(pos, lambda x: float(np.mean([(r["G_w"] * 3) / r["A"] for r in x]))).values()), 3) if pos else "nan"])
    out.append("### H3-8：買い手ごとの最良の嘘（格子の中で G_w が最大）と、監査確率 π=0.25 の損益分岐の罰 F* = 3·G_w（基準＝全員が真実）\n"
               "F* が払える上限 κA を超える割合＝担保・罰金が効かない割合（得が正の人の中で）。判定：最も貧しい 1/4 と最も豊かな 1/4 で、その割合の差が 0.1 以内なら予想が外れ。\n\n" +
               table(["n", "資産四分位", "行数", "最良の嘘で G_w>0 の割合", "最良の G_w 平均", "F*>κA の割合", "F*>A の割合", "F*/A の平均"], body))
    nt = sum(1 for r in rows if str(r["status_ref"]).startswith("timeout") or str(r["status_dev"]).startswith("timeout"))
    nt6 = sum(1 for r in ref_l if str(r["status_ref"]).startswith("timeout") or str(r["status_dev"]).startswith("timeout"))
    back = [r for r in ref_l if r["a"] == 1.0 and r["q"] == 0.0]
    back_ok = [r for r in back if not (str(r["status_ref"]).startswith("timeout") or str(r["status_dev"]).startswith("timeout"))]
    out.append(f"MILP の状態：時間切れ（`timeout_feasible`。最適とは限らない解）の行 = {nt} / {len(rows)}（うち H3-6 の表 {nt6} / {len(ref_l)}）。"
               f"H3-6 の「真実に戻る」(a=1, q=0) の G_w>0 の割合：全行 {fmt(ci(per_seed(back, lambda x: _share_pos(x)).values()), 3)}、"
               f"時間切れの行を除く {fmt(ci(per_seed(back_ok, lambda x: _share_pos(x)).values()), 3)}（seed が丸ごと除かれると seed 数が減る）。")
    return "\n\n".join(out)


# ---- X4：3つの候補 ----

def s_x4levels(rows: list[dict]) -> str:
    out = ["## X4 水準：3つの候補・先着順・上限（全員が真実のとき。H3-7 の貧富の差の順序）",
           "A = 宣言させる形、B = 粗い区分だけ（需要度はラベル+行動から）、C = 偽の通貨の予算（価格は費用一律。**入札が入る比較の相手で、目指す形ではない**）、truth = 真の値で配る上限。"]
    body = []
    for k, rs in group(rows, ["n_buyers", "rho"]).items():
        for m in ("truth", "A", "B", "C", "market_fcfs"):
            g = [r for r in rs if r["mechanism"] == m]
            body.append([*(f"{x:g}" for x in k), m, fmt(mean_metric(g, "need_met_share")), fmt(mean_metric(g, "gini_after")),
                         fmt(mean_metric(g, "gini_ok"), 2), fmt(mean_metric(g, "agreement"), 2),
                         fmt(mean_metric(g, "trade_rate_q1"), 2), fmt(mean_metric(g, "trade_rate_q4"), 2),
                         fmt(mean_metric(g, "price_cost_q1"), 2), fmt(mean_metric(g, "price_cost_q4"), 2)])
    out.append(table(["n", "ρ", "仕組み", "need_met", "gini_after", "gini_ok", "agree", "貧しい1/4の成立率", "豊かな1/4の成立率",
                      "貧しい1/4の価格/費用", "豊かな1/4の価格/費用"], body))
    return "\n\n".join(out)


def s_x4(rows: list[dict]) -> str:
    out = ["## X4 偏差：3つの候補の最大の得（全員が真実から。H3-7）",
           "嘘の格子：A は a×q、B は a だけ（区分を跨ぐ嘘だけ効く）、C は q だけ。買い手ごとに格子の中の最大の G_w（基準に戻る嘘を含むので 0 以上）。",
           "判定：B の最大の得の区間が A の最大の得の区間を超えたら H3-7 が外れ。"]
    body = []
    bestd = {}
    for r in rows:
        key = (r["n_buyers"], r["candidate"], r["seed"], r["focal"])
        if key not in bestd or r["G_w"] > bestd[key]["G_w"]:
            bestd[key] = r
    for k, rs in group(list(bestd.values()), ["n_buyers", "candidate", "asset_quartile"]).items():
        pos = [r for r in rs if r["G_w"] > 1e-12]
        body.append([*(f"{x:g}" if not isinstance(x, str) else x for x in k), len(rs),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_need"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["harm_others"] for r in x]))).values()), 4)])
    out.append(table(["n", "候補", "資産四分位", "行数", "最良の嘘で G_w>0 の割合", "最良の G_w 平均", "そのときの G_need 平均", "harm 平均"], body))
    # 候補ごとの全体
    body = []
    for k, rs in group(list(bestd.values()), ["n_buyers", "candidate"]).items():
        body.append([*(f"{x:g}" if not isinstance(x, str) else x for x in k),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: float(np.max([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2)])
    out.append("全体（資産四分位をまとめた）\n\n" + table(["n", "候補", "最良の G_w の平均", "最良の G_w の最大(seed 内)", "G_w>0 の割合"], body))
    # 候補 C：価格が費用一律で、品を費用で数える豊かさの変化 w = c − p は常に 0（構造的）。真の需要の充足で見る
    body = []
    cs = [r for r in rows if r["candidate"] == "C" and r["q"] > 0]
    for k, rs in group(cs, ["n_buyers", "q"]).items():
        flip = [r for r in rs if r["won_ref"] == 0]
        body.append([*(f"{x:g}" for x in k), len(rs),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_need"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x, "G_need")).values()), 2),
                     len(flip), fmt(ci(per_seed(flip, lambda x: float(np.mean([r["won_dev"] for r in x]))).values()), 2) if flip else "-"])
    out.append("### 候補 C（豊かさの変化 G_w は構造的に常に 0。真の需要の充足 G_need で見る。事後に気づいた物差しの限界）\n\n" +
               table(["n", "q", "行数", "G_need 平均", "G_need>0 の割合", "基準で受け取れない人の数", "その人が受け取れた割合"], body))
    out.append(f"MILP の状態：時間切れの行 = {sum(1 for r in rows if str(r['status_ref']).startswith('timeout') or str(r['status_dev']).startswith('timeout'))} / {len(rows)}")
    return "\n\n".join(out)


def s_x5(rows: list[dict]) -> str:
    out = ["## X5 行動のずらし（推し量りの需要度を本人が動かす。H3-9）",
           "I = 需要度はラベル+行動から推し量り資産は真実で申告、B = 区分だけ。δ = 行動の指標を動かした量（費用 0 として上限を測る）。"]
    body = []
    for k, rs in group([r for r in rows if r["delta"] > 0], ["n_buyers", "candidate", "delta"]).items():
        body.append([*(f"{x:g}" if not isinstance(x, str) else x for x in k), len(rs),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_need"] for r in x]))).values()), 4),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(rs, lambda x: _share_pos(x, "G_need")).values()), 2)])
    out.append(table(["n", "形", "δ", "行数", "G_w 平均", "G_need 平均", "G_w>0 の割合", "G_need>0 の割合"], body))
    return "\n\n".join(out)


def s_x4post(rows: list[dict]) -> str:
    out = ["## X4 事後の追加（結果を見た後）：B_low = 区分の代表値を下限にした B",
           "B（中央値）で、受け取った人の約 2 割の価格が真の払える上限を超えた（x4levels）ため。偏差は n=60・ρ=0 だけ（n=180 は終わらず中止）。"]
    body = []
    for k, rs in group([r for r in rows if r["kind"] == "level"], ["n_buyers", "rho"]).items():
        body.append([*(f"{x:g}" for x in k), fmt(mean_metric(rs, "need_met_share")), fmt(mean_metric(rs, "gini_after")),
                     fmt(mean_metric(rs, "gini_ok"), 2), fmt(mean_metric(rs, "agreement"), 2), fmt(mean_metric(rs, "cap_exceed_share")),
                     fmt(mean_metric(rs, "price_cost_q1"), 2), fmt(mean_metric(rs, "price_cost_q4"), 2)])
    out.append(table(["n", "ρ", "need_met", "gini_after", "gini_ok", "agree", "cap_exceed", "貧しい1/4の価格/費用", "豊かな1/4の価格/費用"], body))
    best = {}
    for r in [r for r in rows if r["kind"] == "dev"]:
        k = (r["n_buyers"], r["seed"], r["focal"])
        if k not in best or r["G_w"] > best[k]["G_w"]:
            best[k] = r
    body = []
    for k, rs in group(list(best.values()), ["n_buyers", "asset_quartile"]).items():
        body.append([*(f"{x:g}" for x in k), len(rs), fmt(ci(per_seed(rs, lambda x: _share_pos(x)).values()), 2),
                     fmt(ci(per_seed(rs, lambda x: float(np.mean([r["G_w"] for r in x]))).values()), 4)])
    out.append(table(["n", "資産四分位", "行数", "最良の嘘で G_w>0 の割合", "最良の G_w 平均"], body))
    return "\n\n".join(out)


SECTIONS = [("x1", s_x1), ("x2", s_x2), ("x3", s_x3), ("x4levels", s_x4levels), ("x4", s_x4), ("x4post", s_x4post), ("x5", s_x5)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, type=Path)
    args = ap.parse_args(argv)
    parts = ["# E-main 結果の表（自動生成。`python -m sim.need_decl_summarize --dir <このディレクトリ>`）",
             "すべて seed を単位に集計し、平均 [95% 区間]。**私の模型の中での結果**で、現実の性質ではない。解釈は plan.md の E-5 以降に書く。"]
    commits = set()
    for name, fn in SECTIONS:
        p = args.dir / f"{name}.csv"
        if not p.exists():
            parts.append(f"## {name}\n\n（{p.name} が無い）")
            continue
        rows = load(p)
        commits |= {str(r.get("commit")) for r in rows}
        parts.append(fn(rows))
    parts.append("コミット：" + "、".join(sorted(commits)))
    (args.dir / "summary-tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
