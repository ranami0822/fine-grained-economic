"""道具B の結果（CSV）から、判定表を作る。使い方：python -m sim.liars.summarize --dir research/stage2-liars/results/B-market

判定（同じ seed の中の差を seed で平均し、95% 信頼区間（t 分布）で見る）：
  嘘つき売り手の優位 adv_s = 嘘つき売り手の平均利得 − 正直な売り手の平均利得
  嘘つき買い手の優位 adv_b = 嘘つき買い手の平均利得 − 正直な買い手の平均利得
  ◎効く      ：adv_s と adv_b の信頼区間の上端がどちらも 0 以下
  ×得をする  ：どちらかの信頼区間の下端が 0 を超える
  △判定できず：それ以外
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

DEF_KEYS = ("stake", "kappa", "pp", "escrow", "cap")


def load(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if v in ("True", "False"):
                    out[k] = v == "True"
                else:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
            rows.append(out)
    return rows


def ci(x: np.ndarray) -> tuple[float, float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan")
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return float(m), float(m - h), float(m + h)


def verdict(adv_s, adv_b) -> str:
    (ms, ls, us), (mb, lb, ub) = ci(adv_s), ci(adv_b)
    if any(math.isnan(v) for v in (ls, us, lb, ub)):
        return "?"
    if ls > 0 or lb > 0:
        return "×"
    if us <= 0 and ub <= 0:
        return "◎"
    return "△"


def combo_name(r) -> str:
    parts = []
    if r["stake"] > 0:
        parts.append("ステーク")
    if r["kappa"] > 0:
        parts.append("作り直し費用" if math.isfinite(r["kappa"]) else "1人1アカウント")
    if r["pp"]:
        parts.append("PP")
    if r["escrow"]:
        parts.append("エスクロー")
    if r["cap"]:
        parts.append("上限")
    return "＋".join(parts) or "対策なし"


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def e1_tables(rows, prefix="E1") -> list[str]:
    md = []
    base_units = {}
    for r in rows:
        if r["phi"] == 0.0:
            base_units.setdefault(tuple(r[k] for k in DEF_KEYS), []).append(r["units"])
    phis = sorted({r["phi"] for r in rows if r["phi"] > 0})
    for ns, label in ((0.5, "既定：素朴型と逃げ型が半々"), (0.0, "嘘つき売り手がすべて逃げ型（信用を貯めてから大口で騙す）"), (1.0, "嘘つき売り手がすべて素朴型（毎回騙す）")):
        sub = [r for r in rows if r["phi"] > 0 and r["naive_share"] == ns]
        g = group(sub, DEF_KEYS + ("phi",))
        combos = sorted({k[:5] for k in g}, key=lambda c: (sum(bool(x) for x in c), c))
        md += [f"\n### {prefix}：{label}（naive_share={ns}）", "セルは「判定 売り手側/買い手側の優位の平均（取引量の比）」。判定は ◎効く ×得をする △判定できず（定義は冒頭）。",
               "", "| 対策 | " + " | ".join(f"φ={p:g}" for p in phis) + " |", "|---|" + "---|" * len(phis)]
        eff_count = {p: 0 for p in phis}
        side = {"s": {p: 0 for p in phis}, "b": {p: 0 for p in phis}}
        for c in combos:
            cells = []
            for p in phis:
                rs = g.get(c + (p,), [])
                if not rs:
                    cells.append("")
                    continue
                adv_s = np.array([r["seller_liar"] - r["seller_honest"] for r in rs])
                adv_b = np.array([r["buyer_liar"] - r["buyer_honest"] for r in rs])
                v = verdict(adv_s, adv_b)
                eff_count[p] += v == "◎"
                side["s"][p] += (ci(adv_s)[2] <= 0) and v != "◎"
                side["b"][p] += (ci(adv_b)[2] <= 0) and v != "◎"
                vol = np.mean([r["units"] for r in rs]) / np.mean(base_units[c])
                cells.append(f"{v} {np.nanmean(adv_s):+.1f}/{np.nanmean(adv_b):+.1f}（{vol:.2f}）")
            md.append(f"| {combo_name(dict(zip(DEF_KEYS, c)))} | " + " | ".join(cells) + " |")
        md.append("| **◎の数（32通り中）** | " + " | ".join(str(eff_count[p]) for p in phis) + " |")
        md.append("| 売り手側だけ「効く」の数（買い手側は効かない） | " + " | ".join(str(side["s"][p]) for p in phis) + " |")
        md.append("| 買い手側だけ「効く」の数（売り手側は効かない） | " + " | ".join(str(side["b"][p]) for p in phis) + " |")
    return md


def e2_tables(rows) -> list[str]:
    md = ["\n### E2：偽アカウント（水増し）。嘘つき売り手の最良応答の n_fake（φ=0.2、嘘つき売り手はすべて逃げ型）",
          "各行は、その設定で嘘つき売り手の平均利得を最大にする n_fake。選択は偶数の seed、「n_fake=0 との差」の区間は奇数の seed で出す（同じデータで選んで検定する偏りを避けるため）。表の利得は全 seed の平均。差が正なら、偽アカウントを作る方が得。",
          "", "| 基本の対策 | ステーク | κ | 手数料 | 最良の n_fake | 利得（最良） | 利得（n_fake=0） | 差の95%CI | 優位 adv_s（最良） |", "|---|---|---|---|---|---|---|---|---|"]
    g = group(rows, ("pp", "cap", "escrow", "stake", "kappa", "fee_w"))
    for k in sorted(g, key=lambda k: (-int(k[0]) - int(k[1]) - int(k[2]), k[3], k[4], k[5])):
        rs = g[k]
        by_nf = defaultdict(list)
        for r in rs:
            by_nf[r["n_fake"]].append(r)
        # 選択バイアスを避ける：最良の n_fake は偶数の seed で選び、n_fake=0 との差の区間は奇数の seed で出す
        means = {nf: np.nanmean([r["seller_liar"] for r in v if r["seed"] % 2 == 0]) for nf, v in by_nf.items()}
        best = max(means, key=means.get)
        seeds = {r["seed"]: r for r in by_nf[best] if r["seed"] % 2 == 1}
        diff = np.array([seeds[r["seed"]]["seller_liar"] - r["seller_liar"] for r in by_nf[0] if r["seed"] % 2 == 1])
        m, lo, hi = ci(diff)
        means = {nf: np.nanmean([r["seller_liar"] for r in v]) for nf, v in by_nf.items()}   # 表示は全 seed の平均
        adv = np.array([r["seller_liar"] - r["seller_honest"] for r in by_nf[best]])
        base = f"PP={'有' if k[0] else '無'}・上限={'有' if k[1] else '無'}・エスクロー={'有' if k[2] else '無'}"
        md.append(f"| {base} | {k[3]:g} | {'∞' if not math.isfinite(k[4]) else format(k[4], 'g')} | {k[5]:g} | {int(best)} | {means[best]:.1f} | {means[0]:.1f} | [{lo:+.1f}, {hi:+.1f}] | {np.nanmean(adv):+.1f} |")
    return md


def e3_tables(rows) -> list[str]:
    md = ["\n### E3：感度（PP＋エスクロー＋上限、φ=0.2、naive_share=0.5）。セルは「判定 adv_s/adv_b」"]
    for growth in sorted({r["cap_growth"] for r in rows}):
        sub = [r for r in rows if r["cap_growth"] == growth]
        g = group(sub, ("stake", "kappa"))
        stakes = sorted({k[0] for k in g})
        kappas = sorted({k[1] for k in g})
        md += [f"\n上限の伸び cap_growth={growth:g}", "", "| ステーク＼κ | " + " | ".join('∞' if not math.isfinite(k) else f"{k:g}" for k in kappas) + " |", "|---|" + "---|" * len(kappas)]
        for s in stakes:
            cells = []
            for kap in kappas:
                rs = g[(s, kap)]
                adv_s = np.array([r["seller_liar"] - r["seller_honest"] for r in rs])
                adv_b = np.array([r["buyer_liar"] - r["buyer_honest"] for r in rs])
                cells.append(f"{verdict(adv_s, adv_b)} {np.nanmean(adv_s):+.1f}/{np.nanmean(adv_b):+.1f}")
            md.append(f"| {s:g} | " + " | ".join(cells) + " |")
    return md


def e4_tables(e1, e4) -> list[str]:
    md = ["\n### E4：内訳（φ=0.2）。嘘をつくか × 共犯の免除（嘘つき売り手が嘘つき買い手を騙さない）",
          "各セルは adv_s/adv_b（嘘つき−正直の平均利得差）。「両方」はE1（どちらも有り）。「嘘のみ」は共犯の免除を外した対照、「免除のみ」は嘘をつかせない対照、"
          "「どちらも無し」は嘘つき買い手が正直な買い手と同じ振る舞いをする対照（adv_b はほぼ0になるはず）。", "",
          "| 対策 | 売り手の型 | 両方（E1） | 嘘のみ | 免除のみ | どちらも無し |", "|---|---|---|---|---|---|"]
    k1 = group([r for r in e1 if r["phi"] == 0.2], DEF_KEYS + ("naive_share",))
    k4 = group(e4, DEF_KEYS + ("naive_share", "buyer_lies", "accomplice_immunity"))
    def cell(rs):
        return f"{np.nanmean([r['seller_liar'] - r['seller_honest'] for r in rs]):+.1f}/{np.nanmean([r['buyer_liar'] - r['buyer_honest'] for r in rs]):+.1f}"
    for k in sorted(k1, key=lambda k: (sum(bool(x) for x in k[:5]), k)):
        typ = {0.0: "逃げ型", 0.5: "半々", 1.0: "素朴型"}[k[5]]
        c = [cell(k1[k])] + [cell(k4[k + v]) if (k + v) in k4 else "" for v in ((True, False), (False, True), (False, False))]
        md.append(f"| {combo_name(dict(zip(DEF_KEYS, k[:5])))} | {typ} | " + " | ".join(c) + " |")
    return md


def e5a_tables(rows) -> list[str]:
    md = ["\n### E5a：PP の強さの感度（naive_share=0.5）。セルは「判定 adv_s/adv_b（取引量は省略）」",
          "w0：買い手の信用度の初期値、η：信用度の学習率、ban：申立てが何回認められたらアカウントを禁止するか。", ""]
    g = group(rows, ("pp", "escrow", "stake", "cap", "phi", "w0", "eta", "ban_after"))
    bases = sorted({k[:4] for k in g}, key=lambda c: (sum(bool(x) for x in c), c))
    for b in bases:
        name = combo_name(dict(stake=b[2], kappa=0.0, pp=b[0], escrow=b[1], cap=b[3]))
        md += [f"\n{name}", "", "| φ | w0 | η | ban=1 | ban=2 | ban=4 |", "|---|---|---|---|---|---|"]
        for phi in sorted({k[4] for k in g}):
            for w0 in sorted({k[5] for k in g}):
                for eta in sorted({k[6] for k in g}):
                    cells = []
                    for ban in (1, 2, 4):
                        rs = g.get(b + (phi, w0, eta, float(ban)), [])
                        if not rs:
                            cells.append("")
                            continue
                        adv_s = np.array([r["seller_liar"] - r["seller_honest"] for r in rs])
                        adv_b = np.array([r["buyer_liar"] - r["buyer_honest"] for r in rs])
                        cells.append(f"{verdict(adv_s, adv_b)} {np.nanmean(adv_s):+.1f}/{np.nanmean(adv_b):+.1f}")
                    md.append(f"| {phi:g} | {w0:g} | {eta:g} | " + " | ".join(cells) + " |")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = Path(ap.parse_args().dir)
    out = ["# 道具B の結果の要約（自動生成。`python -m sim.liars.summarize --dir " + str(d) + "`）"]
    heads = {p.name: load(p) for p in sorted(d.glob("e*.csv"))}
    for name, rows in heads.items():
        out.append(f"- {name}：{len(rows)} 行、コード {rows[0]['git_head'][:7]}（未コミットの変更：{rows[0]['git_dirty']}）、seed {int(min(r['seed'] for r in rows))}〜{int(max(r['seed'] for r in rows))}")
    if "e1.csv" in heads:
        out += e1_tables(heads["e1.csv"])
    if "e2.csv" in heads:
        out += e2_tables(heads["e2.csv"])
    if "e3.csv" in heads:
        out += e3_tables(heads["e3.csv"])
    if "e4.csv" in heads and "e1.csv" in heads:
        out += e4_tables(heads["e1.csv"], heads["e4.csv"])
    if "e5a.csv" in heads:
        out += e5a_tables(heads["e5a.csv"])
    if "e5b.csv" in heads:
        out += e1_tables(heads["e5b.csv"], prefix="E5b（完全な検証＝オラクル）")
    (d / "summary-tables.md").write_text("\n".join(out) + "\n")
    print(f"→ {d / 'summary-tables.md'}（{len(out)} 行）")


if __name__ == "__main__":
    main()
