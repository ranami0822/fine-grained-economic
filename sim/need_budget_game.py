"""需要の予算（レーダーチャート型の申告）の小さい場合の厳密な解析。設計：research/stage2-liars/need-budget-design.md、
仕様と仮説：plan.md の H（H-1・H-2）。

買い手 n 人、品の種類 K、各種類の品は 1 個、合い具合 f=1。各種類の品は、その種類の申告が最大の買い手へ。価格は入れない。
真の需要 d_ik ~ U(0,1)。効用は真の需要の充足 Σ_k d_ik·[i が k を受け取る]。
- 予算なし：d̂_ik ∈ [0,1] を自由に。真実は d̂ = d。
- 予算あり：Σ_k d̂_ik = 1。真実は d̂_i = d_i / Σ_k d_ik。
一人の偏差（他は真実）の最大の得は、取りたい種類の集合 S を全部調べて厳密に求める：各 k∈S で他の人の最大の申告 m_k を
上回ればよく、予算なしでは常にでき、予算ありでは Σ_{k∈S} m_k < 1 のときだけできる。
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from sim.experiment import commit_hash
from sim.need_decl import write_csv

ETA = 1e-9  # 偏差の申告で m_k を上回る幅


def allocate(dhat: np.ndarray) -> np.ndarray:
    """種類ごとの受け取り手（申告が最大の買い手。同点は番号の小さい方。連続分布なので同点は測度 0）。"""
    return np.argmax(dhat, axis=0)


def utilities(d: np.ndarray, winners: np.ndarray) -> np.ndarray:
    n, K = d.shape
    u = np.zeros(n)
    for k in range(K):
        u[winners[k]] += d[winners[k], k]
    return u


# 予算の形：0＝予算なし、1＝一律（Σd̂=1）、2＝ルーティン（Σd̂ = 本人の真の需要の総量。plan.md H-5、理想の場合）
NONE, EQUAL, ROUTINE = 0, 1, 2


def totals(d: np.ndarray, mode: int) -> np.ndarray | None:
    if mode == NONE:
        return None
    return np.ones(d.shape[0]) if mode == EQUAL else d.sum(axis=1)


def truthful(d: np.ndarray, budget: int) -> np.ndarray:
    """budget は 0/1/2（False/True も可：False=なし、True=一律）。ルーティンの真実は d そのもの（総量が一致）。"""
    return d / d.sum(axis=1, keepdims=True) if int(budget) == EQUAL else d.copy()


def deviation_declaration(m: np.ndarray, S: tuple[int, ...], budget, total: float = 1.0) -> np.ndarray:
    """S の種類を取り、S の外では勝たない申告。予算ありでは Σ = total（残りを S に均等に足す）。"""
    K = len(m)
    x = np.zeros(K)
    if not int(budget):
        x[list(S)] = 1.0
        return x
    idx = list(S)
    x[idx] = m[idx] + ETA
    x[idx] += (total - x[idx].sum()) / len(idx)
    return x


def best_deviation(d: np.ndarray, dhat: np.ndarray, i: int, budget) -> dict:
    """他の人が dhat のとき、買い手 i の最大の得（厳密）と、その偏差で他の人が失う真の需要の充足（差し引き）。"""
    n, K = d.shape
    others = np.delete(np.arange(n), i)
    m = dhat[others].max(axis=0)
    tot = totals(d, int(budget))
    B = 1.0 if tot is None else float(tot[i])
    u0 = utilities(d, allocate(dhat))
    best_v, best_S = -1.0, None
    for r in range(1, K + 1):
        for S in itertools.combinations(range(K), r):
            if int(budget) and m[list(S)].sum() + len(S) * ETA >= B:
                continue
            v = float(d[i, list(S)].sum())
            if v > best_v:
                best_v, best_S = v, S
    gain = best_v - u0[i]
    if best_S is None or gain <= 1e-12:
        return {"gain": 0.0, "harm": 0.0, "S": ()}
    dev = dhat.copy()
    dev[i] = deviation_declaration(m, best_S, budget, B)
    w1 = allocate(dev)
    assert set(np.flatnonzero(w1 == i)) == set(best_S)   # 申告どおり S だけを取る
    u1 = utilities(d, w1)
    assert abs((u1[i] - u0[i]) - gain) < 1e-9
    return {"gain": float(gain), "harm": float((u0[others] - u1[others]).sum()), "S": best_S}


def instance_rows(d: np.ndarray, n: int, K: int, inst: int) -> list[dict]:
    rows = []
    for budget in (NONE, EQUAL, ROUTINE):
        dh = truthful(d, budget)
        u = utilities(d, allocate(dh))
        devs = [best_deviation(d, dh, i, budget) for i in range(n)]
        spread = d.max(axis=1) - d.min(axis=1)
        for i, r in enumerate(devs):
            rows.append({"n": n, "K": K, "inst": inst, "budget": int(budget), "buyer": i, "u_truth": float(u[i]),
                         "honest_total": float(u.sum()), "gain": r["gain"], "harm": r["harm"], "n_take": len(r["S"]),
                         "gain_over_spread": r["gain"] / spread[i] if spread[i] > 0 else np.nan})
    return rows


def run(seed: int = 0, n_inst: int = 2000) -> list[dict]:
    rows = []
    for n in (2, 3, 5, 10):
        for K in (2, 3, 5):
            rng = np.random.default_rng([seed, n, K])
            for inst in range(n_inst):
                rows.extend(instance_rows(rng.uniform(size=(n, K)), n, K, inst))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-inst", type=int, default=2000)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summarize", action="store_true", help="--out の CSV から判定表を作り、同じ場所に summary-budget.md を書く")
    a = ap.parse_args(argv)
    if a.summarize:
        text = summarize(a.out)
        (a.out.parent / "summary-budget.md").write_text(text, encoding="utf-8")
        print(text)
        return
    c = commit_hash()
    write_csv([{**r, "seed": a.seed, "commit": c} for r in run(a.seed, a.n_inst)], a.out)




def summarize(path: Path) -> str:
    """plan.md H-2 の判定。H8-1：予算ありで得をする偏差を持つ人がいる例の割合（n=2・K=2 で 20% 以上）。
    H8-2：最大の得の平均が予算ありで予算なしの半分以下（全条件）。H8-3：他の人の損の平均が同じく半分以下。
    H8-4：正直なときの需要の充足の合計の低下が 10% 以下（全条件）。"""
    import pandas as pd
    d = pd.read_csv(path)
    rows = []
    for (n, K), g in d.groupby(["n", "K"]):
        r = {"n": n, "K": K}
        for b, lab in ((0, "なし"), (1, "あり"), (2, "ルーティン")):
            gb = g[g["budget"] == b]
            per_inst = gb.groupby("inst")
            r[f"得をする人がいる例の割合（予算{lab}）"] = float((per_inst["gain"].max() > 1e-12).mean())
            r[f"最大の得の平均（{lab}）"] = float(gb["gain"].mean())
            r[f"他の人の損の平均（{lab}）"] = float(gb["harm"].mean())
            r[f"正直な合計（{lab}）"] = float(per_inst["honest_total"].first().mean())
        r["得の比（あり/なし）"] = r["最大の得の平均（あり）"] / r["最大の得の平均（なし）"]
        r["損の比（あり/なし）"] = r["他の人の損の平均（あり）"] / r["他の人の損の平均（なし）"]
        r["正直な合計の低下"] = 1.0 - r["正直な合計（あり）"] / r["正直な合計（なし）"]
        if "最大の得の平均（ルーティン）" in r:
            r["得の比（ルーティン/なし）"] = r["最大の得の平均（ルーティン）"] / r["最大の得の平均（なし）"]
            r["損の比（ルーティン/なし）"] = r["他の人の損の平均（ルーティン）"] / r["他の人の損の平均（なし）"]
            r["正直な合計の低下（ルーティン）"] = 1.0 - r["正直な合計（ルーティン）"] / r["正直な合計（なし）"]
        gb = g[(g["budget"] == 1) & (g["gain"] > 1e-12)]
        r["得/（需要の最大−最小）の最大（あり）"] = float(gb["gain_over_spread"].max()) if len(gb) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    v1 = float(t[(t["n"] == 2) & (t["K"] == 2)]["得をする人がいる例の割合（予算あり）"].iloc[0])
    v = [f"**H8-1**：{'支持' if v1 >= 0.2 else ('外れ' if v1 < 0.05 else '判定の間（5〜20%）')}（n=2・K=2 で {v1:.3f}）",
         f"**H8-2**：{'支持' if (t['得の比（あり/なし）'] <= 0.5).all() else '外れ'}（比の最大 {t['得の比（あり/なし）'].max():.3f}）",
         f"**H8-3**：{'支持' if (t['損の比（あり/なし）'] <= 0.5).all() else '外れ'}（比の最大 {t['損の比（あり/なし）'].max():.3f}）",
         f"**H8-4**：{'支持' if (t['正直な合計の低下'] <= 0.10).all() else '外れ'}（低下の最大 {t['正直な合計の低下'].max():.3f}）"]
    if "得の比（ルーティン/なし）" in t:
        ok = (t["得の比（ルーティン/なし）"] <= 0.5).all() and (t["損の比（ルーティン/なし）"] <= 0.5).all()
        v.append(f"**H8-5**：{'支持' if ok else '外れ'}（得の比の最大 {t['得の比（ルーティン/なし）'].max():.3f}、損の比の最大 {t['損の比（ルーティン/なし）'].max():.3f}、"
                 f"正直なときの低下の最大 {t['正直な合計の低下（ルーティン）'].max():.3g}）")
    cols = list(t.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        out.append("| " + " | ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in r) + " |")
    return "# 需要の予算：小さい場合の厳密な解析（plan.md の H）\n\n" + "。".join(v) + "。\n\n" + "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
