"""道具A の結果表を作る。使い方：python -m sim.liars.run_peerpred --out <dir>
出力：<dir>/A_rules.csv（τ 規則の表）、<dir>/A_rbts.csv（RBTS）、<dir>/A_summary.md（読みやすい表）。乱数なし。"""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

from sim.liars.peerpred import (Prior, analyze, rbts_analyze, rule_agreement, rule_basic_brier,
                                rule_collusion_safe, rule_min_cost)

PRIORS = {
    "対称(良0.5,a=0.8,b=0.2)": Prior(0.5, 0.8, 0.2),
    "非対称(良0.7,a=0.85,b=0.25)": Prior(0.7, 0.85, 0.25),
    "R5の例(良0.7,a=0.8,b=0.1)": Prior(0.7, 0.8, 0.1),
}
NS = (3, 4, 5, 8)


def rules_for(prior: Prior, N: int) -> dict:
    return {
        "A一致報酬": rule_agreement(N),
        "B最小費用(R60 LP3.1)": rule_min_cost(prior, N),
        "C共謀対策LP(R60 §4.1.1)": rule_collusion_safe(prior, N),
        "E基本ブライアー(R4)": rule_basic_brier(prior, N),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for pname, prior in PRIORS.items():
        for N in NS:
            for rname, tau in rules_for(prior, N).items():
                if tau is None:
                    rows.append(dict(prior=pname, N=N, rule=rname, feasible=False))
                    continue
                a = analyze(tau, prior, N)
                gains = {k: v - a["u_truth_free"] for k, v in a["coalition"].items()}
                (best_k, best_gain) = max(gains.items(), key=lambda kv: kv[1])
                rows.append(dict(
                    prior=pname, N=N, rule=rname, feasible=True,
                    u_truth=round(a["u_truth"], 4), equilibria="/".join(a["equilibria"]),
                    truth_is_eq=a["truth_is_eq"], lie_equilibria="/".join(a["lie_equilibria"]) or "なし",
                    lie_eq_beats_truth="/".join(a["lie_eq_beats_truth"]) or "なし",
                    lie_profile_beats_truth="/".join(a["lie_profile_beats_truth"]) or "なし",
                    best_coalition=f"{best_k[0]}×{best_k[1]}人", best_coalition_gain=round(best_gain, 4),
                    effort_threshold=round(a["effort_threshold"], 4),
                    effort_threshold_rel=round(a["effort_threshold"] / a["u_truth_free"], 3) if a["u_truth_free"] > 0 else float("nan"),
                ))
    keys = sorted({k for r in rows for k in r}, key=lambda k: ["prior", "N", "rule", "feasible"].index(k) if k in ["prior", "N", "rule", "feasible"] else 99)
    with open(out / "A_rules.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    rb = []
    for pname, prior in PRIORS.items():
        for sname, v in rbts_analyze(prior).items():
            rb.append(dict(prior=pname, strategy=sname, u=round(v["u"], 4), best_deviation=round(v["best_deviation"], 4),
                           is_equilibrium=bool(v["is_equilibrium"])))
    with open(out / "A_rbts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rb[0]))
        w.writeheader()
        w.writerows(rb)

    h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    md = [f"# 道具A の結果（コミット {h}、`python -m sim.liars.run_peerpred --out {out}`、乱数なし）", ""]
    md.append("## τ 規則（N 人、他の人のうち 1 を報告した人数 n に依る支払い）")
    md.append("| 事前 | N | 規則 | 実行可能 | 真実の期待支払い | 対称な純粋均衡 | 真実は均衡か | 嘘の均衡 | 嘘の均衡が真実より高い | 均衡でなくても真実より高い嘘の組 | 最も得な共謀 | その利得 | 努力の費用の境目 e*（真実の期待支払い比） |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r["feasible"]:
            md.append(f"| {r['prior']} | {r['N']} | {r['rule']} | **解なし** | | | | | | | | | |")
        else:
            md.append(f"| {r['prior']} | {r['N']} | {r['rule']} | はい | {r['u_truth']} | {r['equilibria']} | {r['truth_is_eq']} | {r['lie_equilibria']} | {r['lie_eq_beats_truth']} | {r['lie_profile_beats_truth']} | {r['best_coalition']} | {r['best_coalition_gain']} | {r['effort_threshold']}（{r['effort_threshold_rel']}） |")
    md.append("")
    md.append("## RBTS（R5、n=3）。均衡かは、(情報報告, 予測報告) を格子 0.05 刻みで全部試した一方的な外れで判定")
    md.append("| 事前 | 戦略（全員が同じ） | 期待支払い | 最良の一方的な外れの期待支払い | 均衡か |")
    md.append("|---|---|---|---|---|")
    for r in rb:
        md.append(f"| {r['prior']} | {r['strategy']} | {r['u']} | {r['best_deviation']} | {r['is_equilibrium']} |")
    (out / "A_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
