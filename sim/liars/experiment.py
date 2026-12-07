"""道具B の実験ランナー。使い方：python -m sim.liars.experiment --exp e1 --seeds 20 --out <csv>

e1：対策32通り（ステーク×作り直し費用×PP×エスクロー×上限）× 嘘つきの割合 × 逃げ型の割合。n_fake=0。
e2：偽アカウント（水増し）。n_fake と κ と手数料を振る（最良応答の n_fake を後で選ぶ）。
e3：感度（ステーク額、κ、上限の伸び）。
e4：内訳（嘘をつくか × 共犯の免除の対照）。e5a：PP の強さの感度。e5b：完全な検証（オラクル）での対策の効き。
結果の CSV には、コード版（git の HEAD）と未コミットの変更の有無を付ける。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import subprocess
from dataclasses import asdict, fields
from multiprocessing import Pool
from pathlib import Path

from sim.liars.market import Config, run

PHIS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
S_ON, KAPPA_ON = 3.0, 3.0


def defense_grid():
    for stake, kap, pp, esc, cap in itertools.product((0.0, S_ON), (0.0, KAPPA_ON), (False, True), (False, True), (False, True)):
        yield dict(stake=stake, kappa=kap, pp=pp, escrow=esc, cap=cap)


def configs(exp: str) -> list[dict]:
    out = []
    if exp == "e1":
        for d in defense_grid():
            out.append(dict(d, phi=0.0, naive_share=0.5))  # 嘘つきなしの基準（取引量の比に使う）
            for phi, ns in itertools.product(PHIS[1:], (0.0, 0.5, 1.0)):
                out.append(dict(d, phi=phi, naive_share=ns))
    elif exp == "e2":
        base = [dict(pp=True, cap=True, escrow=True), dict(pp=True, cap=True), dict(pp=False, cap=True), dict(pp=True), dict()]
        for b in base:
            for kap, nf, fee in itertools.product((0.0, 1.0, 3.0, 10.0, math.inf), (0, 1, 2, 4, 8, 16), (0.0, 0.05)):
                for stake in (0.0, S_ON):
                    out.append(dict(b, stake=stake, kappa=kap, n_fake=nf, fee_w=fee, phi=0.2, naive_share=0.0))
    elif exp == "e3":
        for stake, kap, growth in itertools.product((0.0, 1.0, 3.0, 10.0), (0.0, 1.0, 3.0, 10.0, math.inf), (0.25, 0.5, 1.0)):
            out.append(dict(stake=stake, kappa=kap, cap_growth=growth, pp=True, escrow=True, cap=True, phi=0.2, naive_share=0.5))
    elif exp == "e4":   # 内訳：嘘をつくか（buyer_lies）× 共犯の免除（accomplice_immunity）
        for d in defense_grid():
            for ns, (lies, imm) in itertools.product((0.0, 0.5, 1.0), ((False, True), (True, False), (False, False))):
                out.append(dict(d, phi=0.2, naive_share=ns, buyer_lies=lies, accomplice_immunity=imm))
    elif exp == "e5a":  # PP の強さの感度
        base = [dict(pp=True), dict(pp=True, escrow=True), dict(pp=True, escrow=True, stake=S_ON, cap=True)]
        for b, w0, eta, ban, phi in itertools.product(base, (0.2, 0.4, 0.7, 0.9), (0.1, 0.3), (1, 2, 4), (0.1, 0.2, 0.4)):
            out.append(dict(b, w0=w0, eta=eta, ban_after=ban, phi=phi, naive_share=0.5))
    elif exp == "e5b":  # 完全な検証（オラクル）を参照にした、残りの対策の効き
        for d in defense_grid():
            out.append(dict(d, phi=0.0, naive_share=0.5, oracle=True))
            for phi, ns in itertools.product(PHIS[1:], (0.0, 0.5, 1.0)):
                out.append(dict(d, phi=phi, naive_share=ns, oracle=True))
    else:
        raise SystemExit(f"未知の実験: {exp}")
    return out


def _job(args):
    cfg_kwargs, seed = args
    cfg = Config(**cfg_kwargs)
    return {**asdict(cfg), "seed": seed, **run(cfg, seed)}  # 指定しなかった項目（既定値）も全部記録する


def git_state() -> tuple[str, bool]:
    h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "sim", "tests"], capture_output=True, text=True).stdout.strip())
    return h, dirty


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(c, s) for c in configs(a.exp) for s in range(a.seeds)]
    h, dirty = git_state()
    with Pool(a.procs) as pool:
        rows = list(pool.imap(_job, jobs, chunksize=16))
    fieldnames = list(rows[0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames + ["git_head", "git_dirty"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "git_head": h, "git_dirty": dirty})
    print(f"{a.exp}: {len(rows)} 行 → {a.out}（コード {h[:7]}{' +未コミットの変更' if dirty else ''}）")


if __name__ == "__main__":
    main()
