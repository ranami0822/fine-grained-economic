"""段階2：嘘つきが得をしない条件を調べる取引市場のモデル。

設計・仮定・限界：research/stage2-liars/sim-design.md §1。お金は抽象ポイント。LLM なし。
このモデルの PP（ピア突き合わせ）は「報告者の信用度を、他の報告との一致で調整する」簡易形で、
文献のピア予測の支払い規則そのものではない。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

HONEST, NAIVE, EXIT = 0, 1, 2  # 売り手の型


@dataclass(frozen=True)
class Config:
    # 市場
    n_sellers: int = 40
    n_buyers: int = 120
    T: int = 200
    act_prob: float = 0.15
    m_sample: int = 3
    big_share: float = 0.1
    x_small: float = 1.0
    x_big: float = 10.0
    x_exit: float = 5.0
    p: float = 1.0     # 1単位の価格
    c: float = 0.6     # 正直に送る費用（1単位）
    v: float = 1.5     # 買い手の価値（1単位）
    # 嘘つき
    phi: float = 0.2
    naive_share: float = 0.5
    buyer_lies: bool = True     # False：嘘つきの買い手も本当のことを報告する（利得の内訳を分けるための対照）
    accomplice_immunity: bool = True  # True：嘘つきの売り手は嘘つきの買い手を騙さない（共犯）。False：誰でも騙す（対照）
    oracle: bool = False        # True：申立てが真のときだけ認める（完全な検証。上限の参照。PP とは排他）
    # 対策
    stake: float = 0.0
    kappa: float = 0.0          # math.inf = 1人1アカウント
    pp: bool = False
    escrow: bool = False
    cap: bool = False
    cap0: float = 1.0
    cap_growth: float = 0.5
    n_fake: int = 0             # 嘘つき売り手1人あたりの偽の買い手アカウント数
    fee_w: float = 0.05         # 水増し取引1回の手数料（代金に対する割合）
    # 評判・信用度・作り直し
    rho0: float = 0.8
    n0: float = 3.0
    window: int = 7
    eta: float = 0.1
    w0: float = 0.7
    ema0: float = 3.0
    ema_rate: float = 0.5
    rec_rate: float = 0.1
    ban_after: int = 2          # 申立てが何回認められたらアカウントを禁止するか


class Acct:
    __slots__ = ("owner", "S", "h", "sw", "tw", "n_rep", "win", "banned", "profit", "upheld")

    def __init__(self, owner: int, S: float, window: int):
        self.owner, self.S = owner, S
        self.h = 0
        self.sw = 0.0
        self.tw = 0.0
        self.n_rep = 0
        self.win: deque = deque(maxlen=window)  # (重み, 申立てか)
        self.banned = False
        self.profit = 0.0
        self.upheld = 0


def run(cfg: Config, seed: int) -> dict[str, float]:
    rng = np.random.default_rng([seed, 11])
    ns, nb = cfg.n_sellers, cfg.n_buyers
    n_liar_s, n_liar_b = round(cfg.phi * ns), round(cfg.phi * nb)
    stype = np.zeros(ns, dtype=int)
    liar_idx = rng.permutation(ns)[:n_liar_s]
    n_naive = round(cfg.naive_share * n_liar_s)
    stype[liar_idx[:n_naive]] = NAIVE
    stype[liar_idx[n_naive:]] = EXIT
    liar_b = np.zeros(nb, dtype=bool)
    liar_b[rng.permutation(nb)[:n_liar_b]] = True

    sprofit = np.zeros(ns)
    bprofit = np.zeros(nb)
    bw = [cfg.w0] * nb                       # 買い手の信用度
    acct = [Acct(j, cfg.stake, cfg.window) for j in range(ns)]
    ema = [cfg.ema0] * ns
    fakes: list[list[float]] = [[] for _ in range(ns)]  # 偽アカウントの信用度
    rec = [0.5 if (cfg.escrow or cfg.stake > 0) else 0.0, 0.5 if (cfg.escrow or cfg.stake > 0) else 0.0]
    platform = 0.0
    value_delivered = 0.0
    cost_incurred = 0.0
    stats = dict(units=0.0, hb_fraud_loss=0.0, hs_false_loss=0.0, n_accts=ns, n_hs_banned=0, n_claims_false=0,
                 n_claims_false_upheld=0, n_fraud=0, n_fraud_recovered=0, fraud_gain=0.0,
                 fraud_claim_upheld=0)

    def rho(a: Acct) -> float:
        return (a.sw + cfg.rho0 * cfg.n0) / (a.tw + cfg.n0)

    def trade_floor() -> float:
        """買い手が（小口でも）取引を避ける評判の水準。期待効用 ρ(v−p) ≥ (1−ρ)p(1−rec) から。"""
        return cfg.p * (1 - rec[0]) / ((cfg.v - cfg.p) + cfg.p * (1 - rec[0]))

    def dead(a: Acct) -> bool:
        """もう誰も取引しない口座（禁止、または評判が取引の水準を下回った）。作り直しの対象。"""
        return a.banned or (a.n_rep >= 1 and rho(a) < trade_floor())

    def report(a: Acct, claim: bool, wt: float, w_cur: float) -> float:
        """報告を記録し、PP のとき信用度の新しい値を返す。"""
        w_new = w_cur
        if cfg.pp and len(a.win) >= 2:
            tot = sum(w for w, _ in a.win)
            fr = sum(w for w, f in a.win if f)
            maj_fraud = tot > 0 and fr / tot >= 0.5
            w_new = (1 - cfg.eta) * w_cur + cfg.eta * (1.0 if claim == maj_fraud else 0.0)
        a.win.append((wt, claim))
        a.tw += wt
        a.n_rep += 1
        if not claim:
            a.sw += wt
            a.h += 1
        return w_new

    # 偽アカウントの作成（費用 κ。κ=∞ では作れない）
    if cfg.n_fake > 0 and math.isfinite(cfg.kappa):
        for j in np.flatnonzero(stype != HONEST):
            fakes[j] = [cfg.w0] * cfg.n_fake
            sprofit[j] -= cfg.kappa * cfg.n_fake
            platform += cfg.kappa * cfg.n_fake

    for _ in range(cfg.T):
        # 1. 作り直し
        for j in range(ns):
            a = acct[j]
            if dead(a):
                ema[j] = cfg.ema_rate * ema[j] + (1 - cfg.ema_rate) * a.profit
                a.profit = 0.0
                if math.isfinite(cfg.kappa) and ema[j] > cfg.kappa:
                    sprofit[j] -= cfg.kappa
                    platform += cfg.kappa
                    acct[j] = Acct(j, cfg.stake, cfg.window)
                    stats["n_accts"] += 1
        # 2. 水増し取引（偽アカウント）
        for j in range(ns):
            a = acct[j]
            if a.banned:
                continue
            for k in range(len(fakes[j])):
                fee = cfg.fee_w * cfg.p * 1.0
                sprofit[j] -= fee
                platform += fee
                fakes[j][k] = report(a, False, fakes[j][k] if cfg.pp else 1.0, fakes[j][k])
        # 3. 通常の取引
        for i in rng.permutation(nb):
            if rng.random() >= cfg.act_prob:
                continue
            cand = rng.choice(ns, size=min(cfg.m_sample, ns), replace=False)
            rhos = np.array([rho(acct[j]) if not acct[j].banned else -1.0 for j in cand])
            best = np.flatnonzero(rhos == rhos.max())
            j = int(cand[rng.choice(best)])
            a = acct[j]
            if a.banned:
                continue
            x = cfg.x_big if rng.random() < cfg.big_share else cfg.x_small
            if cfg.cap:
                x = min(x, cfg.cap0 * (1 + cfg.cap_growth * a.h))
            big = 1 if x >= cfg.x_exit else 0
            r = rho(a)
            if r * (cfg.v - cfg.p) < (1 - r) * cfg.p * (1 - rec[big]):
                continue
            pay = cfg.p * x
            accomplice = bool(liar_b[i]) and stype[j] != HONEST and cfg.accomplice_immunity
            if stype[j] == HONEST or accomplice:
                delivered = True
            elif stype[j] == NAIVE:
                delivered = False
            else:
                delivered = x < cfg.x_exit
            claim = (not delivered) if (not liar_b[i] or not cfg.buyer_lies) else (stype[j] == HONEST)
            upheld = False
            if claim:
                if cfg.oracle:
                    upheld = not delivered      # 完全な検証：真の申立てだけ認める
                else:
                    upheld = (rng.random() < bw[i]) if cfg.pp else True
            comp = 0.0
            seller_get = pay
            buyer_pay = pay
            slashed = 0.0
            if upheld:
                if cfg.escrow:
                    seller_get, buyer_pay = 0.0, 0.0
                if cfg.stake > 0:
                    # 補償は「エスクローで戻らなかった損」まで（二重払いの防止）。補償分だけ預け金が減る。
                    slashed = comp = min(a.S, 0.0 if cfg.escrow else pay)
                    a.S -= slashed
                a.upheld += 1
                if a.upheld >= cfg.ban_after:
                    a.banned = True
            if delivered:
                value_delivered += cfg.v * x
                cost_incurred += cfg.c * x
                stats["units"] += x
            s_net = seller_get - (cfg.c * x if delivered else 0.0) - slashed
            b_net = (cfg.v * x if delivered else 0.0) - buyer_pay + comp
            sprofit[j] += s_net
            a.profit += s_net
            bprofit[i] += b_net
            # 統計
            if not delivered and not liar_b[i]:
                stats["n_fraud"] += 1
                stats["fraud_gain"] += seller_get - slashed
                stats["fraud_claim_upheld"] += upheld
                recovered = (pay if (cfg.escrow and upheld) else 0.0) + comp
                stats["hb_fraud_loss"] += pay - recovered
                rec[big] = (1 - cfg.rec_rate) * rec[big] + cfg.rec_rate * min(1.0, recovered / pay)
                stats["n_fraud_recovered"] += recovered > 0
            if stype[j] == HONEST and claim and delivered:
                stats["n_claims_false"] += 1
                if upheld:
                    stats["n_claims_false_upheld"] += 1
                    stats["hs_false_loss"] += (pay - seller_get) + slashed   # 申立てが無かった場合との差
            if upheld and stype[j] == HONEST and a.banned:
                stats["n_hs_banned"] += 1
            wt = bw[i] if cfg.pp else 1.0
            bw[i] = report(a, claim, wt, bw[i])

    # 取引額の保存則：人の利得 + 運営の取り分 = 届いた価値 − かかった費用
    n_dead_end = sum(1 for a in acct if dead(a))
    # 禁止されていないのに評判が買い手の取引水準を下回る口座（dead() の定義に依らない検査用の数）
    n_unusable = sum(1 for a in acct if not a.banned and rho(a) < trade_floor())
    resid = sprofit.sum() + bprofit.sum() + platform - (value_delivered - cost_incurred)
    hs, ls = stype == HONEST, stype != HONEST
    hb, lb = ~liar_b, liar_b

    def mean(arr, mask):
        return float(arr[mask].mean()) if mask.any() else float("nan")

    out = dict(
        seller_honest=mean(sprofit, hs), seller_liar=mean(sprofit, ls),
        buyer_honest=mean(bprofit, hb), buyer_liar=mean(bprofit, lb),
        units=stats["units"], hb_fraud_loss=stats["hb_fraud_loss"] / max(1, hb.sum()),
        hs_false_loss=stats["hs_false_loss"] / max(1, hs.sum()),
        n_fraud=stats["n_fraud"], n_claims_false=stats["n_claims_false"],
        n_claims_false_upheld=stats["n_claims_false_upheld"], n_hs_banned=stats["n_hs_banned"],
        n_accts=stats["n_accts"], residual=float(resid), n_dead_end=n_dead_end, n_unusable=n_unusable,
        fraud_gain=stats["fraud_gain"], fraud_claim_upheld=stats["fraud_claim_upheld"],
    )
    return out
