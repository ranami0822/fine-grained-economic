import math

import numpy as np
import pytest

from sim.liars.market import Config, run

CONFIGS = [
    dict(),
    dict(stake=3.0),
    dict(escrow=True),
    dict(pp=True),
    dict(cap=True),
    dict(stake=3.0, kappa=3.0, pp=True, escrow=True, cap=True),
    dict(kappa=math.inf, pp=True),
    dict(n_fake=4, fee_w=0.05, pp=True, cap=True),
]


def small(**kw):
    return Config(n_sellers=20, n_buyers=60, T=60, **kw)


def test_deterministic():
    a, b = run(small(phi=0.2), 3), run(small(phi=0.2), 3)
    assert a == b
    assert run(small(phi=0.2), 3) != run(small(phi=0.2), 4)


@pytest.mark.parametrize("kw", CONFIGS)
@pytest.mark.parametrize("seed", range(3))
def test_points_are_conserved(kw, seed):
    # 人の利得の合計 + 運営の取り分 = 届いた価値 − かかった費用（お金は生まれも消えもしない）
    assert abs(run(small(phi=0.3, **kw), seed)["residual"]) < 1e-8


def test_no_liars_means_no_fraud_and_no_claims():
    r = run(small(phi=0.0), 0)
    assert r["n_fraud"] == 0 and r["n_claims_false"] == 0 and r["n_hs_banned"] == 0
    assert r["hb_fraud_loss"] == 0.0 and r["hs_false_loss"] == 0.0
    assert r["n_accts"] == 20
    assert math.isnan(r["seller_liar"]) and math.isnan(r["buyer_liar"])


def test_without_defenses_naive_liars_out_earn_honest_sellers():
    adv = [run(Config(phi=0.2, naive_share=1.0), s) for s in range(6)]
    # 素朴型だけ・φ=0.2 では嘘つき売り手は損（P1 の予想は外れた）。ここでは買い手側の優位が正であることを固定する。
    assert np.mean([r["buyer_liar"] - r["buyer_honest"] for r in adv]) > 0
    assert sum(r["n_fraud"] for r in adv) > 0


def test_personhood_extreme_creates_no_new_accounts_and_no_fakes():
    r = run(small(phi=0.3, kappa=math.inf, n_fake=8, pp=True), 1)
    assert r["n_accts"] == 20
    # κ=∞ では偽アカウントを作れない：n_fake=0 の同じ実行と完全に同じ結果になる
    r0 = run(small(phi=0.3, kappa=math.inf, n_fake=0, pp=True), 1)
    assert r["seller_liar"] == pytest.approx(r0["seller_liar"]) and math.isfinite(r["seller_liar"])
    assert abs(r["residual"]) < 1e-6


def test_escrow_without_pp_refunds_every_honest_buyer_fraud():
    # PP なし = 申立てをそのまま認める。エスクローなら被害の代金は全額戻る。
    r = run(small(phi=0.2, naive_share=1.0, escrow=True), 2)
    assert r["n_fraud"] > 0 and r["hb_fraud_loss"] == pytest.approx(0.0)


def test_truthful_liar_buyers_make_no_false_claims():
    r = run(small(phi=0.3, escrow=True, buyer_lies=False), 0)
    assert r["n_claims_false"] == 0
    r2 = run(small(phi=0.3, escrow=True, buyer_lies=True), 0)
    assert r2["n_claims_false"] > 0


def test_stake_without_verification_lets_liar_buyers_take_compensation():
    # ステークだけ・PP なし：言いがかりも認められ、正直な売り手の預け金が買い手に渡る
    rs = [run(small(phi=0.3, stake=3.0), s) for s in range(4)]
    assert sum(r["n_claims_false_upheld"] for r in rs) == sum(r["n_claims_false"] for r in rs) > 0
    assert sum(r["hs_false_loss"] for r in rs) > 0
    # 補償が実際に払われている：嘘つき買い手の利得が、ステーク無しの同じ実行より大きい
    rs0 = [run(small(phi=0.3), s) for s in range(4)]
    assert np.mean([r["buyer_liar"] for r in rs]) > np.mean([r["buyer_liar"] for r in rs0])


def test_escrow_and_stake_do_not_pay_the_buyer_twice():
    # エスクローで戻った分は、ステークでは補償しない。被害にあった正直な買い手の損は負にならない。
    for s in range(4):
        r = run(small(phi=0.2, naive_share=1.0, escrow=True, stake=3.0), s)
        assert r["n_fraud"] > 0 and r["hb_fraud_loss"] >= -1e-9


def test_false_loss_is_measured_against_an_unclaimed_trade():
    # ステークだけ（エスクロー無し）：売り手が失うのは預け金（補償分）だけ。代金は手元に残る。
    r = run(small(phi=0.3, stake=3.0, buyer_lies=True), 0)
    assert r["hs_false_loss"] >= 0
    r_no_stake = run(small(phi=0.3, buyer_lies=True), 0)
    assert r_no_stake["hs_false_loss"] == pytest.approx(0.0)


def test_cap_limits_volume_of_big_orders():
    base = np.mean([run(small(phi=0.0), s)["units"] for s in range(4)])
    capped = np.mean([run(small(phi=0.0, cap=True), s)["units"] for s in range(4)])
    assert capped < base


def test_experiment_rows_record_every_config_field():
    from dataclasses import fields
    from sim.liars.experiment import _job
    row = _job((dict(pp=True, phi=0.2, n_sellers=10, n_buyers=20, T=10), 0))
    assert all(f.name in row for f in fields(Config))
    assert row["escrow"] is False and row["cap_growth"] == 0.5 and row["seed"] == 0


REGRESSION = [
    (dict(phi=0.2), dict(seller_liar=114.17500000000024, seller_honest=65.17500000000001, buyer_liar=27.229166666666668, buyer_honest=18.71875, units=6055.0, n_accts=424)),
    (dict(phi=0.3, stake=3.0, kappa=3.0, pp=True, escrow=True, cap=True), dict(seller_liar=55.85000000000019, seller_honest=3.750000000000001, buyer_liar=17.88888888888889, buyer_honest=7.369047619047619, units=2488.0, n_accts=107)),
    (dict(phi=0.2, pp=True, n_fake=4, fee_w=0.05, cap=True, naive_share=0.0), dict(seller_liar=236.5499999999971, seller_honest=33.28124999999997, buyer_liar=23.854166666666668, buyer_honest=2.84375, units=4581.0, n_accts=208)),
]


@pytest.mark.parametrize("kw,expected", REGRESSION)
def test_default_behavior_is_unchanged_by_new_switches(kw, expected):
    # seed=5 の値。ゾンビ口座の修正（dead() を買い手の取引水準に合わせた、2026-12-07）の後に取り直した。
    # 2つ目（ステーク＋エスクロー）は、二重払いの修正（2026-12-07、レビュー指摘）の後に取り直した。
    r = run(Config(**kw), 5)
    for k, v in expected.items():
        assert r[k] == pytest.approx(v, rel=1e-12)


def test_no_zombie_accounts_when_rebuild_is_free():
    # 作り直しが無料（κ=0）なら、終了時に「誰も取引しないのに作り直されない口座」はほぼ残らない。
    # 修正前は dead() が評判<0.55 かつ報告2件以上を要求し、買い手が避ける水準（≈0.67）との間で約35/40の口座がゾンビになった。
    dead = [run(Config(phi=0.2), s)["n_unusable"] for s in range(4)]   # 修正前は 34〜38
    assert max(dead) <= 5


def test_oracle_upholds_only_true_claims():
    r = run(small(phi=0.3, naive_share=1.0, escrow=True, oracle=True), 1)
    assert r["n_claims_false_upheld"] == 0 and r["n_fraud"] > 0
    assert r["hb_fraud_loss"] == pytest.approx(0.0) and r["hs_false_loss"] == 0.0


def test_pure_control_makes_liar_buyers_indistinguishable_from_honest_buyers():
    # 嘘もつかず、共犯の免除も無ければ、嘘つき買い手は正直な買い手と同じように扱われる。平均の利得に大差は出ない。
    diffs = []
    for s in range(30):
        r = run(small(phi=0.3, buyer_lies=False, accomplice_immunity=False), s)
        diffs.append(r["buyer_liar"] - r["buyer_honest"])
    se = np.std(diffs, ddof=1) / np.sqrt(len(diffs))
    assert abs(np.mean(diffs)) < 4 * se


def test_immunity_alone_gives_liar_buyers_an_edge():
    diffs = []
    for s in range(30):
        r = run(small(phi=0.3, naive_share=1.0, buyer_lies=False, accomplice_immunity=True), s)
        diffs.append(r["buyer_liar"] - r["buyer_honest"])
    assert np.mean(diffs) > 0
