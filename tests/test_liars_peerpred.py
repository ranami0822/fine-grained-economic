import itertools

import numpy as np
import pytest

from sim.liars.peerpred import (LIE, NEG, POS, STRATS, TRUTH, Prior, analyze, rbts_analyze, rbts_payoff,
                                report_count_dist, rule_agreement, rule_basic_brier, rule_collusion_safe,
                                rule_min_cost, min_cost_closed_form, _Rq)

SYM = Prior(0.5, 0.8, 0.2)
ASYM = Prior(0.7, 0.85, 0.25)
R5EX = Prior(0.7, 0.8, 0.1)


def brute_dist(prior, o, strategies):
    """独立な実装：他の人の信号を全部列挙して、1 を報告する人数の分布を作る。"""
    n = len(strategies)
    dist = np.zeros(n + 1)
    pt = prior.p_theta_given_o(o)
    for th_p, q in zip(pt, (prior.a, prior.b)):
        for sig in itertools.product((0, 1), repeat=n):
            p = th_p * np.prod([q if s == 1 else 1 - q for s in sig])
            reports = sum(strategies[i][sig[i]] for i in range(n))
            dist[reports] += p
    return dist


@pytest.mark.parametrize("prior", [SYM, ASYM, R5EX])
@pytest.mark.parametrize("o", [0, 1])
def test_report_count_dist_matches_enumeration(prior, o):
    groups = [(2, TRUTH), (1, LIE), (1, POS)]
    strategies = [TRUTH, TRUTH, LIE, POS]
    np.testing.assert_allclose(report_count_dist(prior, o, groups), brute_dist(prior, o, strategies), atol=1e-12)
    assert report_count_dist(prior, o, groups).sum() == pytest.approx(1.0)


def test_prior_probabilities_are_consistent():
    for pr in (SYM, ASYM, R5EX):
        assert pr.p_o(0) + pr.p_o(1) == pytest.approx(1.0)
        for o in (0, 1):
            assert sum(pr.p_theta_given_o(o)) == pytest.approx(1.0)


@pytest.mark.parametrize("prior", [SYM, ASYM, R5EX])
@pytest.mark.parametrize("N", [3, 4, 5, 8])
def test_min_cost_lp_matches_closed_form(prior, N):
    lp, cf = rule_min_cost(prior, N), min_cost_closed_form(prior, N)
    np.testing.assert_allclose(lp, cf, atol=1e-7)


def test_agreement_rule_hand_calculation():
    # 対称な事前：他の1人と信号が一致する確率 = 0.5*(0.8²+0.2²)*2 = 0.68
    a = analyze(rule_agreement(4), SYM, 4)
    assert a["u_truth"] == pytest.approx(0.68)
    assert a["u"]["常に1"] == pytest.approx(1.0)  # 全員が常に1なら必ず一致
    assert "常に1" in a["equilibria"] and "真実" in a["equilibria"]
    assert "常に1" in a["lie_eq_beats_truth"]


def test_truth_is_equilibrium_for_all_rules_where_ic_is_imposed():
    for prior in (ASYM, R5EX):
        for N in (4, 5):
            for tau in (rule_min_cost(prior, N), rule_collusion_safe(prior, N)):
                assert analyze(tau, prior, N)["truth_is_eq"]


def test_collusion_safe_rule_existence_depends_on_n_and_prior():
    assert rule_collusion_safe(ASYM, 3) is None          # N=3 では解なし
    assert rule_collusion_safe(ASYM, 4) is not None      # N=4 から解あり
    assert rule_collusion_safe(SYM, 4) is None           # 対称な事前では、反転の除外が真実の誘因両立と矛盾する
    assert rule_collusion_safe(SYM, 8) is None


@pytest.mark.parametrize("prior", [ASYM, R5EX])
@pytest.mark.parametrize("N", [4, 5, 8])
def test_collusion_safe_rule_removes_all_symmetric_lie_equilibria(prior, N):
    a = analyze(rule_collusion_safe(prior, N), prior, N)
    assert a["equilibria"] == ["真実"]
    # 対して、制約なしの最小費用の規則には嘘の均衡が残る
    assert analyze(rule_min_cost(prior, N), prior, N)["lie_equilibria"]


def test_partial_coalition_still_profits_under_collusion_safe_rule():
    a = analyze(rule_collusion_safe(ASYM, 4), ASYM, 4)
    gains = {k: v - a["u_truth_free"] for k, v in a["coalition"].items()}
    assert max(gains[(s, k)] for s in ("反転", "常に1", "常に0") for k in (2, 3)) > 0   # 部分共謀は得をする
    # 均衡でないことと、真実より低く払われることは別：全員が同じ嘘をとる組が真実より高く払われても、一方的な外れで崩れる
    assert a["equilibria"] == ["真実"]
    assert a["lie_profile_beats_truth"]


def test_effort_cost_flips_truth_at_threshold():
    tau = rule_agreement(4)
    e_star = analyze(tau, ASYM, 4)["effort_threshold"]
    assert e_star > 0
    # 努力の費用が境目より小さければ真実は均衡のまま、大きければ「常に1／常に0」に外れて得をするので均衡でなくなる
    assert analyze(tau, ASYM, 4, effort=e_star * 0.9)["truth_is_eq"]
    assert not analyze(tau, ASYM, 4, effort=e_star * 1.1)["truth_is_eq"]


def test_rbts_scoring_function_values():
    assert _Rq(0.5, 1) == pytest.approx(0.75) and _Rq(0.5, 0) == pytest.approx(0.75)
    assert _Rq(1.0, 1) == 1.0 and _Rq(0.0, 0) == 1.0
    # 全員が (1, 1.0)：y_j=1 なので δ=0、影の予測 1、相手の x=1 なので両方の項が 1 で、合計 2（最大）
    assert rbts_payoff(1, 1.0, 1.0, 1) == pytest.approx(2.0)
    assert rbts_payoff(0, 0.0, 0.0, 0) == pytest.approx(2.0)


@pytest.mark.parametrize("prior", [SYM, ASYM, R5EX])
def test_rbts_truth_and_uninformative_equilibria(prior):
    r = rbts_analyze(prior)
    assert r["真実"]["is_equilibrium"]
    assert r["情報も予測も常に1"]["is_equilibrium"] and r["情報も予測も常に0"]["is_equilibrium"]
    assert r["情報も予測も常に1"]["u"] == pytest.approx(2.0)
    assert r["情報も予測も常に1"]["u"] > r["真実"]["u"]
    assert r["真実"]["u"] <= 2.0


def test_basic_brier_payoffs_are_proper():
    # 他が真実のとき、真実の報告が（常に1・常に0より）良い：基本の誘因両立
    a = analyze(rule_basic_brier(ASYM, 4), ASYM, 4)
    assert a["truth_is_eq"]
