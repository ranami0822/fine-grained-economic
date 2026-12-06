import numpy as np
import pytest

from sim.market import efficient_matching, make_market
from sim.mechanisms import coarse_posted, fcfs, intent, pay_order
from sim.metrics import evaluate

MECHS = [coarse_posted, fcfs, pay_order]


def test_deterministic_for_seed():
    a = evaluate(make_market(50, 50, 1), fcfs(make_market(50, 50, 1), seed=2))
    b = evaluate(make_market(50, 50, 1), fcfs(make_market(50, 50, 1), seed=2))
    assert a == b


@pytest.mark.parametrize("mech", MECHS)
@pytest.mark.parametrize("seed", range(5))
def test_baselines_never_beat_efficient(mech, seed):
    m = make_market(60, 60, seed)
    r = evaluate(m, mech(m, seed=seed))
    assert r["efficiency"] <= 1.0 + 1e-9


@pytest.mark.parametrize("mech", MECHS)
def test_each_seller_and_buyer_used_once_and_budget_respected(mech):
    m = make_market(80, 50, 3)
    trades = mech(m, seed=3)
    assert len({i for i, _, _ in trades}) == len(trades)
    assert len({j for _, j, _ in trades}) == len(trades)
    assert all(p <= m.b[i] + 1e-12 for i, _, p in trades)


def test_efficient_matching_is_valid_and_positive():
    m = make_market(40, 30, 0)
    g = m.gain_matrix()
    eff = efficient_matching(m)
    assert len({i for i, _ in eff}) == len(eff) and len({j for _, j in eff}) == len(eff)
    assert all(g[i, j] > 0 for i, j in eff)


def test_metrics_of_perfect_outcome():
    m = make_market(40, 40, 0)
    g = m.gain_matrix()
    trades = [(i, j, float(m.c[j])) for i, j in efficient_matching(m)]
    r = evaluate(m, trades)
    assert r["efficiency"] == pytest.approx(1.0)
    assert r["unmet_share"] == 0.0


def test_intent_is_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        intent(make_market(5, 5, 0), seed=0)
