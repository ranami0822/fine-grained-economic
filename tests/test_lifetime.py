"""§4.1 売り手の品の期限（item_lifetime）：比較の上限、オンラインの仕組み、候補、既定値での一致。"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate, optimum
from sim.scenario import Scenario, axis_is_off
from sim.world import make_world
from test_timing import _brute_force_timed

MECHS = engine.MECHANISMS


def test_expire_values_and_bad_lifetime():
    sc = Scenario(n_buyers=50, n_sellers=50, n_periods=5, item_lifetime=2)
    w = make_world(sc, 0)
    assert np.array_equal(w.expire, np.minimum(w.listed + 1, 4))
    assert not axis_is_off(sc, "timing") and axis_is_off(Scenario(), "timing")
    # 乱数は引かない：L を変えても他の値は同じ
    w0 = make_world(replace(sc, item_lifetime=None), 0)
    for f in ("v", "b", "t", "w", "c", "s", "arrive", "listed", "deadline"):
        assert np.array_equal(getattr(w, f), getattr(w0, f)), f
    assert (w0.expire == 4).all()
    for bad in (0, -1):
        with pytest.raises(ValueError, match="item_lifetime"):
            make_world(replace(sc, item_lifetime=bad), 0)


@pytest.mark.parametrize("params", [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
                                    dict(n_types=3, bundle_share=0.4, bundle_size=2,
                                         bundle_candidates_per_type=2, n_solvers=3,
                                         solver_view=0.6)])
@pytest.mark.parametrize("seed", [0, 1])
def test_lifetime_at_least_T_equivalent_to_none(params, seed):
    # L ≥ T なら e_j = T − 1（既定の None と同じ）：取引と指標が一致する
    sc = Scenario(n_buyers=40, n_sellers=40, n_periods=4, patience=2, decay=0.9, **params)
    for L in (4, 9):
        scl = replace(sc, item_lifetime=L)
        w, wl = make_world(sc, seed), make_world(scl, seed)
        assert np.array_equal(w.expire, wl.expire)
        for name, mech in MECHS.items():
            a, b = mech(w, sc, seed), mech(wl, scl, seed)
            assert a == b, name
            ra = evaluate(w, sc, a, mechanism=name, seed=seed)
            rb = evaluate(wl, scl, b, mechanism=name, seed=seed)
            assert all(ra[k] == rb[k] or (np.isnan(ra[k]) and np.isnan(rb[k])) for k in ra), name


SMALL_LIFE = [Scenario(n_buyers=5, n_sellers=6, n_periods=4, decay=0.8, item_lifetime=2),
              Scenario(n_buyers=5, n_sellers=6, n_periods=4, decay=0.8, item_lifetime=2,
                       n_types=2, bundle_share=0.6, bundle_size=2, complementarity=1.0)]


@pytest.mark.parametrize("sc", SMALL_LIFE, ids=["single", "bundle"])
@pytest.mark.parametrize("within_budget", [False, True])
def test_lifetime_optimum_matches_brute_force(sc, within_budget):
    # 期で添字付けした MILP（組）と、最も早い期で評価した LSA（単品）が、期も列挙した最適と一致する
    binds = 0
    for seed in range(30):
        w = make_world(sc, seed)
        opt = optimum(w, within_budget=within_budget)
        got = sum(w.gains(opt))
        assert got == pytest.approx(_brute_force_timed(w, within_budget), rel=1e-9, abs=1e-12), seed
        assert all(w.earliest_period(i, items) <= min(w.deadline[i], w.expire[list(items)].min())
                   for i, items in opt)
        w_inf = make_world(replace(sc, item_lifetime=None), seed)
        binds += got < sum(w_inf.gains(optimum(w_inf, within_budget=within_budget))) - 1e-9
    assert binds > 0  # 期限が最適を変える例を含む


def test_gains_default_period_after_expiry_cannot_trade():
    sc = Scenario(n_buyers=40, n_sellers=40, n_periods=5, item_lifetime=1)
    w = make_world(sc, 0)
    i = int(np.flatnonzero(w.arrive == 4)[0])
    j = int(np.flatnonzero(w.listed == 0)[0])   # 期 0 だけ取引できる
    assert w.values([(i, (j,))]) == [0.0]
    assert w.gains([(i, (j,))]) == [-float(w.c[j])]
    assert all(bd.items != (j,) for bd in w.bids() if bd.buyer == i)
    assert all(bd.items != (j,) for bd in w.bids(at=4))


TIMING_L = [dict(n_periods=4, decay=0.8, item_lifetime=1),
            dict(n_periods=5, patience=3, decay=0.9, batch_interval=2, item_lifetime=2)]
OTHER_L = [dict(), dict(spec_dims=2, hard_share=0.3, declare_noise=0.2, declare_cost=0.01),
           dict(n_types=3, bundle_share=0.4, bundle_size=2),
           dict(n_types=3, bundle_share=0.3, bundle_size=3, complementarity=0.2,
                bundle_candidates_per_type=3, privacy_cost_mean=0.4)]
SOLV_L = [dict(), dict(n_solvers=3, solver_view=0.5),
          dict(n_solvers=3, solver_view=0.5, solver_merge="best")]
GRID_L = [dict(**t, **o, **s) for t, o, s in itertools.product(TIMING_L, OTHER_L, SOLV_L)]


@pytest.mark.parametrize("params", GRID_L, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_no_mechanism_trades_expired_items(params):
    sc = Scenario(n_buyers=40, n_sellers=40, **params)
    seed = 2
    w = make_world(sc, seed)
    n = 0
    for name, mech in MECHS.items():
        trades = mech(w, sc, seed)
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        for tr in trades:
            assert w.arrive[tr.buyer] <= tr.period <= w.deadline[tr.buyer], name
            assert w.listed[list(tr.items)].max() <= tr.period <= w.expire[list(tr.items)].min(), name
        n += len(trades)
        r = evaluate(w, sc, trades, mechanism=name, seed=seed)
        assert r["efficiency"] <= 1.0 + 1e-9, name
    assert n > 0
