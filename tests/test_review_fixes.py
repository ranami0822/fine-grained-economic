"""レビュー（2026-12-06）で決めた3点：evaluate の mechanism 必須、組の候補の固定、宣言の雑音の乱数列。"""
import math
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate
from sim.scenario import Scenario
from sim.solve import _Options
from sim.world import make_world


# --- 中1：軸5〜7が入なら mechanism が要る ---

@pytest.mark.parametrize("on", [dict(declare_noise=0.1), dict(declare_cost=0.01),
                                dict(privacy_cost_mean=0.2), dict(n_solvers=2, solver_entry_cost=0.01)])
def test_evaluate_without_mechanism_fails_when_axes567_on(on):
    sc = Scenario(n_buyers=15, n_sellers=15, **on)
    w = make_world(sc, 0)
    trades = engine.intent(w, sc, 0)
    with pytest.raises(ValueError, match="mechanism"):
        evaluate(w, sc, trades)
    evaluate(w, sc, trades, mechanism="intent", seed=0)
    evaluate(w, sc, engine.fcfs(w, sc, 0), mechanism="fcfs")  # 他の仕組みは費用 0 で通る


def test_evaluate_without_mechanism_ok_when_axes567_off():
    sc = Scenario(n_buyers=15, n_sellers=15, n_periods=3)
    w = make_world(sc, 0)
    trades = engine.intent(w, sc, 0)
    a = evaluate(w, sc, trades)
    b = evaluate(w, sc, trades, mechanism="intent", seed=0)
    assert all(a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])) for k in a)


# --- 中2：M≥1 の組の候補は到着期に固定する ---

def _bundle_world(M=2):
    sc = Scenario(n_buyers=40, n_sellers=60, n_types=2, bundle_share=1.0, bundle_size=2,
                  bundle_candidates_per_type=M, n_periods=4)
    w = make_world(sc, 1)
    i = 0
    arrive = np.zeros(w.n_buyers, dtype=int)
    arrive[:] = 1
    listed = np.where(np.arange(w.n_sellers) % 2 == 0, 0, 3)  # 偶数番は期0、奇数番は期3に出品
    return replace(w, arrive=arrive, listed=listed, deadline=np.full(w.n_buyers, 3)), i


def test_bundle_candidates_exclude_items_listed_after_arrival():
    w, _ = _bundle_world()
    late = set(np.flatnonzero(w.listed > 1))
    bids = w.bids(at=3)
    assert [bd for bd in bids if len(bd.items) > 1]
    assert all(not (set(bd.items) & late) for bd in bids if len(bd.items) > 1)


def test_bundle_candidates_not_refilled_after_sale():
    w, _ = _bundle_world()
    all_items = np.ones(w.n_sellers, dtype=bool)
    full = {(bd.buyer, bd.items) for bd in w.bids(at=3, items=all_items) if len(bd.items) > 1}
    sold = {j for _, items in full for j in items[:1]}
    rest = all_items.copy()
    rest[list(sold)] = False
    after = {(bd.buyer, bd.items) for bd in w.bids(at=3, items=rest) if len(bd.items) > 1}
    assert after <= full  # 売れた品の代わりの品が、新しい組の候補に入らない
    assert all(not (set(items) & sold) for _, items in after)
    assert after != full


def test_greedy_options_use_fixed_bundle_candidates():
    w, _ = _bundle_world()
    buyers = np.ones(w.n_buyers, dtype=bool)
    items = np.ones(w.n_sellers, dtype=bool)
    late = w.listed > 1
    opts = _Options(w, 3, buyers, items)
    for i in np.flatnonzero(w.is_bundle):
        got = opts.best(i, items)
        if got is not None:
            assert not late[list(got[0])].any()


# --- 軽微3：宣言の雑音は v̂ を先に、t と w は次元ごとの乱数列から ---

def test_declare_noise_prefix_stable_across_dims():
    kw = dict(n_buyers=25, n_sellers=25, declare_noise=0.2)
    s1, s3 = Scenario(spec_dims=1, **kw), Scenario(spec_dims=3, **kw)
    w1, w3 = make_world(s1, 4), make_world(s3, 4)
    d1, d3 = engine.declare(w1, s1, 4), engine.declare(w3, s3, 4)
    assert np.array_equal(d1.v, d3.v)
    assert np.array_equal(d1.t[:, 0], d3.t[:, 0])
    assert np.array_equal(d1.w[:, 0], d3.w[:, 0])
    assert not np.array_equal(d3.t[:, 0], w3.t[:, 0])  # 雑音は実際に入っている
