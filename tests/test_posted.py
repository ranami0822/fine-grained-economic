"""§4.1 インテント型の価格の規則（intent_price="posted"）：定価で取引し、割当だけを最適化する。"""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate
from sim.scenario import Scenario
from sim.solve import _best_bundle_posted, solve_buyer_item
from sim.world import make_world


def _brute_force_posted(w, prices):
    """各買い手が「何も受け取らない」か、品の任意の組み合わせと期 t（買い手のいる期で、品がすべて
    取引できる期）を受け取る、のすべての割り当ての中の最大の余剰。候補は、余剰 > 0、
    定価の和 ≤ 予算、効用（価値 − 定価の和）≥ 0 のものだけ。"""
    budget = w.budget
    options = []
    for i in range(w.n_buyers):
        opts = []
        for items in itertools.combinations(range(w.n_sellers), int(w.bundle_size[i])):
            pay = prices[list(items)].sum()
            if pay > budget[i]:
                continue
            for t in range(int(w.arrive[i]), int(w.deadline[i]) + 1):
                if w.listed[list(items)].max() > t or w.expire[list(items)].min() < t:
                    continue
                (g,) = w.gains([(i, items)], [t])
                (val,) = w.values([(i, items)], [t])
                if g > 0 and val - pay >= 0:
                    opts.append((set(items), g))
        options.append(opts)
    best = 0.0

    def dfs(i, used, total):
        nonlocal best
        if i == len(options):
            best = max(best, total)
            return
        dfs(i + 1, used, total)
        for items, g in options[i]:
            if not items & used:
                dfs(i + 1, used | items, total + g)

    dfs(0, frozenset(), 0.0)
    return best


BUN = dict(n_types=3, bundle_share=0.5, bundle_size=2)
SMALL = {"single-T1": dict(), "bundle-T1": BUN,
         "single-T3": dict(n_periods=3, patience=2, decay=0.7),
         "bundle-T3": dict(n_periods=3, patience=2, decay=0.7, **BUN),
         "single-T3-L1": dict(n_periods=3, patience=2, decay=0.7, item_lifetime=1),
         "bundle-T3-L1": dict(n_periods=3, patience=2, decay=0.7, item_lifetime=1, **BUN)}


@pytest.mark.parametrize("markup", [0.2, 1.0])
@pytest.mark.parametrize("name", SMALL)
def test_posted_milp_matches_brute_force(name, markup):
    # 買い手×品の MILP（定価の規則の行つき）が、「効用 ≥ 0 かつ定価の和 ≤ 予算」の候補の全列挙の最適と一致する
    sc = Scenario(n_buyers=6, n_sellers=8, markup=markup, **SMALL[name])
    n_bundle = 0
    for seed in range(20):
        w = make_world(sc, seed)
        prices = w.c * (1.0 + markup)
        opt = solve_buyer_item(w, w.budget, prices=prices)
        assert sum(w.gains(opt)) == pytest.approx(_brute_force_posted(w, prices), rel=1e-9,
                                                  abs=1e-12), seed
        for (i, items), t, val in zip(opt, [w.earliest_period(i, it) for i, it in opt],
                                      w.values(opt)):
            assert prices[list(items)].sum() <= w.budget[i] + 1e-12
            assert val - prices[list(items)].sum() >= -1e-9
            assert t <= w.deadline[i]
        n_bundle += sum(len(items) > 1 for _, items in opt)
    if w.is_bundle.any():
        assert n_bundle > 0


@pytest.mark.parametrize("name", ["single-T1", "bundle-T1"])
def test_posted_intent_t1_matches_brute_force(name):
    # T=1・M=0・正確な宣言：インテント型の取引の余剰が全列挙の最適と一致し、価格は定価の和
    sc = Scenario(n_buyers=6, n_sellers=8, intent_price="posted", **SMALL[name])
    for seed in range(20):
        w = make_world(sc, seed)
        trades = engine.intent(w, sc, seed)
        prices = w.c * (1.0 + sc.markup)
        got = sum(w.gains([(tr.buyer, tr.items) for tr in trades]))
        assert got == pytest.approx(_brute_force_posted(w, prices), rel=1e-9, abs=1e-12), seed
        for tr in trades:
            assert tr.price == pytest.approx(prices[list(tr.items)].sum(), rel=1e-12)


def test_utility_constraint_binds_in_small_examples():
    # 効用の条件が効く例がある（予算だけを定価で見た最適より、効用の条件つきの最適が小さい）
    sc = Scenario(n_buyers=6, n_sellers=8, markup=1.0, **BUN)
    n_bind = 0
    for seed in range(20):
        w = make_world(sc, seed)
        prices = w.c * 2.0
        with_u = sum(w.gains(solve_buyer_item(w, w.budget, prices=prices)))
        # 予算の行に定価を使うだけ（効用の条件なし）：予算を b/(1+markup) にした費用の比較と同じ
        no_u = sum(w.gains(solve_buyer_item(w, w.budget / 2.0)))
        assert with_u <= no_u + 1e-9
        n_bind += with_u < no_u - 1e-9
    assert n_bind > 0


def test_best_bundle_posted_is_exact():
    sc = Scenario(n_buyers=30, n_sellers=45, n_types=3, bundle_share=1.0, bundle_size=3,
                  spec_dims=2, hard_share=0.3, markup=0.6)
    w = make_world(sc, 5)
    prices = w.c * 1.6
    pen, ok = w.penalty_matrix(), w.feasible_matrix()
    avail = np.random.default_rng(0).uniform(size=w.n_sellers) < 0.7
    n_found = 0
    for i in range(w.n_buyers):
        got = _best_bundle_posted(w, i, avail, prices, pen, ok, 0.9)
        combos = list(itertools.combinations(np.flatnonzero(avail), 3))
        best = 0.0
        for items in combos:
            val = w._bundle_value(i, items, pen, ok, 0.9)
            pay = prices[list(items)].sum()
            g = val - w.c[list(items)].sum()
            if pay <= w.budget[i] and val - pay >= 0 and g > best:
                best = g
        if got is None:
            assert best == 0.0
        else:
            n_found += 1
            assert got[1] == pytest.approx(best, rel=1e-12)
            assert got[1] == pytest.approx(w._bundle_value(i, got[0], pen, ok, 0.9)
                                           - w.c[list(got[0])].sum(), rel=1e-12)
    assert n_found > 0


def test_bad_intent_price_raises():
    sc = Scenario(n_buyers=10, n_sellers=10, intent_price="uniform")
    with pytest.raises(ValueError):
        engine.intent(make_world(sc, 0), sc, 0)
    assert Scenario().intent_price == "share"


# --- どの軸の組み合わせでも：定価、予算、効用 ≥ 0、各品・各買い手は高々1回、効率 ≤ 1 ---

BUNDLES = [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
           dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2)]
TIMINGS = [dict(), dict(n_periods=3, patience=2, decay=0.8, item_lifetime=2, batch_interval=2)]
OTHER = [dict(), dict(spec_dims=2, hard_share=0.3, declare_noise=0.2, declare_cost=0.01,
                      privacy_cost_mean=0.2, pref_concentration=0.5)]
SOLV = [dict(), dict(n_solvers=3, solver_view=0.5, solver_entry_cost=0.02),
        dict(n_solvers=3, solver_view=0.5, solver_merge="best")]
GRID = [dict(**b, **t, **o, **s) for b, t, o, s in itertools.product(BUNDLES, TIMINGS, OTHER, SOLV)]


@pytest.mark.parametrize("params", GRID, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_posted_trades_are_valid(params):
    sc = Scenario(n_buyers=30, n_sellers=30, intent_price="posted", markup=0.3, **params)
    seed = 2
    w = make_world(sc, seed)
    trades = engine.intent(w, sc, seed)
    assert trades
    assert len({tr.buyer for tr in trades}) == len(trades)
    items = [j for tr in trades for j in tr.items]
    assert len(set(items)) == len(items)
    prices = w.c * 1.3
    pairs = [(tr.buyer, tr.items) for tr in trades]
    periods = [tr.period for tr in trades]
    declared = engine.declare(w, sc, seed)
    exact = sc.declare_noise == 0 and sc.privacy_cost_mean == 0
    for tr, dval, val in zip(trades, declared.values(pairs, periods), w.values(pairs, periods)):
        assert tr.price == pytest.approx(prices[list(tr.items)].sum(), rel=1e-12)
        assert tr.price <= w.budget[tr.buyer] + 1e-12
        assert dval - tr.price >= -1e-9            # 宣言上の効用 ≥ 0
        if exact:
            assert val - tr.price >= -1e-9         # 宣言が正確なら本当の効用 ≥ 0
    r = evaluate(w, sc, trades, mechanism="intent", seed=seed)
    assert r["efficiency"] <= 1.0 + 1e-9
    if exact:
        assert r["hard_violations"] == 0.0


def test_posted_buyer_utility_comparable_with_fcfs():
    # 同じ世界で、定価のインテント型と先着順の買い手の効用の平均が計算できる（値の向きは問わない）
    sc = Scenario(n_buyers=60, n_sellers=60, intent_price="posted")
    for seed in range(3):
        w = make_world(sc, seed)
        ri = evaluate(w, sc, engine.intent(w, sc, seed), mechanism="intent", seed=seed)
        rf = evaluate(w, sc, engine.fcfs(w, sc, seed), mechanism="fcfs", seed=seed)
        assert math.isfinite(ri["buyer_utility_mean"]) and math.isfinite(rf["buyer_utility_mean"])
        assert ri["n_trades"] > 0
        # 割当は宣言上の余剰を最大にするので、同じ定価の先着順より全体の余剰は小さくない（T=1・正確な宣言）
        assert ri["surplus"] >= rf["surplus"] - 1e-9


def test_share_unchanged_by_explicit_default():
    sc = Scenario(n_buyers=30, n_sellers=30, **BUN)
    w = make_world(sc, 1)
    assert engine.intent(w, sc, 1) == engine.intent(w, replace(sc, intent_price="share"), 1)
