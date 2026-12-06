"""軸4（時期と減衰）：期で添字付けした最適、オンラインの仕組み、取引の期の妥当性（設計 §4 軸4・§6・§8）。"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate, optimum
from sim.scenario import Scenario
from sim.world import make_world

MECHS = engine.MECHANISMS


def _brute_force_timed(w, within_budget):
    """各買い手が「何も受け取らない」か、品の任意の組み合わせと期 t（買い手のいる期で、品がすべて
    出品済みで期限内）の組を受け取る、のすべての割り当ての中の最大の余剰（期も列挙する）。"""
    budget = w.budget
    options = []
    for i in range(w.n_buyers):
        opts = []
        for items in itertools.combinations(range(w.n_sellers), int(w.bundle_size[i])):
            if within_budget and w.c[list(items)].sum() > budget[i]:
                continue
            for t in range(int(w.arrive[i]), int(w.deadline[i]) + 1):
                if w.listed[list(items)].max() > t or w.expire[list(items)].min() < t:
                    continue  # 品が未出品か、期限切れ（§4.1）
                (g,) = w.gains([(i, items)], [t])
                if g > 0:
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


SMALL_TIMED = [Scenario(n_buyers=5, n_sellers=6, n_periods=3, patience=2, decay=0.7),
               Scenario(n_buyers=5, n_sellers=6, n_periods=3, patience=2, decay=0.7,
                        n_types=3, bundle_share=0.6, bundle_size=2),
               Scenario(n_buyers=5, n_sellers=6, n_periods=3, decay=0.8,
                        n_types=2, bundle_share=0.6, bundle_size=2, complementarity=1.0)]


@pytest.mark.parametrize("sc", SMALL_TIMED, ids=["single", "bundle-P2", "bundle-P3"])
@pytest.mark.parametrize("within_budget", [False, True])
def test_timed_optimum_matches_brute_force(sc, within_budget):
    # 期で添字付けした MILP（組）と、最も早い期で評価した LSA（単品）が、期も列挙した最適と一致する
    n_late = 0
    for seed in range(25):
        w = make_world(sc, seed)
        opt = optimum(w, within_budget=within_budget)
        assert sum(w.gains(opt)) == pytest.approx(_brute_force_timed(w, within_budget),
                                                  rel=1e-9, abs=1e-12), seed
        # 最適の取引はすべて期限内（最も早い取引可能期 ≤ d_i）
        assert all(w.earliest_period(i, items) <= w.deadline[i] for i, items in opt)
        n_late += sum(w.earliest_period(i, items) > w.arrive[i] for i, items in opt)
    assert n_late > 0  # 到着より後の期の取引（減衰が効く）を含む


def test_timed_optimum_uses_multi_period_buyers():
    # 一致テストが Σ_t y_{i,t} ≤ 1 を試すように、組の買い手が複数の期にいる例を含むことを確かめる
    worlds = [make_world(SMALL_TIMED[2], s) for s in range(25)]
    assert any((w.is_bundle & (w.deadline > w.arrive)).any() for w in worlds)


def test_decay_applies_to_value_term_only():
    sc = Scenario(n_buyers=20, n_sellers=20, n_periods=4, decay=0.5, n_types=2,
                  bundle_share=0.5, bundle_size=2)
    w = make_world(sc, 1)
    pen = w.penalty_matrix()
    use = w.single_usable()
    i = int(np.flatnonzero(~w.is_bundle & (w.arrive == 0))[0])
    j = int(np.flatnonzero(use[i])[0])
    (val,) = w.values([(i, (j,))], [2])
    assert val == pytest.approx(w.v[i] * 0.25 - pen[i, j])
    (g,) = w.gains([(i, (j,))], [2])
    assert g == pytest.approx(val - w.c[j])
    b = int(np.flatnonzero(w.is_bundle)[0])
    items = tuple(int(np.flatnonzero(w.item_type == tau)[0]) for tau in np.flatnonzero(w.want[b]))
    t = int(w.arrive[b]) + 1
    (val,) = w.values([(b, items)], [t])
    ok = w.feasible_matrix()[b, list(items)].all()
    expect = 2 * w.v[b] * 1.5 * 0.5 - pen[b, list(items)].sum() if ok else 0.0
    assert val == pytest.approx(expect)


def test_timing_draws():
    sc = Scenario(n_buyers=200, n_sellers=150, n_periods=5, patience=2)
    w = make_world(sc, 3)
    rng = np.random.default_rng([3, 4])
    assert np.array_equal(w.arrive, rng.integers(0, 5, size=200))
    assert np.array_equal(w.listed, rng.integers(0, 5, size=150))
    assert np.array_equal(w.deadline, np.minimum(w.arrive + 1, 4))
    # 到着・出品は T だけに依る（P・δ・batch_interval を変えても同じ）
    w2 = make_world(replace(sc, patience=None, decay=0.5, batch_interval=3), 3)
    assert np.array_equal(w.arrive, w2.arrive) and np.array_equal(w.listed, w2.listed)
    assert (w2.deadline == 4).all()
    with pytest.raises(ValueError):
        make_world(replace(sc, patience=0), 0)
    with pytest.raises(ValueError):
        make_world(replace(sc, decay=0.0), 0)


@pytest.mark.parametrize("seed", [0, 3])
def test_axis4_does_not_change_axis123_values(seed):
    base = Scenario(n_buyers=40, n_sellers=30, pref_concentration=0.4, lam_spread=0.6,
                    margin_shift=0.3, spec_dims=3, hard_share=0.5, n_types=3,
                    bundle_share=0.4, bundle_size=2)
    w1 = make_world(base, seed)
    w2 = make_world(replace(base, n_periods=5, patience=2, decay=0.8, batch_interval=2), seed)
    for f in ("v", "b", "t", "w", "hard", "c", "s", "item_type", "want", "is_bundle"):
        assert np.array_equal(getattr(w1, f), getattr(w2, f)), f
    # 逆に、軸1〜3を変えても軸4の値は同じ
    w3 = make_world(replace(base, n_periods=5, patience=2, pref_concentration=0.0, spec_dims=1,
                            hard_share=0.0, bundle_share=0.0), seed)
    for f in ("arrive", "listed", "deadline"):
        assert np.array_equal(getattr(w2, f), getattr(w3, f)), f


@pytest.mark.parametrize("params", [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
                                    dict(n_types=3, bundle_share=0.4, bundle_size=2,
                                         bundle_candidates_per_type=2)])
@pytest.mark.parametrize("seed", [0, 1])
def test_t1_with_decay_matches_axis_off(params, seed):
    # T=1 なら δ が何でも取引と指標は軸4が切のときと同じ
    sc = Scenario(n_buyers=40, n_sellers=40, **params)
    sc4 = replace(sc, decay=0.6)
    w, w4 = make_world(sc, seed), make_world(sc4, seed)
    for name, mech in MECHS.items():
        a, b = mech(w, sc, seed), mech(w4, sc4, seed)
        assert a == b, name
        ra, rb = evaluate(w, sc, a), evaluate(w4, sc4, b)
        assert ra.keys() == rb.keys()
        assert all(ra[k] == rb[k] or (np.isnan(ra[k]) and np.isnan(rb[k])) for k in ra), name


# --- §8-4 軸1〜4の組み合わせで、取引の妥当性と効率 ---

TIMINGS = [dict(),
           dict(n_periods=4, decay=0.8),
           dict(n_periods=4, patience=1, decay=0.9, batch_interval=3),
           dict(n_periods=6, patience=3, decay=1.0, batch_interval=2)]
BUNDLES = [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
           dict(n_types=3, bundle_share=0.3, bundle_size=3, complementarity=0.2,
                bundle_candidates_per_type=3)]
GRID = [dict(pref_concentration=k, spec_dims=d, hard_share=h, **bun, **tim)
        for k, (d, h), bun, tim in itertools.product([0.0, 0.7], [(1, 0.0), (3, 0.5)],
                                                     BUNDLES, TIMINGS)]


@pytest.mark.parametrize("params", GRID, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_axis1234_trades_are_valid(params):
    sc = Scenario(n_buyers=40, n_sellers=40, **params)
    seed = 2
    w = make_world(sc, seed)
    budget = w.budget
    for name, mech in MECHS.items():
        trades = mech(w, sc, seed)
        assert len({tr.buyer for tr in trades}) == len(trades), name
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        assert all(tr.price <= budget[tr.buyer] + 1e-12 for tr in trades), name
        for tr in trades:
            assert w.arrive[tr.buyer] <= tr.period <= w.deadline[tr.buyer], name
            assert w.listed[list(tr.items)].max() <= tr.period, name
            assert sorted(w.item_type[list(tr.items)]) == list(np.flatnonzero(w.want[tr.buyer]))
        r = evaluate(w, sc, trades)
        assert r["efficiency"] <= 1.0 + 1e-9, name
        assert r["efficiency_within_budget"] <= 1.0 + 1e-9 or name != "intent"


def test_intent_batches_fall_on_boundaries_and_can_delay():
    # インテント型の取引の期はバッチの境目（t % B == B−1、または最後の期）に乗る。
    # B を大きくすると取引の期が遅れうる
    sc1 = Scenario(n_buyers=60, n_sellers=60, n_periods=8, decay=0.9)
    sc3 = replace(sc1, batch_interval=3)
    later = 0
    for seed in range(3):
        w = make_world(sc1, seed)
        t1 = engine.intent(w, sc1, seed)
        t3 = engine.intent(w, sc3, seed)
        assert all(tr.period % 3 == 2 or tr.period == 7 for tr in t3)
        assert {tr.period for tr in t1} - {2, 5, 7}  # B=1 は境目以外の期でも取引する
        later += np.mean([tr.period for tr in t3]) > np.mean([tr.period for tr in t1])
    assert later > 0


def test_impatient_buyer_misses_late_batch():
    # 期限がバッチの前に来る買い手は、そのバッチに入れない（待ちすぎて去る）
    sc = Scenario(n_buyers=60, n_sellers=60, n_periods=6, patience=1, batch_interval=3)
    w = make_world(sc, 0)
    trades = engine.intent(w, sc, 0)
    assert trades and all(w.arrive[tr.buyer] == tr.period for tr in trades)
    assert all(tr.period in (2, 5) for tr in trades)


def test_online_sequential_retries_until_deadline():
    # 先着順で、到着した期に成立しなかった買い手が後の期に成立する例がある（再挑戦）
    sc = Scenario(n_buyers=40, n_sellers=40, n_periods=6, decay=1.0)
    late = 0
    for seed in range(5):
        w = make_world(sc, seed)
        late += sum(tr.period > w.arrive[tr.buyer] for tr in engine.fcfs(w, sc, seed))
    assert late > 0


def test_reproducible_with_timing():
    sc = Scenario(n_buyers=40, n_sellers=40, n_types=3, bundle_share=0.4, bundle_size=2,
                  n_periods=5, patience=2, decay=0.8, batch_interval=2)
    for name, mech in MECHS.items():
        a, b = make_world(sc, 7), make_world(sc, 7)
        assert mech(a, sc, 7) == mech(b, sc, 7), name
