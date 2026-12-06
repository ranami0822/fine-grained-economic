import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from sim import engine, mechanisms
from sim.evaluate import evaluate, optimum
from sim.market import efficient_matching, make_market
from sim.metrics import evaluate as legacy_evaluate
from sim.scenario import AXES, Scenario, active_axes, axis_is_off, axis_names
from sim.solve import Bid, solve_exact
from sim.world import make_world

SIZES = [(60, 60), (80, 50)]
SEEDS = range(5)
LEGACY = {
    "fcfs": mechanisms.fcfs,
    "pay_order": mechanisms.pay_order,
    "coarse_posted": mechanisms.coarse_posted,
}
NEW = {"fcfs": engine.fcfs, "pay_order": engine.pay_order,
       "coarse_posted": engine.coarse_posted, "intent": engine.intent}


def _same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


# --- §8-1 すべての軸が切なら既存と完全一致（浮動小数もビット単位で） ---

@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_world_equivalent_to_legacy_market(size, seed):
    m = make_market(*size, seed)
    w = make_world(Scenario(n_buyers=size[0], n_sellers=size[1]), seed)
    for new, old in [(w.v, m.v), (w.b, m.b), (w.t[:, 0], m.t), (w.lam, m.lam),
                     (w.c, m.c), (w.s[:, 0], m.s)]:
        assert np.array_equal(new, old)
    assert w.spec_dims == 1 and not w.hard.any()
    assert np.array_equal(w.gain_matrix(), m.gain_matrix())


@pytest.mark.parametrize("name", list(LEGACY))
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_mechanism_equivalent_to_legacy(name, size, seed):
    sc = Scenario(n_buyers=size[0], n_sellers=size[1])
    m = make_market(*size, seed)
    w = make_world(sc, seed)
    old = LEGACY[name](m, seed=seed)
    new = NEW[name](w, sc, seed)
    assert [(tr.buyer, tr.items[0], tr.price) for tr in new] == old
    assert all(len(tr.items) == 1 and tr.period == 0 for tr in new)
    r_old = legacy_evaluate(m, old)
    r_new = evaluate(w, sc, new)
    for k, v in r_old.items():
        assert _same(r_new[k], v), k


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_optimum_equivalent_to_efficient_matching(size, seed):
    w = make_world(Scenario(n_buyers=size[0], n_sellers=size[1]), seed)
    m = make_market(*size, seed)
    assert optimum(w) == [(i, (j,)) for i, j in efficient_matching(m)]


def test_new_metrics_at_baseline():
    sc = Scenario()
    w = make_world(sc, 0)
    r = evaluate(w, sc, engine.fcfs(w, sc, 0))
    assert r["gross_surplus"] == r["surplus"]
    assert r["declare_cost_total"] == r["privacy_cost_total"] == r["solver_cost_total"] == 0.0
    assert r["hard_violations"] == 0.0
    assert r["participation_rate"] == 1.0
    assert math.isnan(r["bundle_trade_rate"])


# --- §8-4 軸1・2の組み合わせで、取引の妥当性と効率 ---

AXIS12 = [dict(pref_concentration=k, lam_spread=sp, margin_shift=ms, spec_dims=d, hard_share=h)
          for k, sp, ms, d, h in itertools.product([0.0, 0.7], [1.0, 0.3], [0.0, 0.5],
                                                   [1, 3], [0.0, 0.5])]


@pytest.mark.parametrize("params", AXIS12, ids=lambda p: "-".join(f"{v}" for v in p.values()))
@pytest.mark.parametrize("seed", [0, 1])
def test_axis12_trades_are_valid(params, seed):
    sc = Scenario(n_buyers=50, n_sellers=40, **params)
    w = make_world(sc, seed)
    budget_opt = _budget_feasible_optimum(w)
    for name, mech in NEW.items():
        trades = mech(w, sc, seed)
        assert len({tr.buyer for tr in trades}) == len(trades), name
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        assert all(tr.price <= w.b[tr.buyer] + 1e-12 for tr in trades), name
        r = evaluate(w, sc, trades)
        assert r["efficiency"] <= 1.0 + 1e-9, name
        if name == "intent":
            # 中央の厳密解・正確な宣言：予算を守れる組の中の最適に一致し、使えない品は渡さない。
            # 予算を見ない最適との比（efficiency）は、費用が予算を超える組を除く分だけ 1 を下回る（§5）。
            assert r["surplus"] >= budget_opt * (1 - 1e-9)
            assert r["hard_violations"] == 0.0
            assert all(w.c[tr.items[0]] <= tr.price for tr in trades)


def _budget_feasible_optimum(w):
    bids = [bd for bd in w.bids() if w.c[bd.items[0]] <= w.b[bd.buyer]]
    return sum(bids[k].surplus for k in solve_exact(bids, w.n_buyers, w.n_sellers))


def test_hard_violation_has_zero_value():
    sc = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, hard_share=1.0, hard_tol=0.1)
    w = make_world(sc, 0)
    ok = w.feasible_matrix()
    assert w.hard.all() and (~ok).any() and ok.any()
    i, j = map(int, np.argwhere(~ok)[0])
    assert w.value_matrix()[i, j] == 0.0
    assert w.gain_matrix()[i, j] == -w.c[j]
    r = evaluate(w, sc, [engine.Trade(i, (j,), 0.3, 0)])
    assert r["hard_violations"] == 1.0
    assert r["gross_surplus"] == -w.c[j]
    assert r["buyer_utility_mean"] == pytest.approx(-0.3 / w.n_buyers)
    # 先着順・支払額順の買い手は仕様を全部見るので、使えない品は買わない
    for mech in (engine.fcfs, engine.pay_order):
        assert all(ok[tr.buyer, tr.items[0]] for tr in mech(w, sc, 0))


def test_hard_dimension_has_no_penalty():
    sc = Scenario(n_buyers=20, n_sellers=20, spec_dims=1, hard_share=1.0, hard_tol=1.0)
    w = make_world(sc, 3)
    # τ=1 なら全部の品が使え、必須の次元は不満の項を持たないので価値は v そのもの
    assert np.array_equal(w.value_matrix(), np.broadcast_to(w.v[:, None], (20, 20)))


# --- §8-5 再現性と、軸ごとの乱数列の独立 ---

def test_reproducible_for_seed():
    sc = Scenario(n_buyers=40, n_sellers=40, pref_concentration=0.3, lam_spread=0.5,
                  margin_shift=0.2, spec_dims=3, hard_share=0.4)
    for name, mech in NEW.items():
        a, b = make_world(sc, 7), make_world(sc, 7)
        for f in ("v", "b", "t", "w", "hard", "c", "s"):
            assert np.array_equal(getattr(a, f), getattr(b, f))
        assert mech(a, sc, 7) == mech(b, sc, 7)
        assert evaluate(a, sc, mech(a, sc, 7)).keys() == evaluate(b, sc, mech(b, sc, 7)).keys()


@pytest.mark.parametrize("seed", [0, 4])
def test_axis2_does_not_change_dim0_or_axis1_values(seed):
    base = Scenario(n_buyers=40, n_sellers=30, pref_concentration=0.4, lam_spread=0.6,
                    margin_shift=0.3)
    w1 = make_world(base, seed)
    w2 = make_world(replace(base, spec_dims=4, hard_share=0.5), seed)
    for f in ("v", "b", "c"):
        assert np.array_equal(getattr(w1, f), getattr(w2, f))
    for f in ("t", "w", "s"):
        assert np.array_equal(getattr(w1, f)[:, 0], getattr(w2, f)[:, 0])


@pytest.mark.parametrize("seed", [0, 4])
def test_axis1_does_not_change_axis2_draws(seed):
    base = Scenario(n_buyers=40, n_sellers=30, spec_dims=3, hard_share=0.5)
    w1 = make_world(base, seed)
    w2 = make_world(replace(base, pref_concentration=0.5, margin_shift=0.4), seed)
    assert np.array_equal(w1.s, w2.s)
    assert np.array_equal(w1.hard, w2.hard)
    assert np.array_equal(w1.t[:, 1:], w2.t[:, 1:])
    assert np.array_equal(w1.w, w2.w)


def test_hard_share_does_not_change_extra_dims():
    base = Scenario(n_buyers=40, n_sellers=30, spec_dims=3)
    w1 = make_world(base, 2)
    w2 = make_world(replace(base, hard_share=0.5), 2)
    for f in ("t", "w", "s"):
        assert np.array_equal(getattr(w1, f), getattr(w2, f))


# --- 軸の一覧と、未実装の軸 ---

def test_axis_listing():
    assert axis_names() == ("pref_margin", "spec_dims", "bundle", "timing",
                            "declare", "privacy", "solvers")
    assert all(axis_is_off(Scenario(), a) for a in axis_names())
    assert active_axes(Scenario(lam_spread=0.5, spec_dims=2)) == ("pref_margin", "spec_dims")
    assert Scenario().patience is None


UNIMPLEMENTED = [("bundle", dict(bundle_share=0.5, n_types=2)), ("timing", dict(n_periods=3)),
                 ("timing", dict(patience=1)), ("declare", dict(declare_noise=0.1)),
                 ("privacy", dict(privacy_cost_mean=0.2)), ("solvers", dict(n_solvers=2))]


@pytest.mark.parametrize("axis,params", UNIMPLEMENTED)
def test_unimplemented_axis_raises(axis, params):
    sc = Scenario(n_buyers=10, n_sellers=10, **params)
    with pytest.raises(NotImplementedError, match=axis):
        make_world(sc, 0)
    w = make_world(Scenario(n_buyers=10, n_sellers=10), 0)
    for mech in NEW.values():
        with pytest.raises(NotImplementedError, match=axis):
            mech(w, sc, 0)
    assert set(params) <= set(AXES[axis])


def test_solve_exact_rejects_bundles_and_ignores_nonpositive():
    assert solve_exact([Bid(0, (0,), -1.0), Bid(1, (0,), 2.0)], 2, 1) == [1]
    with pytest.raises(NotImplementedError):
        solve_exact([Bid(0, (0, 1), 1.0)], 1, 2)
