import itertools

import numpy as np
import pytest

from sim.need_cat import (CatScenario, CatWorld, allocate, boosted, calibrate, fcfs, infer, make_world,
                          need_met, run_one, tokens)


def _brute(world: CatWorld, need: np.ndarray) -> float:
    """全探索：各カテゴリで、品の一つずつ（重複あり）を買い手に割り当てる全通り（一人一つまで）。"""
    n, K = need.shape
    best_total = 0.0
    for k in range(K):
        sel = np.flatnonzero(world.seller_cat == k)
        cols = np.repeat(sel, world.units[sel])
        best = 0.0
        for m in range(0, min(n, len(cols)) + 1):
            for buyers in itertools.permutations(range(n), m):
                for items in itertools.combinations(range(len(cols)), m):
                    v = sum(need[b, k] * world.f[b, cols[c]] for b, c in zip(buyers, items))
                    best = max(best, v)
        best_total += best
    return best_total


@pytest.mark.parametrize("seed", range(5))
def test_allocation_is_optimal_on_tiny_worlds(seed):
    sc = CatScenario(n_buyers=4, n_cat=2, sellers_per_cat=2, scarcity=0.5)
    w = make_world(sc, seed)
    need = np.random.default_rng(seed).uniform(0.05, 1, size=w.d.shape)
    a = allocate(w, need)
    i, k = np.nonzero(a >= 0)
    got = float((need[i, k] * w.f[i, a[i, k]]).sum())
    assert got == pytest.approx(_brute(w, need))


def test_allocation_respects_capacity_and_one_per_category():
    sc = CatScenario()
    w = make_world(sc, 0)
    a = allocate(w, w.d)
    used = np.bincount(a[a >= 0], minlength=len(w.units))
    assert (used <= w.units).all() and used.sum() == w.units.sum()
    for k in range(sc.n_cat):
        assert (w.seller_cat[a[a[:, k] >= 0, k]] == k).all()


def test_tokens_and_boost():
    w = make_world(CatScenario(), 1)
    assert np.allclose(tokens(w, "honest").sum(axis=1), 1.0)
    c = tokens(w, "concentrate")
    assert (c.sum(axis=1) == 1).all() and (c.argmax(axis=1) == w.d.argmax(axis=1)).all()
    dh = infer(w, calibrate(CatScenario(), 1))
    b = boosted(dh, c, 0.3)
    assert (b <= 1).all() and (b >= dh).all() and np.allclose(boosted(dh, tokens(w, "none"), 0.3), dh)


def test_shares_are_at_most_one_and_truth_upper_bounds_everything():
    rows = run_one(CatScenario(), 2)
    assert all(r["share"] <= 1 + 1e-9 for r in rows)
    io = next(r["share"] for r in rows if r["strategy"] == "infer_only")
    assert io < 1.0   # 推し量りに雑音があるので最適より下（空振りでない確認）


def test_spike_draws_do_not_change_the_base_world():
    a, b = make_world(CatScenario(p_spike=0.0), 3), make_world(CatScenario(p_spike=0.2), 3)
    assert np.allclose(a.label, b.label) and np.allclose(a.f, b.f)
    assert (b.d >= a.d - 1e-12).all() and (b.d > a.d + 1e-12).any()


def test_fcfs_is_feasible():
    w = make_world(CatScenario(), 4)
    a = fcfs(w, 4)
    used = np.bincount(a[a >= 0], minlength=len(w.units))
    assert (used <= w.units).all()


def test_metric_optima_bound_all_strategies_and_m2_ignores_fit():
    from sim.need_cat import metric_optima, metrics, run_j1_one
    sc = CatScenario()
    rows = run_j1_one(sc, 5, mix=True)
    for r in rows:
        for m in ("share_m1", "share_m2", "share_m3"):
            assert r[m] <= 1 + 1e-9
    w = make_world(sc, 5)
    a = allocate(w, w.d, use_fit=False)
    # m2 の最適：各カテゴリで真の需要の上位（品の数だけ）の和
    top = sum(np.sort(w.d[:, k])[::-1][: w.units[w.seller_cat == k].sum()].sum() for k in range(sc.n_cat))
    assert metrics(w, a)["m2"] == pytest.approx(top)
    assert metric_optima(w)["m2"] == pytest.approx(top)


def test_mixed_tokens_nested_and_endpoints():
    from sim.need_cat import mixed_tokens
    w = make_world(CatScenario(), 6)
    full = tokens(w, "concentrate")
    assert np.allclose(mixed_tokens(w, 6, 1.0), full) and np.allclose(mixed_tokens(w, 6, 0.0), 0)
    a, b = mixed_tokens(w, 6, 0.25), mixed_tokens(w, 6, 0.5)
    assert ((a > 0) <= (b > 0)).all() and int((a.sum(1) > 0).sum()) == 30


def test_resid_calibration_matches_plain_coefficients_and_grows_with_noise():
    from sim.need_cat import calibrate_with_resid
    c0 = calibrate(CatScenario(sigma=0.3), 7)
    c1, s1 = calibrate_with_resid(CatScenario(sigma=0.3), 7)
    _, s0 = calibrate_with_resid(CatScenario(sigma=0.1, p_spike=0.0), 7)
    assert np.allclose(c0, c1) and s0 < s1


def test_token_shift_calibration_signs_and_application():
    from sim.need_cat import boosted_shift, calibrate_token_shift
    sc = CatScenario(sigma=0.3, p_spike=0.2)
    coef = calibrate(sc, 8)
    bt, bn = calibrate_token_shift(sc, 8, coef)
    assert bt > 0 > bn   # いちばん要るカテゴリは推し量りが低く出て、他は高く出る（選び出しの効果）
    w = make_world(sc, 8)
    dh = infer(w, coef)
    t = tokens(w, "concentrate")
    t[:10] = 0   # 使わない人は変わらない
    out = boosted_shift(dh, t, bt, bn)
    assert np.allclose(out[:10], dh[:10])
    assert (out[10:][t[10:] == 1] >= dh[10:][t[10:] == 1]).all()


def test_declared_raw_equals_truth_without_noise():
    from sim.need_cat import declared_raw
    sc = CatScenario(sigma=0.0)
    w = make_world(sc, 9)
    assert np.allclose(declared_raw(w, sc, 9), np.clip(w.d, 0.05, 1))


def test_noisy_fit_zero_is_identity_and_noise_changes_only_allocation_input():
    from sim.need_cat import noisy_fit_world
    w = make_world(CatScenario(), 10)
    assert np.allclose(noisy_fit_world(w, 10, 0.0).f, w.f)
    wn = noisy_fit_world(w, 10, 0.5)
    assert not np.allclose(wn.f, w.f) and np.allclose(wn.d, w.d) and (wn.f >= 0).all() and (wn.f <= 1).all()
