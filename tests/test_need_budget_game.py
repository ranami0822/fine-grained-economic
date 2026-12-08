"""sim/need_budget_game.py のテスト（plan.md の H）。"""
import itertools

import numpy as np
import pytest

from sim.need_budget_game import ROUTINE, allocate, best_deviation, deviation_declaration, truthful, utilities


def _grid_best_gain(d, dhat, i, budget, G):
    """格子の総当たり（独立な検査）。予算ありは Σ=1 の格子、予算なしは [0,1]^K の格子。"""
    n, K = d.shape
    u0 = utilities(d, allocate(dhat))[i]
    best = 0.0
    pts = itertools.product(range(G + 1), repeat=K)
    for p in pts:
        x = np.array(p, dtype=float) / G
        if budget and abs(x.sum() - 1.0) > 1e-12:
            continue
        dev = dhat.copy(); dev[i] = x
        best = max(best, utilities(d, allocate(dev))[i] - u0)
    return best


@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_exact_gain_matches_and_bounds_grid_search(budget, seed):
    rng = np.random.default_rng(seed)
    d = rng.uniform(size=(3, 3))
    dh = truthful(d, budget)
    for i in range(3):
        exact = best_deviation(d, dh, i, budget)["gain"]
        grid = _grid_best_gain(d, dh, i, budget, 40)
        assert grid <= exact + 1e-9                       # 格子は厳密な最大を超えない（厳密な値は下のテストで格子と照らす）


def test_grid_reaches_exact_on_fine_grid_two_by_two():
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(30):
        d = rng.uniform(size=(2, 2))
        for budget in (False, True):
            dh = truthful(d, budget)
            for i in range(2):
                exact = best_deviation(d, dh, i, budget)["gain"]
                grid = _grid_best_gain(d, dh, i, budget, 400)
                assert grid == pytest.approx(exact, abs=1e-12) or grid < exact  # 格子が届かないのは境界のすぐ近くだけ
                hits += int(abs(grid - exact) < 1e-12)
    assert hits >= 100   # ほとんどの場合、細かい格子は厳密な値に一致する


def test_budget_two_by_two_cannot_take_both():
    d = np.array([[0.9, 0.8], [0.1, 0.2]])
    dh = truthful(d, True)
    # 予算ありでは、相手の割合の和が 1 なので、両方は取れない
    r = best_deviation(d, dh, 1, True)
    assert len(r["S"]) <= 1
    r0 = best_deviation(d, truthful(d, False), 1, False)  # 予算なしでは全部取れる
    assert r0["S"] == (0, 1) and r0["gain"] == pytest.approx(0.3)


def test_deviation_declaration_is_feasible_and_wins_exactly_S():
    rng = np.random.default_rng(3)
    d = rng.uniform(size=(4, 3))
    dh = truthful(d, True)
    m = dh[1:].max(axis=0)
    for S in [(0,), (1, 2)]:
        if m[list(S)].sum() < 1:
            x = deviation_declaration(m, S, True)
            assert x.sum() == pytest.approx(1.0) and np.all(x >= 0)
            dev = dh.copy(); dev[0] = x
            assert set(np.flatnonzero(allocate(dev) == 0)) == set(S)


def test_harm_is_recomputed_independently():
    rng = np.random.default_rng(11)
    d = rng.uniform(size=(4, 3))
    dh = truthful(d, False)
    r = best_deviation(d, dh, 2, False)
    u0 = utilities(d, allocate(dh))
    dev = dh.copy(); dev[2] = 1.0
    u1 = utilities(d, allocate(dev))
    assert r["harm"] == pytest.approx(np.delete(u0 - u1, 2).sum())


# ---- plan.md H-5：ルーティンの予算（Σd̂ = 本人の真の需要の総量） ----

def _grid_best_gain_total(d, dhat, i, total, G):
    n, K = d.shape
    u0 = utilities(d, allocate(dhat))[i]
    best = 0.0
    for p in itertools.product(range(G + 1), repeat=K):
        if sum(p) != G:
            continue
        x = np.array(p, dtype=float) / G * total
        dev = dhat.copy(); dev[i] = x
        best = max(best, utilities(d, allocate(dev))[i] - u0)
    return best


def test_routine_budget_honest_allocation_equals_no_budget_truth():
    rng = np.random.default_rng(5)
    d = rng.uniform(size=(5, 3))
    assert np.array_equal(allocate(truthful(d, ROUTINE)), allocate(truthful(d, 0)))


def test_routine_budget_exact_gain_matches_fine_grid():
    rng = np.random.default_rng(9)
    hits = 0
    for _ in range(30):
        d = rng.uniform(size=(2, 2))
        dh = truthful(d, ROUTINE)
        for i in range(2):
            exact = best_deviation(d, dh, i, ROUTINE)["gain"]
            grid = _grid_best_gain_total(d, dh, i, d[i].sum(), 400)
            assert grid <= exact + 1e-9
            hits += int(abs(grid - exact) < 1e-12)
    assert hits >= 50


def test_routine_budget_cannot_exceed_own_total():
    d = np.array([[0.3, 0.3], [0.9, 0.9]])   # 総量 0.6 の人は、相手（0.9）にどちらの種類でも勝てない
    r = best_deviation(d, truthful(d, ROUTINE), 0, ROUTINE)
    assert r["gain"] == 0.0
