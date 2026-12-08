"""履歴（複数期）の模型 sim/need_hist.py のテスト。仮説と導出：research/stage2-liars/plan.md の G-16。"""
import numpy as np
import pytest

from sim.need import NeedScenario, make_need_world
from sim.need_decl import DeclScenario, make_context
from sim.need_hist import (HIST_STREAM, _h7_task, _min_shift, history_context, hist_calibration, noise_matrix, smoothed_behav)

DSC = DeclScenario()


def _ewma(d_sched, shift, z, sigma, lam):
    b = d_sched + sigma * z + shift
    out = b[0].copy()
    for t in range(1, len(b)):
        out = lam * out + (1 - lam) * b[t]
    return out


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.75])
def test_mesa_smoothing_matches_independent_ewma(lam):
    rng = np.random.default_rng(1)
    T, n = 6, 12
    d = rng.uniform(0.1, 1, n)
    d_sched = np.tile(d, (T, 1)); d_sched[-1, 3] = 0.9
    shift = rng.uniform(0, 0.3, (T, n))
    z = rng.standard_normal((T, n))
    got = smoothed_behav(d, z, DSC, lam, shift, d_sched)
    assert np.allclose(got, _ewma(d_sched, shift, z, DSC.sigma_behav, lam), atol=1e-12)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.75])
def test_one_period_shift_acts_as_one_minus_lambda_and_persistent_shift_acts_in_full(lam):
    """G-16 の導出の核：最終期だけのずらしは (1−λ)δ、T 期すべてのずらしは δ だけ b̄ を動かす。"""
    rng = np.random.default_rng(2)
    T, n, dl = 8, 10, 0.4
    d = rng.uniform(0.1, 1, n)
    z = rng.standard_normal((T, n))
    base = smoothed_behav(d, z, DSC, lam)
    one = np.zeros((T, n)); one[T - 1, 4] = dl
    allp = np.zeros((T, n)); allp[:, 4] = dl
    assert smoothed_behav(d, z, DSC, lam, one)[4] - base[4] == pytest.approx((1 - lam) * dl, abs=1e-12)
    assert smoothed_behav(d, z, DSC, lam, allp)[4] - base[4] == pytest.approx(dl, abs=1e-12)
    others = np.delete(np.arange(n), 4)
    assert np.allclose(smoothed_behav(d, z, DSC, lam, one)[others], base[others])  # 他の人は動かない


def test_lambda_zero_uses_only_last_period():
    sc = NeedScenario(n_buyers=30, n_sellers=10)
    w = make_need_world(sc, 1)
    ctx = make_context(w, sc, DSC, 1)
    cal = hist_calibration(sc, DSC, 1, 0.0, 5, ctx.cal)
    h = history_context(w, DSC, 1, 0.0, 5, ctx, cal)
    z_last = noise_matrix(1, HIST_STREAM, 5, w.n_buyers)[-1]
    assert np.allclose(h.obs.behav, w.d + DSC.sigma_behav * z_last)
    assert np.array_equal(h.obs.label, ctx.obs.label)


def test_calibration_slope_grows_with_smoothing():
    """平滑で雑音が減ると、較正の傾き β（行動の指標の係数）は大きくなる（減衰が減る）。"""
    sc = NeedScenario(n_buyers=30, n_sellers=10)
    w = make_need_world(sc, 4)
    ctx = make_context(w, sc, DSC, 4)
    b0 = hist_calibration(sc, DSC, 4, 0.0, 10, ctx.cal).coef_both[-1]
    b75 = hist_calibration(sc, DSC, 4, 0.75, 10, ctx.cal).coef_both[-1]
    assert b75 > b0


def test_min_shift_bisection():
    d, n = _min_shift(lambda x: x >= 0.37)
    assert 0.37 <= d <= 0.37 + 0.011 and n >= 2
    assert _min_shift(lambda x: False) == (float("inf"), 1)
    assert _min_shift(lambda x: True)[0] <= 0.011


def test_task_smoke_and_row_kinds():
    p = {"rho": 0.0, "n_buyers": 40, "n_sellers": 15, "T": 4, "lam": 0.5}
    rows = _h7_task((p, 3))
    kinds = {r["kind"] for r in rows}
    assert {"level", "p1", "p2"} <= kinds
    p1 = [r for r in rows if r["kind"] == "p1"]
    assert p1 and all(r["delta_flip"] > 0 for r in p1)          # 基準で受け取れない人は、δ=0 では受け取れない
    p2 = [r for r in rows if r["kind"] == "p2"]
    assert len(p2) == 12 and all(r["delta"] in (0.1, 0.3, 0.5) for r in p2)
