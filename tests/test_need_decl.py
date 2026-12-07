"""段階2 本流（sim/need_decl.py）のテスト。仮説と判断：research/stage2-liars/plan.md の E。"""
import numpy as np
import pytest

from sim.need import NeedScenario, allocate, make_need_world, need_solver
from sim.need_decl import (A_LIES, FORM_A, FORM_B, FORM_B_LOW, FORM_C, FORM_TRUTH, D_MIN,
                           DeclScenario, Form, Observables, buyer_outcomes, declared_world, deviation_rows,
                           draw_need_asset, evaluate, flat_solver, infer_need, make_calibration, make_context,
                           pick_focal, solve_form)

SC = NeedScenario(n_buyers=30, n_sellers=20)
DSC = DeclScenario()


def _setup(seed, sc=SC, dsc=DSC):
    w = make_need_world(sc, seed)
    return w, make_context(w, sc, dsc, seed)


# ---- 対照：雑音ゼロ・真実の申告なら段階1と同じ ----

@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("form", [FORM_TRUTH, FORM_A])
def test_truthful_zero_noise_reproduces_need_solver(seed, form):
    w, ctx = _setup(seed)
    r0 = need_solver(w, SC, seed)
    r1 = solve_form(w, SC, DSC, seed, form, ctx)
    assert np.array_equal(r0.assign, r1.assign)
    assert np.allclose(r0.price, r1.price, atol=0, rtol=0)
    assert np.allclose(r0.payout, r1.payout, atol=0, rtol=0)


@pytest.mark.parametrize("seed", range(3))
def test_copula_helper_matches_world(seed):
    sc = NeedScenario(n_buyers=25, n_sellers=5, need_asset_corr=-0.5, asset_sigma=1.3)
    w = make_need_world(sc, seed)
    d, A = draw_need_asset(np.random.default_rng([seed, 20]), 25, -0.5, 1.3)
    assert np.array_equal(d, w.d) and np.array_equal(A, w.A)


def test_observables_do_not_change_world_and_noise_z_is_independent_of_sigma():
    w0 = make_need_world(SC, 3)
    w, ctx = _setup(3)
    assert np.array_equal(w0.d, w.d) and np.array_equal(w0.A, w.A)
    ctx2 = make_context(w, SC, DeclScenario(sigma_d=0.4, sigma_A=1.0), 3)
    assert np.array_equal(ctx.zd, ctx2.zd) and np.array_equal(ctx.zA, ctx2.zA)
    assert np.array_equal(ctx.obs.label, ctx2.obs.label)


def test_declared_noise_scales_and_is_clipped():
    dsc = DeclScenario(sigma_d=0.4, sigma_A=0.5)
    w, ctx = _setup(1, dsc=dsc)
    dw = declared_world(w, SC, dsc, FORM_A, ctx)
    assert dw.d.min() >= D_MIN and dw.d.max() <= 1.0
    assert np.allclose(dw.A, w.A * np.exp(0.5 * ctx.zA))
    assert np.allclose(dw.cap, SC.cap_frac * dw.A)


def test_inference_not_manipulable_by_declaration_lies_but_by_behaviour():
    w, ctx = _setup(2)
    base = declared_world(w, SC, DSC, FORM_B, ctx)
    lied = declared_world(w, SC, DSC, FORM_B, ctx, q=np.ones(w.n_buyers))  # q は infer では効かない
    assert np.array_equal(base.d, lied.d)
    shift = np.zeros(w.n_buyers)
    shift[0] = 0.5
    moved = declared_world(w, SC, DSC, FORM_B, ctx, shift=shift)
    assert moved.d[0] > base.d[0] and np.array_equal(moved.d[1:], base.d[1:])


def test_calibration_ordering_label_only_worse_than_label_and_behaviour():
    sc = NeedScenario(n_buyers=10, n_sellers=5)
    rl, rb = [], []
    for s in range(10):
        c = make_calibration(sc, DeclScenario(n_cal=400), s)
        rl.append(c.rmse_label)
        rb.append(c.rmse_both)
    assert np.mean(rb) < np.mean(rl)


# ---- 保存則と帰属 ----

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("form", [FORM_A, FORM_B, FORM_C])
def test_conservation_paid_equals_received(seed, form):
    w, ctx = _setup(seed)
    r = solve_form(w, SC, DSC, seed, form, ctx)
    assert abs(r.price.sum() - r.payout.sum()) < 1e-9


@pytest.mark.parametrize("seed", range(3))
def test_attribution_total_wealth_change_is_zero_and_harm_equals_minus_gain_if_allocation_unchanged(seed):
    """保存則は誰に帰属したかの誤りを見つけられない（二重払いの前例）ので、帰属の恒等式を別に確かめる。
    (1) 買い手の豊かさの変化の合計 + 売り手の（受け取った額 − 売った費用）の合計は、嘘の前後で等しい（お金が
        どこかに消えない・湧かない）。(2) 配り先が変わらない嘘では、嘘をついた人の得 = 他の買い手の損の合計。"""
    w, ctx = _setup(seed)
    f = w.fit_matrix()
    focal = pick_focal(w, seed, per_quartile=1)
    rows = deviation_rows(w, SC, DSC, seed, FORM_A, ctx, focal, A_LIES)
    assert any(r["n_changed"] == 0 and r["G_w"] != 0 for r in rows)
    for r in rows:
        if r["n_changed"] == 0:
            assert abs(r["harm_others"] + r["G_w"]) < 1e-9
    # (1) 一つの嘘について、売り手側まで含めて直接確かめる
    n = w.n_buyers
    a1 = np.ones(n)
    a1[focal[-1]] = 0.1
    r0 = solve_form(w, SC, DSC, seed, FORM_A, ctx)
    r1 = solve_form(w, SC, DSC, seed, FORM_A, ctx, a=a1)
    def total(res):
        wb, _ = buyer_outcomes(w, res, f)
        return wb.sum() + (res.payout - res.sold * w.c).sum()
    assert abs(total(r0)) < 1e-9 and abs(total(r1)) < 1e-9


@pytest.mark.parametrize("seed", range(3))
def test_control_deviation_to_the_reference_is_exactly_zero(seed):
    w, ctx = _setup(seed)
    focal = pick_focal(w, seed, per_quartile=1)
    for ref in ((1.0, 0.0), (0.5, 0.5)):
        rows = deviation_rows(w, SC, DSC, seed, FORM_A, ctx, focal, [(ref[0], ref[1], 0.0)], ref)
        assert all(r["G_w"] == 0.0 and r["G_need"] == 0.0 and r["harm_others"] == 0.0 for r in rows)


def test_a_rich_winner_gains_from_shrinking_assets_and_it_is_not_vacuous():
    """対照が自明（常に 0）でないこと：真実から資産を小さく申告すると、受け取る豊かな買い手は得をする。"""
    gains = []
    for seed in range(4):
        w, ctx = _setup(seed)
        rich = np.flatnonzero(w.A >= np.quantile(w.A, 0.75))
        for r in deviation_rows(w, SC, DSC, seed, FORM_A, ctx, rich[:3], [(0.25, 0.0, 0.0)]):
            if r["won_ref"] and r["won_dev"] and r["n_changed"] == 0:
                gains.append(r["G_w"])
    assert gains and min(gains) > 0


# ---- 候補 C（偽の通貨の予算・費用一律） ----

@pytest.mark.parametrize("seed", range(3))
def test_flat_candidate_prices_at_cost_and_respects_true_cap(seed):
    w, _ = _setup(seed)
    r = flat_solver(w, w.d)
    win = r.assign >= 0
    assert np.array_equal(r.price[win], w.c[r.assign[win]])
    assert np.all(r.price <= w.cap + 1e-12)
    assert np.all(r.sold <= w.k)


@pytest.mark.parametrize("seed", range(3))
def test_flat_budget_auction_equals_need_times_fit_maximisation_when_all_can_afford(seed):
    """予算が需要度に比例し、入札が予算×合い具合なら、配り先は 需要度×合い具合 の最大化と同じ値になる
    （お金の制約を外した allocate と目的の値が等しい）。払えない品を除く制約が無いときの確認。"""
    w, _ = _setup(seed)
    from dataclasses import replace
    rich = replace(w, cap=np.full(w.n_buyers, 100.0))
    r = flat_solver(rich, rich.d)
    f = rich.fit_matrix()
    win = np.flatnonzero(r.assign >= 0)
    val = float((rich.d[win] * f[win, r.assign[win]]).sum())
    a = allocate(rich, funding=False)
    ia = np.flatnonzero(a >= 0)
    assert val == pytest.approx(float((rich.d[ia] * f[ia, a[ia]]).sum()), rel=1e-9)


# ---- 評価は真の世界で ----

def test_evaluate_counts_prices_above_true_cap():
    sc = NeedScenario(n_buyers=40, n_sellers=20)
    dsc = DeclScenario(sigma_A=1.0)
    total = 0
    for seed in range(6):
        w, ctx = _setup(seed, sc, dsc)
        r = solve_form(w, sc, dsc, seed, FORM_A, ctx)
        m = evaluate(w, sc, r, seed)
        total += m["cap_exceed_n"]
        assert (m["buyers_ok"] == 1) == (m["cap_exceed_n"] == 0)
    assert total > 0
    w, ctx = _setup(0, sc, DSC)
    assert evaluate(w, sc, solve_form(w, sc, DSC, 0, FORM_A, ctx), 0)["cap_exceed_n"] == 0


def test_collect_target_is_refused():
    sc = NeedScenario(n_buyers=10, n_sellers=5, collect="target")
    w = make_need_world(sc, 0)
    ctx = make_context(w, sc, DSC, 0)
    with pytest.raises(ValueError):
        solve_form(w, sc, DSC, 0, FORM_A, ctx)


def test_form_validation():
    with pytest.raises(ValueError):
        Form("declared", "nope")
    with pytest.raises(ValueError):
        DeclScenario(sigma_d=-0.1)


def test_band_low_never_overstates_assets_of_calibration_like_people_and_exceeds_cap_less_than_band_median():
    """事後の追加 B_low：区分の代表値を下限にすると、中央値より払える上限の超過が少ない。"""
    sc = NeedScenario(n_buyers=60, n_sellers=60)
    over_med = over_low = 0
    for seed in range(5):
        w, ctx = _setup(seed, sc)
        for form, name in ((FORM_B, "med"), (FORM_B_LOW, "low")):
            r = solve_form(w, sc, DSC, seed, form, ctx)
            n_over = evaluate(w, sc, r, seed)["cap_exceed_n"]
            if name == "med":
                over_med += n_over
            else:
                over_low += n_over
    assert over_med > 0 and over_low < over_med
    assert np.all(make_calibration(sc, DSC, 0).reps_low <= make_calibration(sc, DSC, 0).reps)
