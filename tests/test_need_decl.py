"""段階2 本流（sim/need_decl.py）のテスト。仮説と判断：research/stage2-liars/plan.md の E。"""
from dataclasses import replace

import numpy as np
import pytest

from sim.need import NeedScenario, allocate, make_need_world, need_solver
from sim.need_decl import (A_LIES, FORM_A, FORM_B, FORM_B_LOW, FORM_C, FORM_TRUTH, D_MIN,
                           DeclScenario, Form, Observables, buyer_outcomes, declared_world, deviation_rows,
                           draw_need_asset, evaluate, flat_solver, infer_need, make_calibration, make_context,
                           pick_focal, predicted_asset_lie_price, solve_form, min_shift_to_win)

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


# ---- 独立レビューの指摘への対応（テストの穴） ----

def test_band_form_asset_lie_changes_price_only_when_it_crosses_a_band():
    """候補 B の資産の嘘：区分を跨ぐ申告では価格が変わり、跨がない申告では結果が厳密に同じ（レビュー指摘1）。"""
    crossed = same = 0
    for seed in range(4):
        w, ctx = _setup(seed)
        band = np.searchsorted(ctx.cal.edges, w.A, side="right")
        for i in range(w.n_buyers):
            r0 = solve_form(w, SC, DSC, seed, FORM_B, ctx)
            if r0.assign[i] < 0:
                continue
            for a in (0.99, 0.1):
                a_vec = np.ones(w.n_buyers)
                a_vec[i] = a
                new_band = np.searchsorted(ctx.cal.edges, w.A[i] * a, side="right")
                if new_band == band[i] and a == 0.99:
                    r1 = solve_form(w, SC, DSC, seed, FORM_B, ctx, a=a_vec)
                    assert np.array_equal(r0.assign, r1.assign) and np.array_equal(r0.price, r1.price)
                    same += 1
                elif new_band < band[i]:
                    r1 = solve_form(w, SC, DSC, seed, FORM_B, ctx, a=a_vec)
                    if r1.assign[i] >= 0:
                        assert r1.price[i] < r0.price[i]
                        crossed += 1
            if same >= 3 and crossed >= 3:
                break
        if same >= 3 and crossed >= 3:
            break
    assert same >= 3 and crossed >= 3


def test_need_gain_uses_true_need_and_fit_of_the_new_item():
    """G_need = d_i（真の値）× f_ij（受け取った品との合い具合）の差（レビュー指摘2）。
    基準で受け取れない買い手が q=1 で受け取れたとき、G_need = d_i·f_ij になる。"""
    sc = NeedScenario(n_buyers=40, n_sellers=10)
    hits = 0
    for seed in range(6):
        w = make_need_world(sc, seed)
        ctx = make_context(w, sc, DSC, seed)
        f = w.fit_matrix()
        res0 = solve_form(w, sc, DSC, seed, FORM_A, ctx)
        for i in np.flatnonzero(res0.assign < 0)[:6]:
            q = np.zeros(w.n_buyers)
            q[i] = 1.0
            res1 = solve_form(w, sc, DSC, seed, FORM_A, ctx, q=q)
            if res1.assign[i] >= 0:
                row = deviation_rows(w, sc, DSC, seed, FORM_A, ctx, np.array([i]), [(1.0, 1.0, 0.0)])[0]
                assert row["need_ref"] == 0.0
                assert row["G_need"] == pytest.approx(w.d[i] * f[i, res1.assign[i]], rel=1e-12)
                assert w.d[i] < 0.99  # 申告した d̂=1 ではなく真の d で数えている
                hits += 1
    assert hits >= 3


@pytest.mark.parametrize("seed", range(4))
def test_attribution_per_person_other_winners_do_not_gain_when_allocation_unchanged(seed):
    """一人ずつの帰属：配り先が変わらず、嘘をついた人の価格が下がるとき、他の受け取る人の価格は誰も下がらない
    （λ が共通に上がる）。保存則（合計 0）の言い換えでは見つからない、価格の付け先の誤りを見つける（レビュー指摘3）。"""
    w, ctx = _setup(seed)
    r0 = solve_form(w, SC, DSC, seed, FORM_A, ctx)
    checked = 0
    for i in np.flatnonzero(r0.assign >= 0)[:10]:
        for a in (0.5, 0.1):
            a_vec = np.ones(w.n_buyers)
            a_vec[i] = a
            r1 = solve_form(w, SC, DSC, seed, FORM_A, ctx, a=a_vec)
            if np.array_equal(r0.assign, r1.assign) and r1.price[i] < r0.price[i] - 1e-12:
                others = (r0.assign >= 0) & (np.arange(w.n_buyers) != i)
                assert np.all(r1.price[others] >= r0.price[others] - 1e-9)
                assert r1.price[others].sum() > r0.price[others].sum()
                checked += 1
    assert checked >= 3


# ---- plan.md F-3 P1：価格の閉形式 ----

@pytest.mark.parametrize("eta", [0.5, 1.0, 2.0])
def test_closed_form_price_matches_simulation_when_allocation_unchanged_and_uncapped(eta):
    sc = NeedScenario(n_buyers=40, n_sellers=30, price_eta=eta, cap_frac=1.0)  # 上限を緩め、頭打ちの無い例を作る
    checked = 0
    for seed in range(4):
        w = make_need_world(sc, seed)
        ctx = make_context(w, sc, DSC, seed)
        res0 = solve_form(w, sc, DSC, seed, FORM_A, ctx)
        dw0 = declared_world(w, sc, DSC, FORM_A, ctx)
        for i in np.flatnonzero(res0.assign >= 0)[:8]:
            for a in (0.9, 0.5):
                av = np.ones(w.n_buyers)
                av[i] = a
                res1 = solve_form(w, sc, DSC, seed, FORM_A, ctx, a=av)
                dw1 = declared_world(w, sc, DSC, FORM_A, ctx, a=av)
                win0, win1 = res0.assign >= 0, res1.assign >= 0
                capped = (np.any(res0.price[win0] >= dw0.cap[win0] - 1e-9) or np.any(res1.price[win1] >= dw1.cap[win1] - 1e-9))
                if np.array_equal(res0.assign, res1.assign) and not capped:
                    assert res1.price[i] == pytest.approx(predicted_asset_lie_price(dw0, sc, res0, int(i), a), abs=1e-9)
                    checked += 1
    assert checked >= 10


def _eta0_pairs():
    sc = NeedScenario(n_buyers=40, n_sellers=30, price_eta=0.0, cap_frac=1.0)
    out = []
    for seed in range(4):
        w = make_need_world(sc, seed)
        ctx = make_context(w, sc, DSC, seed)
        res0 = solve_form(w, sc, DSC, seed, FORM_A, ctx)
        for i in np.flatnonzero(res0.assign >= 0)[:10]:
            av = np.ones(w.n_buyers)
            av[i] = 0.5
            res1 = solve_form(w, sc, DSC, seed, FORM_A, ctx, a=av)
            dw1 = declared_world(w, sc, DSC, FORM_A, ctx, a=av)
            # η=0 では嘘で変わるのは i の上限だけ。i が嘘の後で頭打ちでなければ、λ も ω も変わらない
            capped = bool(res1.price[i] >= dw1.cap[i] - 1e-9)
            out.append((np.array_equal(res0.assign, res1.assign), capped, res0.price[i], res1.price[i]))
    return out


def test_eta_zero_asset_lie_leaves_price_unchanged_when_uncapped_and_allocation_unchanged():
    ok = [(p0, p1) for same, capped, p0, p1 in _eta0_pairs() if same and not capped]
    assert len(ok) >= 5
    for p0, p1 in ok:
        assert p1 == pytest.approx(p0, abs=1e-9)


def test_eta_zero_asset_lie_still_changes_price_through_the_cap_channel():
    """η=0 でも、頭打ちが起きる条件では資産の嘘で価格が動く（上限 κ·Â が申告に依るため）。
    plan.md F の H4-4 は「頭打ちが無いとき」に限る、という範囲を固定するテスト。"""
    moved = [(p0, p1) for same, capped, p0, p1 in _eta0_pairs() if same and capped and abs(p1 - p0) > 1e-9]
    assert len(moved) >= 5


# ---- plan.md G-7：他の買い手の需要の損失 ----

def test_other_need_columns_zero_for_control_and_consistent_with_total_need():
    sc = NeedScenario(n_buyers=40, n_sellers=20)  # 品が足りない
    w = make_need_world(sc, 1)
    ctx = make_context(w, sc, DSC, 1)
    focal = pick_focal(w, 1)
    rows = deviation_rows(w, sc, DSC, 1, FORM_A, ctx, focal, [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)])
    ctrl = [r for r in rows if r["q"] == 0.0]
    lie = [r for r in rows if r["q"] == 1.0]
    assert all(r["other_need_loss"] == 0.0 and r["other_need_net"] == 0.0 for r in ctrl)
    assert all(r["other_need_loss"] >= -1e-12 for r in lie)
    assert all(r["other_need_loss"] + 1e-12 >= -r["other_need_net"] for r in lie)  # 損失 ≥ −(差し引き)
    # 非空虚：品が足りない世界の需要度の嘘で、誰かの需要が失われる行がある
    assert any(r["other_need_loss"] > 1e-9 for r in lie)


def test_other_need_loss_matches_independent_recomputation():
    sc = NeedScenario(n_buyers=40, n_sellers=20)
    w = make_need_world(sc, 2)
    ctx = make_context(w, sc, DSC, 2)
    f = w.fit_matrix()
    r0 = solve_form(w, sc, DSC, 2, FORM_A, ctx)
    i = int(pick_focal(w, 2)[0])
    q = np.zeros(w.n_buyers); q[i] = 1.0
    r1 = solve_form(w, sc, DSC, 2, FORM_A, ctx, np.ones(w.n_buyers), q, None)
    row = deviation_rows(w, sc, DSC, 2, FORM_A, ctx, np.array([i]), [(1.0, 1.0, 0.0)])[0]
    loss = 0.0
    for k in range(w.n_buyers):
        if k == i:
            continue
        a0 = w.d[k] * f[k, r0.assign[k]] if r0.assign[k] >= 0 else 0.0
        a1 = w.d[k] * f[k, r1.assign[k]] if r1.assign[k] >= 0 else 0.0
        loss += max(0.0, a0 - a1)
    assert row["other_need_loss"] == pytest.approx(loss, abs=1e-12)


# ---- plan.md G-12：M1（最小の δ）・M2（雑音つき配り方） ----

def _scarce():
    sc = NeedScenario(n_buyers=40, n_sellers=20)
    w = make_need_world(sc, 3)
    return sc, w


def test_tau_zero_or_no_eps_leaves_declared_need_unchanged():
    sc, w = _scarce()
    ctx = make_context(w, sc, DSC, 3)
    eps = np.random.default_rng(0).standard_normal(w.n_buyers)
    base = declared_world(w, sc, DSC, Form("infer_both", "asset"), ctx).d
    assert np.array_equal(declared_world(w, sc, DSC, Form("infer_both", "asset"), ctx, eps=eps).d, base)  # tau=0
    noisy = replace(DSC, tau=0.2)
    assert np.array_equal(declared_world(w, sc, noisy, Form("infer_both", "asset"), ctx).d, base)         # eps なし


def test_tau_noise_applies_only_to_inferred_need():
    sc, w = _scarce()
    noisy = replace(DSC, tau=0.2)
    ctx = make_context(w, sc, noisy, 3)
    eps = np.random.default_rng(0).standard_normal(w.n_buyers)
    for form in (Form("infer_both", "asset"), Form("infer_label", "asset")):
        a = declared_world(w, sc, noisy, form, ctx).d
        b = declared_world(w, sc, noisy, form, ctx, eps=eps).d
        assert not np.array_equal(a, b)
        assert np.all(b >= D_MIN) and np.all(b <= 1.0)
    for form in (FORM_A, FORM_TRUTH):  # 申告の源・真の値には足さない
        assert np.array_equal(declared_world(w, sc, noisy, form, ctx).d, declared_world(w, sc, noisy, form, ctx, eps=eps).d)


def test_min_shift_is_the_boundary_of_winning():
    sc, w = _scarce()
    ctx = make_context(w, sc, DSC, 3)
    form = Form("infer_both", "asset")
    res0 = solve_form(w, sc, DSC, 3, form, ctx)
    losers = np.flatnonzero(res0.assign < 0)
    assert len(losers) >= 3  # 品が足りない世界
    checked = 0
    for i in losers[:6]:
        r = min_shift_to_win(w, sc, DSC, 3, ctx, int(i), tol=0.01)
        if not r["reachable"]:
            continue
        sh = np.zeros(w.n_buyers); sh[i] = r["delta_flip"]
        assert solve_form(w, sc, DSC, 3, form, ctx, shift=sh).assign[i] >= 0               # その δ では受け取る
        sh[i] = max(0.0, r["delta_flip"] - 0.02)
        assert solve_form(w, sc, DSC, 3, form, ctx, shift=sh).assign[i] < 0                # 少し小さいと受け取れない
        assert r["delta_flip"] > 0 and r["G_need_flip"] > 0
        checked += 1
    assert checked >= 2


# ---- plan.md H-14：価格から需要度を外す（price_need=False） ----

def test_price_weights_ignore_need_when_price_need_false():
    from sim.need import price_weights
    sc = replace(SC, price_need=False)
    w = make_need_world(sc, 0)
    w2 = replace(w, d=np.clip(w.d + 0.3, 0, 1))
    assert np.allclose(price_weights(w, sc), price_weights(w2, sc))
    assert not np.allclose(price_weights(w, SC), price_weights(w2, SC))


@pytest.mark.parametrize("seed", range(4))
def test_need_lie_keeps_price_when_allocation_unchanged_and_price_need_false(seed):
    """配り先が全員で変わらないなら、需要度の嘘で値段は動かない（ω に d̂ が無く、R も同じ）。
    price_need=True では同じ嘘で値段が下がる行がある（対照。テストが空振りでないことの確認）。"""
    checked, lowered_with_need = 0, 0
    for price_need in (False, True):
        sc = replace(SC, price_need=price_need)
        w, ctx = _setup(seed, sc)
        focal = pick_focal(w, seed)
        rows = deviation_rows(w, sc, DSC, seed, FORM_I_TEST, ctx, focal, [(1.0, 0.0, 0.3)])
        for r in rows:
            if r["n_changed"] == 0 and r["won_ref"] == 1:
                if price_need:
                    lowered_with_need += r["price_dev"] < r["price_ref"] - 1e-12
                else:
                    checked += 1
                    assert abs(r["price_dev"] - r["price_ref"]) < 1e-9
    assert checked > 0 and lowered_with_need > 0


FORM_I_TEST = Form("infer_both", "asset")
