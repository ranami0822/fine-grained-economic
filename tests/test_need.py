"""作り直しのモデル（sim/need.py）のテスト。設計：sim-design-need.md §6。"""
import csv
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from sim.need import (NEED_MECHANISMS, NeedScenario, NeedWorld, allocate, gini, make_need_world,
                      need_evaluate, need_solver, price_weights, water_fill, wealth_after, _settle, search_R,
                      allocate_info, market_fcfs,
                      wealth_before)
from sim.need_experiment import grid, run, write_csv

SMALL = NeedScenario(n_buyers=20, n_sellers=10)


def _hand_world(d, A, c, k, G=None, B=None, cap_frac=0.3):
    """仕様が全員同じ（合い具合がすべて 1）の手作りの世界。"""
    d, A, c, k = (np.asarray(x, dtype=float) for x in (d, A, c, k))
    n, m = len(d), len(c)
    G = c * k * 2.0 if G is None else np.asarray(G, dtype=float)
    B = np.ones(m) if B is None else np.asarray(B, dtype=float)
    return NeedWorld(d=d, A=A, cap=cap_frac * A, t=np.full((n, 1), 0.5), w=np.ones((n, 1)),
                     hard=np.zeros((n, 1), dtype=bool), hard_tol=0.2, c=c, k=k.astype(int),
                     G=G, B=B, s=np.full((m, 1), 0.5))


def _objective(world, assign):
    f = world.fit_matrix()
    i = np.flatnonzero(assign >= 0)
    return float((world.d[i] * f[i, assign[i]]).sum())


def _brute_force(world):
    """全列挙：各買い手が「なし」か合い具合が正の品を選ぶ。残り数とお金の制約を満たす最大の目的。"""
    f = world.fit_matrix()
    choices = [[-1] + [j for j in range(world.n_sellers) if f[i, j] > 0] for i in range(world.n_buyers)]
    best = 0.0
    for combo in itertools.product(*choices):
        a = np.array(combo)
        win = a >= 0
        if np.any(np.bincount(a[win], minlength=world.n_sellers) > world.k):
            continue
        if (world.cap[win] - world.c[a[win]]).sum() < 0:
            continue
        best = max(best, _objective(world, a))
    return best


# ---- §3.1 分配 ----

@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cap_frac,spec_dims,hard_share", [(0.3, 1, 0.0), (0.1, 2, 0.5), (0.05, 1, 0.0)])
def test_allocation_matches_brute_force(seed, cap_frac, spec_dims, hard_share):
    sc = NeedScenario(n_buyers=4, n_sellers=3, cap_frac=cap_frac, spec_dims=spec_dims, hard_share=hard_share)
    w = make_need_world(sc, seed)
    w = replace(w, k=np.minimum(w.k, 2))
    a = allocate(w)
    win = a >= 0
    assert np.all(np.bincount(a[win], minlength=w.n_sellers) <= w.k)
    assert (w.cap[win] - w.c[a[win]]).sum() >= 0
    assert _objective(w, a) == pytest.approx(_brute_force(w), abs=1e-9)


def test_high_need_poor_buyer_gets_the_item_over_rich_low_need():
    # 品は1個。買い手0は豊かで需要度が低い、買い手1は貧しく需要度が高い。合い具合は同じ。
    # どちらに渡してもお金の制約を満たす。市場の原理を使わないので、需要度の高い買い手1に渡す。
    w = _hand_world(d=[0.2, 0.9], A=[100.0, 1.0], c=[0.2], k=[1])
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=1), seed=0)
    assert res.assign.tolist() == [-1, 0]


def test_empty_when_funding_impossible():
    w = _hand_world(d=[0.5, 0.5], A=[0.1, 0.1], c=[1.0], k=[2])
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=1), seed=0)
    assert res.empty and (res.assign == -1).all() and res.price.sum() == 0 and res.payout.sum() == 0
    m = need_evaluate(w, NeedScenario(n_buyers=2, n_sellers=1), res, seed=0)
    assert m["no_allocation"] == 1 and m["n_trades"] == 0


def test_funding_constraint_lets_rich_buyer_fund_poor_one():
    # 貧しい買い手1だけでは cap < c。豊かな買い手0も受け取れば全体で足りるので、両方に渡す。
    w = _hand_world(d=[0.3, 0.9], A=[10.0, 0.5], c=[0.5, 0.5], k=[1, 1])
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=2), seed=0)
    assert (res.assign >= 0).all()
    assert res.price[1] < w.c[res.assign[1]]  # 費用を下回る価格を許す（§3.2）


# ---- §3.2 金額 ----

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("collect", ["cost", "target"])
@pytest.mark.parametrize("corr", [-0.5, 0.0, 0.5])
def test_price_and_payout_invariants(seed, collect, corr):
    sc = replace(SMALL, collect=collect, need_asset_corr=corr, n_buyers=30)
    w = make_need_world(sc, seed)
    res = need_solver(w, sc, seed)
    win = res.assign >= 0
    assert np.all(res.price <= w.cap + 1e-12)
    assert np.all(res.price[~win] == 0)
    assert res.price.sum() == pytest.approx(res.collected, abs=1e-9)
    if collect == "cost":
        assert res.collected == pytest.approx(w.c[res.assign[win]].sum(), abs=1e-12)
    assert np.all(res.payout >= res.sold * w.c - 1e-12)
    assert res.payout.sum() == pytest.approx(res.price.sum(), abs=1e-9)
    assert np.all(res.payout <= np.maximum(w.G, res.sold * w.c) + 1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_prices_follow_common_lambda_rule(seed):
    # p_i = min(cap_i, λ ω_i) の共通の λ：頭打ちでない人の p/ω は等しく、頭打ちの人の cap/ω はそれ以下。
    sc = replace(SMALL, n_buyers=30)
    w = make_need_world(sc, seed)
    res = need_solver(w, sc, seed)
    win = res.assign >= 0
    om = price_weights(w, sc)[win]
    p, cap = res.price[win], w.cap[win]
    capped = p >= cap - 1e-12
    lam = p[~capped] / om[~capped]
    assert np.ptp(lam) <= 1e-9 * lam.max()
    if capped.any():
        assert np.all(cap[capped] / om[capped] <= lam.max() + 1e-9)


def test_progressivity_on_hand_world():
    # 費用は全品同じなので 価格/費用 は価格の順と同じ。品は十分にあり全員が受け取る。
    d = [0.5, 0.5, 0.5, 0.2, 0.5, 0.8]
    A = [1.0, 2.0, 4.0, 2.0, 2.0, 2.0]
    w = _hand_world(d=d, A=A, c=[0.1] * 6, k=[1] * 6, cap_frac=1.0)
    res = need_solver(w, NeedScenario(n_buyers=6, n_sellers=6), seed=0)
    assert (res.assign >= 0).all()
    ratio = res.price / w.c[res.assign]
    capped = res.price >= w.cap - 1e-12
    assert not capped.any()
    # 同じ需要度（0.5）：資産 1 < 2 < 4 なら 価格/費用 も増える
    assert ratio[0] <= ratio[1] <= ratio[2]
    # 同じ資産（2）：需要度 0.2 > 0.5 > 0.8 の順に低いほど高い
    assert ratio[3] >= ratio[4] >= ratio[5]
    assert ratio[3] > ratio[5]


def test_cap_binds_for_rich_low_need_buyer():
    # 頭打ち：豊かで需要度の低い買い手1の λω（1.9）が cap（1.8）を超えるので cap で止まり、
    # 残りの 0.2 を買い手0が払う。ω = (A/中央値 2)·(1 − d + 0.05) = 0.075, 1.425。
    w = _hand_world(d=[0.9, 0.1], A=[1.0, 3.0], c=[1.0, 1.0], k=[1, 1], cap_frac=0.6)
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=2), seed=0)
    assert res.price.sum() == pytest.approx(2.0, abs=1e-9)
    assert res.price[1] == pytest.approx(1.8)  # 頭打ち
    assert res.price[0] == pytest.approx(0.2)
    assert res.price[1] >= res.price[0]


def test_water_fill_hand_example():
    # 売り手 0,1,2,3：資産 5, 1, 3, 2。売った数×費用 = 1,1,1,0（売り手3は売っていない）。目標 2, 1.5, 3, 4。
    # 残り 2.0 を、目標に届いていない売った売り手へ資産の少ない順（1 → 2 → 0）に渡す：
    # 売り手1に 0.5（目標まで）、売り手2に 1.5（残り全部、目標3には届かない）、売り手0には残らない。
    base = np.array([1.0, 1.0, 1.0, 0.0])
    target = np.array([2.0, 1.5, 3.0, 4.0])
    assets = np.array([5.0, 1.0, 3.0, 2.0])
    pay = water_fill(base, target, assets, 2.0, eligible=base > 0)
    assert pay.tolist() == pytest.approx([1.0, 1.5, 2.5, 0.0])


# ---- §3.3 ジニ係数 ----

def test_gini_hand_examples():
    assert gini(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.25)   # 20 / (2·16·2.5)
    assert gini(np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(0.75)   # 6 / (2·16·0.25)
    assert gini(np.array([3.0, 3.0, 3.0])) == pytest.approx(0.0)
    assert gini(np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(0.25)   # 順番によらない


@pytest.mark.parametrize("seed", range(3))
def test_target_collects_at_least_cost_and_keeps_gini_when_possible(seed):
    sc = replace(SMALL, n_buyers=30)
    w = make_need_world(sc, seed)
    r_cost = need_solver(w, sc, seed)
    r_tgt = need_solver(w, replace(sc, collect="target"), seed)
    assert np.array_equal(r_cost.assign, r_tgt.assign)
    assert r_tgt.collected >= r_cost.collected - 1e-12
    # 生成した世界では品も数えた格差の制約が効かず、target は費用の和より多く集めて売り手の目標に回す
    assert r_tgt.collected > r_cost.collected + 1e-9
    m_cost = need_evaluate(w, sc, r_cost, seed)
    m_tgt = need_evaluate(w, sc, r_tgt, seed)
    if m_cost["gini_ok"]:
        assert m_tgt["gini_ok"] == 1
        assert m_tgt["target_attain_mean"] >= m_cost["target_attain_mean"] - 1e-12


# ---- §3.4 市場（比べる相手） ----

@pytest.mark.parametrize("mech", ["market_fcfs", "market_asset_order"])
@pytest.mark.parametrize("seed", range(3))
def test_market_buys_affordable_best_fit(mech, seed):
    sc = replace(SMALL, n_buyers=30)
    w = make_need_world(sc, seed)
    res = NEED_MECHANISMS[mech](w, sc, seed)
    win = res.assign >= 0
    posted = w.c * (1 + sc.markup)
    assert np.allclose(res.price[win], posted[res.assign[win]])
    assert np.all(res.price <= w.cap + 1e-12)
    assert np.all(res.sold <= w.k)
    assert res.payout.sum() == pytest.approx(res.price.sum())
    assert np.all(w.fit_matrix()[win, res.assign[win]] > 0)


def test_asset_order_serves_richest_first():
    # 品は1個、両方が払える。資産順では豊かな買い手0が買う（市場の原理は比べる相手にだけ）
    w = _hand_world(d=[0.2, 0.9], A=[100.0, 1.0], c=[0.2], k=[1])
    res = NEED_MECHANISMS["market_asset_order"](w, NeedScenario(n_buyers=2, n_sellers=1), seed=0)
    assert res.assign.tolist() == [0, -1]


# ---- §4 指標・再現性・パラメータ ----

def test_evaluate_metrics_shape_and_ranges():
    sc = replace(SMALL, n_buyers=30)
    w = make_need_world(sc, 0)
    for mech, fn in NEED_MECHANISMS.items():
        m = need_evaluate(w, sc, fn(w, sc, 0), 0)
        assert 0.0 <= m["need_met_share"] <= 1.0 + 1e-9
        assert 0.0 <= m["unmet_need_share"] <= 1.0
        assert m["agreement"] in (0, 1)
        for k in ("gini_before", "gini_after", "gini_fcfs", "target_attain_mean", "target_attain_poor_half"):
            assert math.isfinite(m[k])
    m = need_evaluate(w, sc, NEED_MECHANISMS["market_fcfs"](w, sc, 0), 0)
    assert m["gini_after"] == m["gini_fcfs"] and m["agreement"] == 1
    assert m["prog_corr_asset"] == 0.0  # 定価なので 価格/費用 は一定


def test_world_is_deterministic_and_seeded():
    a, b = make_need_world(SMALL, 7), make_need_world(SMALL, 7)
    for name in ("d", "A", "cap", "t", "w", "hard", "c", "k", "G", "B", "s"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.d, make_need_world(SMALL, 8).d)
    assert np.all((a.d > 0) & (a.d <= 1)) and np.all(a.A > 0) and np.all(a.k >= 1)
    assert np.all(a.G >= a.c * a.k) and np.all(a.G <= a.c * a.k * SMALL.target_ratio_max)


def test_need_asset_corr_sign():
    hi = make_need_world(NeedScenario(n_buyers=2000, need_asset_corr=0.8), 0)
    lo = make_need_world(NeedScenario(n_buyers=2000, need_asset_corr=-0.8), 0)
    assert np.corrcoef(hi.d, np.log(hi.A))[0, 1] > 0.5
    assert np.corrcoef(lo.d, np.log(lo.A))[0, 1] < -0.5


@pytest.mark.parametrize("mech", list(NEED_MECHANISMS))
def test_mechanisms_are_deterministic(mech):
    sc = replace(SMALL, collect="target")
    w = make_need_world(sc, 3)
    r1, r2 = NEED_MECHANISMS[mech](w, sc, 3), NEED_MECHANISMS[mech](w, sc, 3)
    assert np.array_equal(r1.assign, r2.assign)
    assert np.array_equal(r1.price, r2.price) and np.array_equal(r1.payout, r2.payout)
    m1, m2 = need_evaluate(w, sc, r1, 3), need_evaluate(w, sc, r2, 3)
    assert m1.keys() == m2.keys()
    assert all(m1[k] == m2[k] or (math.isnan(m1[k]) and math.isnan(m2[k])) for k in m1)


@pytest.mark.parametrize("bad", [
    {"n_buyers": 0}, {"n_sellers": 0}, {"need_asset_corr": 1.5}, {"cap_frac": 0.0}, {"cap_frac": 1.2},
    {"spec_dims": 0}, {"hard_share": 1.1}, {"hard_tol": -0.1}, {"cost_low": 0.0},
    {"cost_low": 0.6, "cost_high": 0.5}, {"stock_extra_mean": -1}, {"target_ratio_max": 0.5},
    {"price_eta": -1}, {"price_eps": 0.0}, {"collect": "market"}, {"markup": -0.1}, {"asset_sigma": -1},
])
def test_bad_params_raise(bad):
    with pytest.raises(ValueError):
        NeedScenario(**bad)


# ---- 実験の道具 ----

def test_experiment_rows_and_csv(tmp_path):
    scs = grid(SMALL, {"collect": ["cost", "target"]})
    rows = run(scs, list(NEED_MECHANISMS), [0, 1])
    assert len(rows) == 2 * 3 * 2
    out = tmp_path / "n.csv"
    write_csv(rows, out)
    got = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(got) == len(rows)
    assert {"mechanism", "seed", "commit", "collect", "need_met_share", "agreement"} <= set(got[0])
    with pytest.raises(TypeError):
        grid(SMALL, {"no_such_param": [1]})
    with pytest.raises(ValueError):
        run(scs, ["fcfs"], [0])


# ---- §3.3 貧富の差は品も数える（2026-12-06、利用者の決定） ----

def test_wealth_counts_goods_at_cost_hand_example():
    # 買い手0（A=10）と買い手1（A=1）、品は売り手0（c=0.5、k=2、B=1）。
    w = _hand_world(d=[0.3, 0.9], A=[10.0, 1.0], c=[0.5], k=[2], G=[1.0], B=[1.0])
    assert wealth_before(w).tolist() == [10.0, 1.0, 2.0]             # 売り手は B + k·c = 1 + 1
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=1), seed=0)
    assert (res.assign == 0).all()
    p = res.price
    # 買い手：A − p + c、売り手：B + 残り 0 個 + 受け取った額（collect="cost" なので Σc = 1.0）
    expect = [10.0 - p[0] + 0.5, 1.0 - p[1] + 0.5, 1.0 + 0.0 + 1.0]
    assert wealth_after(w, res) == pytest.approx(expect, abs=1e-12)
    # 貧しい買い手1は費用より安く払うので、品を数えた豊かさは増える
    assert p[1] < 0.5 and wealth_after(w, res)[1] > 1.0


def test_evaluate_gini_uses_wealth_with_goods():
    sc = replace(SMALL, n_buyers=30)
    w = make_need_world(sc, 3)
    res = need_solver(w, sc, 3)
    m = need_evaluate(w, sc, res, 3)
    assert m["gini_before"] == pytest.approx(gini(wealth_before(w)))
    assert m["gini_after"] == pytest.approx(gini(wealth_after(w, res)))
    fc = NEED_MECHANISMS["market_fcfs"](w, sc, 3)
    assert m["gini_fcfs"] == pytest.approx(gini(wealth_after(w, fc)))
    assert m["gini_ok"] == int(m["gini_after"] <= m["gini_fcfs"] + 1e-12)


# ---- レビューの指摘で足した：target の R、売り手への支払いの向き、お金の制約の直し、時間切れ ----

def _gini_at(w, sc, res, r):
    p, pay = _settle(w, res.assign, price_weights(w, sc), r)
    win = res.assign >= 0
    got = np.zeros(w.n_buyers)
    got[win] = w.c[res.assign[win]]
    sold = np.bincount(res.assign[win], minlength=w.n_sellers)
    return gini(np.concatenate([w.A - p + got, w.B + (w.k - sold) * w.c + pay]))


def test_search_R_largest_within_limit_and_fallback():
    # 基準のジニ係数 g_ref を、Σc のときと上限のときのあいだに置くと、R はその内側で、満たす最大の点になる。
    # g_ref を格子のどの点より下に置くと、R = Σc（満たす点が無い）。上限のときより上に置くと、R = 上限。
    sc = NeedScenario(n_buyers=60, n_sellers=30)
    found = 0
    for seed in range(6):
        w = make_need_world(sc, seed)
        res = need_solver(w, sc, seed)
        omega = price_weights(w, sc)
        win = res.assign >= 0
        sold = np.bincount(res.assign[win], minlength=w.n_sellers)
        r_cost = res.info["R_cost"]
        r_max = max(r_cost, min(w.G[sold > 0].sum(), w.cap[win].sum()))
        g_lo, g_hi = _gini_at(w, sc, res, r_cost), _gini_at(w, sc, res, r_max)
        if not g_hi > g_lo + 1e-6:
            continue
        found += 1
        g_ref = 0.5 * (g_lo + g_hi)
        R = search_R(w, res.assign, omega, r_cost, r_max, g_ref)
        assert r_cost < R < r_max
        assert _gini_at(w, sc, res, R) <= g_ref + 1e-12
        assert _gini_at(w, sc, res, R + (r_max - r_cost) / 100) > g_ref + 1e-12
        # 格子のあいだを二分法で詰めている：R のすぐ上（格子の幅の 1e-9 倍）で破れる
        assert _gini_at(w, sc, res, R + (r_max - r_cost) * 1e-9) > g_ref + 1e-12
        # ジニ係数は R に単調とは限らないので、格子の最小より下に置いて「満たす点が無い」を作る
        g_min = min(_gini_at(w, sc, res, g) for g in np.linspace(r_cost, r_max, 101))
        assert search_R(w, res.assign, omega, r_cost, r_max, g_min - 1e-3) == r_cost
        assert search_R(w, res.assign, omega, r_cost, r_max, g_hi + 1e-3) == pytest.approx(r_max)
    assert found > 0


def test_settle_pays_extra_to_poorer_seller():
    # 2人の売り手がどちらも1個売る。費用を払った残りは、資産の少ない売り手1に先に回る。
    w = _hand_world(d=[0.5, 0.5], A=[10.0, 10.0], c=[0.2, 0.2], k=[1, 1], G=[1.0, 1.0], B=[5.0, 0.5])
    sc = NeedScenario(n_buyers=2, n_sellers=2)
    res = need_solver(w, sc, 0)
    assert (res.assign >= 0).all()
    _, pay = _settle(w, res.assign, price_weights(w, sc), 1.0)  # 費用の和 0.4 を超える 0.6
    assert pay.tolist() == pytest.approx([0.2, 0.8])


def test_funding_is_repaired_exactly():
    # 許容誤差の内側で Σ(cap − c) がわずかに負になる例を、解いたあとに直す
    w = _hand_world(d=[0.5, 0.6], A=[0.5 / 0.3, 0.5 / 0.3], c=[0.5000001], k=[2])
    assign, info = allocate_info(w)
    win = assign >= 0
    assert (w.cap[win] - w.c[assign[win]]).sum() >= 0
    res = need_solver(w, NeedScenario(n_buyers=2, n_sellers=1), 0)
    assert res.collected == pytest.approx(res.price.sum(), abs=1e-15)
    assert res.payout.sum() == pytest.approx(res.price.sum(), abs=1e-12)


def test_timeout_is_an_explicit_outcome(monkeypatch):
    import sim.need as need

    class R:
        x, status, message = None, 1, "time limit"

    monkeypatch.setattr(need, "milp", lambda **kw: R())
    w = _hand_world(d=[0.5], A=[10.0], c=[0.2], k=[1])
    sc = NeedScenario(n_buyers=1, n_sellers=1)
    res = need_solver(w, sc, 0)
    assert res.empty and res.info["milp_status"] == "timeout"
