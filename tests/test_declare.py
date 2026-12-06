"""軸5（宣言の誤差と手間）・軸6（プライバシーの費用）：宣言、参加、費用（設計 §4 軸5・軸6・§6・§8）。"""
import itertools
import math

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate
from sim.experiment import run
from sim.scenario import Scenario
from sim.world import make_world

MECHS = engine.MECHANISMS


def _same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


def _intent_eval(sc, seed):
    w = make_world(sc, seed)
    trades = engine.intent(w, sc, seed)
    return w, trades, evaluate(w, sc, trades, mechanism="intent", seed=seed)


# --- 切なら既存と一致 ---

@pytest.mark.parametrize("seed", range(3))
def test_axes56_off_declare_is_identity_and_intent_metrics_unchanged(seed):
    sc = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, hard_share=0.3)
    w = make_world(sc, seed)
    assert engine.declare(w, sc, seed) is w
    trades = engine.intent(w, sc, seed)
    plain = evaluate(w, sc, trades)
    with_mech = evaluate(w, sc, trades, mechanism="intent", seed=seed)
    for k, v in plain.items():
        assert _same(with_mech[k], v), k
    assert with_mech["participation_rate"] == 1.0


def test_intent_evaluate_needs_seed():
    sc = Scenario(n_buyers=10, n_sellers=10)
    w = make_world(sc, 0)
    with pytest.raises(ValueError, match="seed"):
        evaluate(w, sc, engine.intent(w, sc, 0), mechanism="intent")


# --- 軸5：宣言だけが変わり、本当の値は変わらない ---

def test_noise_changes_only_the_declaration():
    sc = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, declare_noise=0.3)
    seed = 1
    w = make_world(sc, seed)
    off = make_world(Scenario(n_buyers=30, n_sellers=30, spec_dims=2), seed)
    before = {k: getattr(w, k).copy() for k in ("v", "t", "w", "hard", "b", "c", "s")}
    d = engine.declare(w, sc, seed)
    for k in ("v", "t", "w"):
        assert not np.array_equal(getattr(d, k), getattr(w, k)), k
    for k in ("b", "c", "s", "hard", "item_type", "want", "is_bundle", "arrive", "listed",
              "deadline"):
        assert np.array_equal(getattr(d, k), getattr(w, k)), k
    assert ((d.t >= 0) & (d.t <= 1)).all()
    for k, arr in before.items():  # 元の世界は書き換えない
        assert np.array_equal(getattr(w, k), arr), k
        assert np.array_equal(getattr(off, k), arr), k  # 軸5の値は世界の本当の値を変えない
    # 同じ seed で同じ宣言（乱数列 [seed, 5]）
    assert np.array_equal(engine.declare(w, sc, seed).t, d.t)


def test_noise_draws_are_common_across_sigma():
    # σ は標準正規の引きに掛けるだけ：σ を変えても同じ z を使う（比較の分散を下げる）
    w = make_world(Scenario(n_buyers=20, n_sellers=20), 0)
    a = engine.declare(w, Scenario(n_buyers=20, n_sellers=20, declare_noise=0.1), 0)
    b = engine.declare(w, Scenario(n_buyers=20, n_sellers=20, declare_noise=0.2), 0)
    assert np.allclose(np.log(b.v / w.v), 2 * np.log(a.v / w.v))


@pytest.mark.parametrize("L", [1, 2, 3, 5])
def test_levels_round_to_bin_centres(L):
    sc = Scenario(n_buyers=40, n_sellers=40, spec_dims=2, declare_levels=L)
    w = make_world(sc, 0)
    d = engine.declare(w, sc, 0)
    expected = (np.minimum(np.floor(w.t * L), L - 1) + 0.5) / L
    assert np.array_equal(d.t, expected)
    assert set(np.unique(d.t)) <= {(k + 0.5) / L for k in range(L)}
    assert np.array_equal(d.v, w.v) and np.array_equal(d.w, w.w)  # 丸めだけなら t̂ だけ


def test_other_mechanisms_ignore_axes56():
    base = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, hard_share=0.3)
    on = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, hard_share=0.3, declare_noise=0.4,
                  declare_levels=3, declare_cost=0.05, privacy_cost_mean=0.5)
    for seed in range(3):
        w_off, w_on = make_world(base, seed), make_world(on, seed)
        for name in ("fcfs", "pay_order", "coarse_posted"):
            t_off, t_on = MECHS[name](w_off, base, seed), MECHS[name](w_on, on, seed)
            assert t_off == t_on, name
            r = evaluate(w_on, on, t_on, mechanism=name, seed=seed)
            r_off = evaluate(w_off, base, t_off)
            assert all(_same(r[k], v) for k, v in r_off.items()), name
            assert r["declare_cost_total"] == r["privacy_cost_total"] == 0.0
            assert r["participation_rate"] == 1.0


@pytest.mark.parametrize("params", [dict(), dict(spec_dims=3, hard_share=0.4),
                                    dict(n_types=3, bundle_share=0.4, bundle_size=2),
                                    dict(n_periods=4, decay=0.8, batch_interval=2)])
def test_axes56_do_not_change_axis1234_values(params):
    on = dict(declare_noise=0.3, declare_levels=4, declare_cost=0.1, privacy_cost_mean=0.5,
              privacy_threshold=0.8)
    for seed in range(3):
        a = make_world(Scenario(n_buyers=25, n_sellers=25, **params), seed)
        b = make_world(Scenario(n_buyers=25, n_sellers=25, **params, **on), seed)
        for k in ("v", "b", "t", "w", "hard", "c", "s", "item_type", "want", "is_bundle",
                  "arrive", "listed", "deadline"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k


# --- 費用 ---

@pytest.mark.parametrize("D", [1, 3])
def test_declare_cost_with_exact_declaration(D):
    kappa = 0.02
    off = Scenario(n_buyers=30, n_sellers=30, spec_dims=D)
    on = Scenario(n_buyers=30, n_sellers=30, spec_dims=D, declare_cost=kappa)
    for seed in range(3):
        w, trades, r = _intent_eval(on, seed)
        w0, trades0, r0 = _intent_eval(off, seed)
        assert trades == trades0  # 宣言が正確なら取引は同じ
        assert r["gross_surplus"] == r0["gross_surplus"]
        assert r["declare_cost_total"] == pytest.approx(kappa * D * 30)
        assert r["surplus"] == pytest.approx(r["gross_surplus"] - kappa * D * 30)
        assert r["buyer_utility_mean"] == pytest.approx(r0["buyer_utility_mean"] - kappa * D)
        assert r["privacy_cost_total"] == 0.0 and r["participation_rate"] == 1.0
        assert r["efficiency"] < r0["efficiency"]


def test_privacy_revealed_dims_participation_and_cost():
    D, mean, thr, seed = 3, 0.5, 1.0, 4
    sc = Scenario(n_buyers=40, n_sellers=40, spec_dims=D, hard_share=0.5,
                  privacy_cost_mean=mean, privacy_threshold=thr, declare_cost=0.01)
    w = make_world(sc, seed)
    c_priv = np.random.default_rng([seed, 6]).exponential(mean, size=40)
    r_exp = np.rint(D * np.maximum(0.0, 1.0 - c_priv / thr)).astype(int)
    r, c = engine.revealed_dims(w, sc, seed)
    assert np.array_equal(r, r_exp) and np.array_equal(c, c_priv)
    assert (r == 0).any() and ((r > 0) & (r < D)).any()  # この seed で両方の場合がある

    d = engine.declare(w, sc, seed)
    hidden = np.arange(D)[None, :] >= r[:, None]  # 番号の大きい方から隠す
    assert (d.w[hidden] == 0).all() and not d.hard[hidden].any()
    assert np.array_equal(d.w[~hidden], w.w[~hidden])
    assert np.array_equal(d.hard[~hidden], w.hard[~hidden])

    trades = engine.intent(w, sc, seed)
    assert not any(r[tr.buyer] == 0 for tr in trades)  # r_i=0 の買い手は参加しない
    res = evaluate(w, sc, trades, mechanism="intent", seed=seed)
    part = r >= 1
    assert res["participation_rate"] == pytest.approx(part.mean())
    assert res["privacy_cost_total"] == pytest.approx((c_priv * r / D)[part].sum())
    assert res["declare_cost_total"] == pytest.approx(0.01 * r.sum())
    assert res["surplus"] == pytest.approx(res["gross_surplus"] - res["privacy_cost_total"]
                                           - res["declare_cost_total"])
    # 取引の無い参加者も費用を払う：効用の和 = 取引の効用 − 参加者の費用の和
    util = sum(v - tr.price for tr, v in zip(trades, w.values([(tr.buyer, tr.items)
                                                              for tr in trades],
                                                             [tr.period for tr in trades])))
    assert res["buyer_utility_mean"] * 40 == pytest.approx(
        util - res["privacy_cost_total"] - res["declare_cost_total"])


def test_privacy_threshold_alone_has_no_effect_when_costs_are_zero():
    sc = Scenario(n_buyers=20, n_sellers=20, spec_dims=2, privacy_threshold=0.5)
    r, c = engine.revealed_dims(make_world(sc, 0), sc, 0)
    assert (r == 2).all() and (c == 0).all()


def test_hidden_hard_dimension_can_be_violated():
    # 全次元が必須。明かさない次元は「必須でない」と宣言されるので、本当は使えない品が選ばれうる
    base = dict(n_buyers=40, n_sellers=40, spec_dims=2, hard_share=1.0, hard_tol=0.15)
    total = 0.0
    for seed in range(3):
        sc_off = Scenario(**base)
        _, _, r_off = _intent_eval(sc_off, seed)
        assert r_off["hard_violations"] == 0.0  # 正確に全部宣言すれば違反なし
        _, _, r_on = _intent_eval(Scenario(**base, privacy_cost_mean=0.5), seed)
        total += r_on["hard_violations"]
    assert total > 0


def test_noisy_hard_dimension_can_be_violated():
    base = dict(n_buyers=40, n_sellers=40, spec_dims=2, hard_share=1.0, hard_tol=0.15)
    total = sum(_intent_eval(Scenario(**base, declare_noise=0.3), s)[2]["hard_violations"]
                for s in range(3))
    assert total > 0


def test_noise_lowers_intent_gross_surplus_on_average():
    base = dict(n_buyers=40, n_sellers=40, spec_dims=2)
    g0 = np.mean([_intent_eval(Scenario(**base), s)[2]["gross_surplus"] for s in range(10)])
    g1 = np.mean([_intent_eval(Scenario(**base, declare_noise=0.5), s)[2]["gross_surplus"]
                  for s in range(10)])
    assert g1 < g0


# --- どの軸の組み合わせでも不変条件 ---

DECL = [dict(), dict(declare_noise=0.3, declare_levels=3, declare_cost=0.02),
        dict(privacy_cost_mean=0.4, privacy_threshold=0.8),
        dict(declare_noise=0.2, declare_cost=0.01, privacy_cost_mean=0.6)]
OTHER = [dict(),
         dict(pref_concentration=0.7, spec_dims=3, hard_share=0.5),
         dict(spec_dims=2, hard_share=0.3, n_types=3, bundle_share=0.4, bundle_size=2),
         dict(n_types=3, bundle_share=0.3, bundle_size=3, complementarity=0.2,
              bundle_candidates_per_type=3, n_periods=3, decay=0.8),
         dict(spec_dims=2, hard_share=0.5, n_periods=4, patience=2, decay=0.9, batch_interval=2)]
GRID = [dict(**o, **d) for o, d in itertools.product(OTHER, DECL)]


@pytest.mark.parametrize("params", GRID, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_axis123456_trades_are_valid(params):
    sc = Scenario(n_buyers=30, n_sellers=30, **params)
    seed = 3
    w = make_world(sc, seed)
    budget = w.budget
    for name, mech in MECHS.items():
        trades = mech(w, sc, seed)
        assert len({tr.buyer for tr in trades}) == len(trades), name
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        assert all(tr.price <= budget[tr.buyer] + 1e-12 for tr in trades), name
        r = evaluate(w, sc, trades, mechanism=name, seed=seed)
        assert r["efficiency"] <= 1.0 + 1e-9, name
        assert r["efficiency_within_budget"] <= 1.0 + 1e-9 or name != "intent"
        assert r["surplus"] == pytest.approx(r["gross_surplus"] - r["declare_cost_total"]
                                             - r["privacy_cost_total"] - r["solver_cost_total"])


def test_run_passes_mechanism_and_seed_to_evaluate():
    sc = Scenario(n_buyers=20, n_sellers=20, spec_dims=2, declare_cost=0.03,
                  privacy_cost_mean=0.5)
    rows = run([sc], ["fcfs", "intent"], [0, 1])
    for row in rows:
        w = make_world(sc, row["seed"])
        trades = MECHS[row["mechanism"]](w, sc, row["seed"])
        direct = evaluate(w, sc, trades, mechanism=row["mechanism"], seed=row["seed"])
        for k, v in direct.items():
            assert _same(row[k], v), k
    assert any(r["mechanism"] == "intent" and r["declare_cost_total"] > 0 for r in rows)
    assert all(r["declare_cost_total"] == 0 for r in rows if r["mechanism"] == "fcfs")
