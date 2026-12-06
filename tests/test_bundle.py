"""軸3（組み合わせ）と MILP の勝者決定、予算の中での最適の指標（設計 §4 軸3・§5・§6・§8）。"""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate, optimum
from sim.scenario import Scenario
from sim.solve import solve_exact, solve_milp
from sim.world import make_world

MECHS = engine.MECHANISMS


# --- §8-2 単品のとき、MILP が LSA と同じ余剰 ---

@pytest.mark.parametrize("params", [dict(), dict(spec_dims=3, hard_share=0.5),
                                    dict(n_types=3), dict(pref_concentration=0.8)])
@pytest.mark.parametrize("seed", range(4))
def test_milp_matches_lsa_on_single_items(params, seed):
    w = make_world(Scenario(n_buyers=50, n_sellers=40, **params), seed)
    bids = w.bids()
    assert bids and all(len(b.items) == 1 for b in bids)
    lsa = sum(bids[k].surplus for k in solve_exact(bids, w.n_buyers, w.n_sellers))
    mip = sum(bids[k].surplus for k in solve_milp(bids, w.n_buyers, w.n_sellers))
    assert mip == pytest.approx(lsa, rel=1e-9, abs=1e-12)


# --- §8-3 組のとき、小さな例で MILP が全列挙の最適と一致 ---

def _brute_force(w, within_budget):
    """各買い手が「何も受け取らない」か、品の任意の組み合わせ（単品の買い手は1品、組の買い手は
    k 品）を受け取る、のすべての割り当ての中の最大の余剰。候補の打ち切りは使わない。"""
    budget = w.budget
    options = []
    for i in range(w.n_buyers):
        size = int(w.bundle_size[i])
        opts = []
        combos = list(itertools.combinations(range(w.n_sellers), size))
        for items, g in zip(combos, w.gains([(i, items) for items in combos])):
            if g > 0 and (not within_budget or w.c[list(items)].sum() <= budget[i]):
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


SMALL = [Scenario(n_buyers=6, n_sellers=8, n_types=3, bundle_share=0.5, bundle_size=k)
         for k in (2, 3)]


@pytest.mark.parametrize("sc", SMALL, ids=lambda sc: f"k{sc.bundle_size}")
@pytest.mark.parametrize("within_budget", [False, True])
def test_milp_matches_brute_force_on_small_bundles(sc, within_budget):
    # 買い手×品の MILP（最適）が、候補を打ち切らない全列挙の最適と一致する（§8-3）
    n_bundle_won = 0
    for seed in range(20):
        w = make_world(sc, seed)
        opt = optimum(w, within_budget=within_budget)
        assert sum(w.gains(opt)) == pytest.approx(_brute_force(w, within_budget), rel=1e-9,
                                                  abs=1e-12), seed
        n_bundle_won += sum(len(items) > 1 for _, items in opt)
    assert n_bundle_won > 0  # 組が実際に選ばれる例を含む


@pytest.mark.parametrize("sc", SMALL, ids=lambda sc: f"k{sc.bundle_size}")
def test_intent_m0_matches_brute_force_within_budget(sc):
    # インテント型（M=0・正確な宣言）は、予算の中での全列挙の最適に届く
    for seed in range(20):
        w = make_world(sc, seed)
        trades = engine.intent(w, sc, seed)
        got = sum(w.gains([(tr.buyer, tr.items) for tr in trades]))
        assert got == pytest.approx(_brute_force(w, True), rel=1e-9, abs=1e-12), seed


# --- §8-4 軸1・2・3の組み合わせで、取引の妥当性と効率 ---

BUNDLES = [dict(),
           dict(n_types=3),
           dict(n_types=3, bundle_share=0.4, bundle_size=2),
           dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2),
           dict(n_types=3, bundle_share=0.3, bundle_size=3, complementarity=0.2),
           dict(n_types=3, bundle_share=0.3, bundle_size=3, complementarity=0.2,
                bundle_candidates_per_type=3)]
GRID = [dict(pref_concentration=k, margin_shift=ms, spec_dims=d, hard_share=h, **bun)
        for k, ms, (d, h), bun in itertools.product([0.0, 0.7], [0.0, 0.4],
                                                    [(1, 0.0), (3, 0.5)], BUNDLES)]


@pytest.mark.parametrize("params", GRID, ids=lambda p: "-".join(f"{v}" for v in p.values()))
@pytest.mark.parametrize("seed", [0, 1])
def test_axis123_trades_are_valid(params, seed):
    sc = Scenario(n_buyers=40, n_sellers=40, **params)
    w = make_world(sc, seed)
    budget = w.budget
    for name, mech in MECHS.items():
        trades = mech(w, sc, seed)
        assert len({tr.buyer for tr in trades}) == len(trades), name
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        assert all(tr.price <= budget[tr.buyer] + 1e-12 for tr in trades), name
        for tr in trades:
            # 単品の買い手は自分の種類の1品、組の買い手は欲しい種類を1品ずつ（部分だけは買わない）
            assert sorted(w.item_type[list(tr.items)]) == list(np.flatnonzero(w.want[tr.buyer]))
        r = evaluate(w, sc, trades)
        # 最適は候補を打ち切らないので、どの仕組みも最適を超えない（§8-3・§8-4）
        assert r["efficiency"] <= 1.0 + 1e-9, name
        assert r["efficiency_within_budget"] <= 1.0 + 1e-9 or name != "intent"
        if name == "intent":
            assert r["hard_violations"] == 0.0
            assert all(w.c[list(tr.items)].sum() <= tr.price + 1e-12 for tr in trades)
            if sc.bundle_candidates_per_type == 0 or not w.is_bundle.any():
                # 中央の厳密解・正確な宣言（打ち切りなし）・費用なし：予算の中での最適に一致する
                assert r["efficiency_within_budget"] == pytest.approx(1.0, abs=1e-9)
        if not w.is_bundle.any():
            assert math.isnan(r["bundle_trade_rate"])
        else:
            assert 0.0 <= r["bundle_trade_rate"] <= 1.0


def test_intent_exhaustive_m_matches_m0():
    # M が各種類の品の数以上なら、列挙の候補は打ち切りなしと同じなので、
    # 列挙の MILP（M≥1）と買い手×品の MILP（M=0）のインテント型の余剰が一致する
    sc0 = Scenario(n_buyers=30, n_sellers=30, n_types=3, bundle_share=0.5, bundle_size=2)
    sc30 = replace(sc0, bundle_candidates_per_type=30)
    for seed in range(3):
        w0, w30 = make_world(sc0, seed), make_world(sc30, seed)
        r0 = evaluate(w0, sc0, engine.intent(w0, sc0, seed))
        r30 = evaluate(w30, sc30, engine.intent(w30, sc30, seed))
        assert r30["surplus"] == pytest.approx(r0["surplus"], rel=1e-9), seed
        assert r0["bundle_trade_rate"] > 0


def test_bids_refuse_m0_with_bundles():
    sc = Scenario(n_buyers=10, n_sellers=10, n_types=2, bundle_share=1.0, bundle_size=2)
    with pytest.raises(ValueError):
        make_world(sc, 0).bids()


def test_efficiency_within_budget_separates_budget_loss():
    # インテント型は予算を見ない最適には届かないことがあるが、予算の中での最適には届く（§6 追記）
    sc = Scenario(n_buyers=60, n_sellers=60)
    gaps = []
    for seed in range(10):
        w = make_world(sc, seed)
        r = evaluate(w, sc, engine.intent(w, sc, seed))
        assert r["efficiency_within_budget"] == pytest.approx(1.0, abs=1e-9)
        gaps.append(1.0 - r["efficiency"])
    assert max(gaps) > 1e-6


# --- 組の価値・予算・候補 ---

def test_bundle_value_and_budget():
    sc = Scenario(n_buyers=30, n_sellers=30, n_types=3, bundle_share=1.0, bundle_size=2,
                  complementarity=0.5)
    w = make_world(sc, 0)
    assert w.is_bundle.all() and (w.bundle_size == 2).all()
    assert np.array_equal(w.budget, w.b * 2)
    assert not w.value_matrix().any()  # 組の一部だけでは価値 0
    i = 0
    t0, t1 = np.flatnonzero(w.want[i])
    j0 = int(np.flatnonzero(w.item_type == t0)[0])
    j1 = int(np.flatnonzero(w.item_type == t1)[0])
    pen = w.penalty_matrix()
    (val,) = w.values([(i, (j0, j1))])
    assert val == pytest.approx(2 * w.v[i] * 1.5 - pen[i, j0] - pen[i, j1])
    other = int(np.flatnonzero(~w.want[i][w.item_type])[0])  # 欲しくない種類の品
    assert w.values([(i, (j0, other))]) == [0.0]
    assert w.values([(i, (j0,))]) == [0.0]


def test_bundle_candidates_are_top_m_product():
    sc = Scenario(n_buyers=20, n_sellers=40, n_types=2, bundle_share=1.0, bundle_size=2,
                  bundle_candidates_per_type=3, complementarity=2.0)
    w = make_world(sc, 1)
    pen, c = w.penalty_matrix(), w.c
    for i in range(w.n_buyers):
        got = {b.items for b in w.bids() if b.buyer == i}
        tops = []
        for tau in (0, 1):
            cand = np.flatnonzero(w.item_type == tau)
            tops.append(set(cand[np.argsort(pen[i, cand] + c[cand], kind="stable")[:3]].tolist()))
        assert got <= set(itertools.product(*map(sorted, tops)))
        assert len(got) <= 9
    assert any(len({b.items for b in w.bids() if b.buyer == i}) == 9 for i in range(20))


def test_single_buyers_use_only_their_type():
    sc = Scenario(n_buyers=40, n_sellers=40, n_types=3)
    w = make_world(sc, 2)
    assert not w.is_bundle.any() and (w.bundle_size == 1).all()
    val = w.value_matrix()
    assert (val[~w.want[:, w.item_type]] == 0).all()
    assert (val[w.want[:, w.item_type]] != 0).any()


def test_sequential_bundle_choice_is_exact():
    # 先着順の組の買い手の選び方（パレート前線で絞る）が、全部の組み合わせを試した最大と一致する
    sc = Scenario(n_buyers=30, n_sellers=45, n_types=3, bundle_share=1.0, bundle_size=3,
                  budget_ratio=(0.3, 0.9), spec_dims=2, hard_share=0.3)
    w = make_world(sc, 5)
    prices = w.c * 1.2
    pen, ok = w.penalty_matrix(), w.feasible_matrix()
    avail = np.random.default_rng(0).uniform(size=w.n_sellers) < 0.7
    n_found = 0
    for i in range(w.n_buyers):
        got = engine._best_bundle(w, i, avail, prices, pen, ok)
        combos = list(itertools.combinations(np.flatnonzero(avail), 3))
        best = 0.0
        for items, val in zip(combos, w.values([(i, items) for items in combos])):
            total = prices[list(items)].sum()
            if total <= w.budget[i] and val - total > best:
                best = val - total
        if got is None:
            assert best == 0.0
        else:
            n_found += 1
            (val,) = w.values([(i, got[0])])
            assert val - got[1] == pytest.approx(best, rel=1e-12)
    assert n_found > 0


def test_coarse_posted_bundle_price_is_sum_of_bin_prices():
    sc = Scenario(n_buyers=60, n_sellers=60, n_types=2, bundle_share=1.0, bundle_size=2,
                  n_bins=2)
    w = make_world(sc, 0)
    trades = engine.coarse_posted(w, sc, 0)
    assert trades
    sb = np.minimum((w.s[:, 0] * 2).astype(int), 1)
    for tr in trades:
        price = 0.0
        for j in tr.items:
            in_bin = (sb == sb[j]) & (w.item_type == w.item_type[j])
            price += w.c[in_bin].mean() * 1.2
        assert tr.price == pytest.approx(price)
        assert len(set(sb[list(tr.items)])) == 1  # 自分の区分から


def test_bundle_size_must_fit_types():
    with pytest.raises(ValueError):
        make_world(Scenario(n_buyers=10, n_sellers=10, n_types=2, bundle_share=0.5,
                            bundle_size=3), 0)


# --- §8-5 軸3の乱数列が他の軸の値を変えない、他の軸が軸3の値を変えない ---

@pytest.mark.parametrize("seed", [0, 3])
def test_axis3_does_not_change_axis12_values(seed):
    base = Scenario(n_buyers=40, n_sellers=30, pref_concentration=0.4, lam_spread=0.6,
                    margin_shift=0.3, spec_dims=3, hard_share=0.5)
    w1 = make_world(base, seed)
    w2 = make_world(replace(base, n_types=3, bundle_share=0.5, bundle_size=2), seed)
    for f in ("v", "b", "t", "w", "hard", "c", "s"):
        assert np.array_equal(getattr(w1, f), getattr(w2, f)), f


@pytest.mark.parametrize("seed", [0, 3])
def test_axis12_and_bundle_share_do_not_change_axis3_draws(seed):
    base = Scenario(n_buyers=40, n_sellers=30, n_types=3, bundle_share=0.4, bundle_size=2)
    w1 = make_world(base, seed)
    w2 = make_world(replace(base, pref_concentration=0.5, margin_shift=0.4, spec_dims=3,
                            hard_share=0.5), seed)
    for f in ("item_type", "want", "is_bundle"):
        assert np.array_equal(getattr(w1, f), getattr(w2, f)), f
    # β を変えても品の種類は同じで、組の買い手は β を上げると増える一方
    w3 = make_world(replace(base, bundle_share=0.8), seed)
    assert np.array_equal(w1.item_type, w3.item_type)
    assert not (w1.is_bundle & ~w3.is_bundle).any()


def test_reproducible_with_bundles():
    sc = Scenario(n_buyers=40, n_sellers=40, n_types=3, bundle_share=0.4, bundle_size=2,
                  spec_dims=2, hard_share=0.3)
    for name, mech in MECHS.items():
        a, b = make_world(sc, 7), make_world(sc, 7)
        assert mech(a, sc, 7) == mech(b, sc, 7), name
