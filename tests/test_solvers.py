"""軸7（solver の数）：貪欲 solver の競争、採用、費用（設計 §4 軸7・§6・§8）。"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate
from sim.scenario import Scenario
from sim.solve import (_Options, adopt, greedy_solutions, merge, solve_buyer_item, solve_exact,
                       solve_greedy)
from sim.world import make_world
from test_declare import DECL, OTHER

MECHS = engine.MECHANISMS


def _declared_total(sc, seed):
    w = make_world(sc, seed)
    trades = engine.intent(w, sc, seed)
    d = engine.declare(w, sc, seed)
    return float(sum(d.gains([(tr.buyer, tr.items) for tr in trades], [tr.period for tr in trades])))


# --- 小さな例：S=1・全員を見る・揺らぎ 0 の貪欲を手で計算した値と比べる ---

def _two_by_two(b_a=10.0):
    # 品 X（仕様 0）・Y（仕様 1）、費用 1。買い手 A：v=6, λ=1 → X 5, Y 4。B：v=5.5, λ=3.5 → X 4.5, Y 1。
    w = make_world(Scenario(n_buyers=2, n_sellers=2), 0)
    return replace(w, v=np.array([6.0, 5.5]), b=np.array([b_a, 10.0]),
                   t=np.zeros((2, 1)), w=np.array([[1.0], [3.5]]),
                   c=np.array([1.0, 1.0]), s=np.array([[0.0], [1.0]]))


def test_greedy_matches_hand_computation():
    w = _two_by_two()
    everyone = np.ones(2, dtype=bool)
    # A（最良 5）が先に X を取り、B は残った Y（1）。厳密解は A-Y + B-X = 8.5
    assert greedy_solutions(w, 0, everyone, everyone, 1, 1.0, seed=0, jitter=0.0) == \
        [[((0, (0,)), 5.0), ((1, (1,)), 1.0)]]
    exact = sum(w.gains([(bd.buyer, bd.items) for bd in
                         [w.bids()[k] for k in solve_exact(w.bids(), 2, 2)]]))
    assert exact == pytest.approx(8.5)


def test_greedy_respects_budget():
    # A の予算 0.5 < 費用 1：A は何も取らず、B が X（4.5）
    w = _two_by_two(b_a=0.5)
    everyone = np.ones(2, dtype=bool)
    assert greedy_solutions(w, 0, everyone, everyone, 1, 1.0, seed=0, jitter=0.0) == \
        [[((1, (0,)), 4.5)]]


@pytest.mark.parametrize("M", [0, 2])
@pytest.mark.parametrize("k", [2, 3])
def test_one_buyer_greedy_is_exact_for_bundles(M, k):
    # 買い手が1人なら、貪欲の最良の選択肢は厳密解と同じ余剰（組の選択肢の探し方が厳密）
    nonzero = 0
    for seed in range(8):
        sc = Scenario(n_buyers=1, n_sellers=12, spec_dims=2, hard_share=0.3, n_types=3,
                      bundle_share=1.0, bundle_size=k, bundle_candidates_per_type=M)
        w = make_world(sc, seed)
        one = np.ones(1, dtype=bool)
        items = np.ones(w.n_sellers, dtype=bool)
        (sol,) = greedy_solutions(w, 0, one, items, 1, 1.0, seed, jitter=0.0)
        got = sum(s for _, s in sol)
        if M == 0:
            pairs = solve_buyer_item(w, w.budget, at=0, buyers=one, items=items)
        else:
            bids = [bd for bd in w.bids(at=0) if sum(w.c[j] for j in bd.items) <= w.budget[bd.buyer]]
            pairs = [(bids[q].buyer, bids[q].items) for q in solve_exact(bids, 1, w.n_sellers)]
        assert got == pytest.approx(sum(w.gains(pairs, [0] * len(pairs))), abs=1e-9)
        assert [p for p, _ in sol] == pairs
        nonzero += got > 0
    assert nonzero > 0


# --- S を増やすと宣言上の余剰の和が減らない（同じ乱数で、S 個の解は S+1 個の解の先頭） ---
# "best"（最大の解だけを採用）の性質。§4.1 で既定が "merge" になったので solver_merge="best" を明示する
# （"merge" は解を組み合わせる貪欲なので S について単調とは限らない）。

MONO = [dict(), dict(spec_dims=2, hard_share=0.3, declare_noise=0.2),
        dict(n_types=3, bundle_share=0.4, bundle_size=2),
        dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2)]


@pytest.mark.parametrize("params", MONO)
def test_more_solvers_never_lower_declared_surplus(params):
    strict = 0
    for seed in range(6):
        totals = [_declared_total(Scenario(n_buyers=30, n_sellers=30, n_solvers=S, solver_view=0.7,
                                           solver_merge="best", **params), seed)
                  for S in range(1, 6)]
        assert all(a <= b + 1e-12 for a, b in zip(totals, totals[1:])), totals
        strict += totals[-1] > totals[0] + 1e-12
    assert strict > 0  # 競争が効く（採用の規則が最大を選んでいる）


def test_solver_draws_are_prefix_across_s():
    w = make_world(Scenario(n_buyers=30, n_sellers=30, n_types=3, bundle_share=0.4), 2)
    b, it = np.ones(30, dtype=bool), np.ones(30, dtype=bool)
    three = greedy_solutions(w, 0, b, it, 3, 0.6, seed=2)
    four = greedy_solutions(w, 0, b, it, 4, 0.6, seed=2)
    assert three == four[:3]


def test_lower_view_fewer_trades_on_average():
    # S=1 で比べる（§4.1 の補充が入ってから、S=3・見る割合 0.5 では 87.5% の買い手が見られ、
    # 取引の数が見る割合 1.0 とほぼ同じになる。見る割合の効果は S=1 で確かめる）
    def mean_trades(view):
        sc = Scenario(n_buyers=40, n_sellers=40, n_solvers=1, solver_view=view)
        return np.mean([len(engine.intent(make_world(sc, s), sc, s)) for s in range(10)])
    assert mean_trades(0.5) < mean_trades(1.0)


# --- 費用 ---

@pytest.mark.parametrize("timing", [dict(), dict(n_periods=3, batch_interval=1)])
def test_solver_cost_is_s_times_entry_cost(timing):
    sc = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, declare_cost=0.02,
                  privacy_cost_mean=0.3, n_solvers=3, solver_view=0.8, solver_entry_cost=0.05,
                  **timing)
    seed = 1
    w = make_world(sc, seed)
    for name, mech in MECHS.items():
        r = evaluate(w, sc, mech(w, sc, seed), mechanism=name, seed=seed)
        expected = 3 * 0.05 if name == "intent" else 0.0  # バッチの数によらず1回
        assert r["solver_cost_total"] == pytest.approx(expected)
        assert r["surplus"] == pytest.approx(r["gross_surplus"] - r["declare_cost_total"]
                                             - r["privacy_cost_total"] - expected)


@pytest.mark.parametrize("bad", [dict(n_solvers=-1), dict(n_solvers=1, solver_view=0.0),
                                 dict(n_solvers=1, solver_merge="union"),
                                 dict(n_solvers=1, solver_view=1.5),
                                 dict(n_solvers=1, solver_entry_cost=-0.1)])
def test_bad_solver_params_raise(bad):
    sc = Scenario(n_buyers=10, n_sellers=10, **bad)
    w = make_world(sc, 0)
    with pytest.raises(ValueError, match="軸7"):
        engine.intent(w, sc, 0)


# --- 軸7は軸1〜6の値を変えない ---

def test_axis7_does_not_change_other_axes():
    base = dict(n_buyers=30, n_sellers=30, spec_dims=2, hard_share=0.3, n_types=3,
                bundle_share=0.3, n_periods=3, decay=0.9, declare_noise=0.2, declare_cost=0.01,
                privacy_cost_mean=0.4)
    off, on = Scenario(**base), Scenario(**base, n_solvers=3, solver_view=0.5,
                                         solver_entry_cost=0.1)
    seed = 4
    w0, w1 = make_world(off, seed), make_world(on, seed)
    for f in ("v", "b", "t", "w", "hard", "c", "s", "item_type", "want", "is_bundle", "arrive",
              "listed", "deadline"):
        assert np.array_equal(getattr(w0, f), getattr(w1, f)), f
    d0, d1 = engine.declare(w0, off, seed), engine.declare(w1, on, seed)
    for f in ("v", "t", "w", "hard"):
        assert np.array_equal(getattr(d0, f), getattr(d1, f)), f
    for a, b in zip(engine.participant_costs(w0, off, seed), engine.participant_costs(w1, on, seed)):
        assert np.array_equal(a, b)
    for name in ("fcfs", "pay_order", "coarse_posted"):
        assert MECHS[name](w0, off, seed) == MECHS[name](w1, on, seed), name
    # S=0 は中央の厳密解（view・費用の値に依らず同じ取引）
    s0 = replace(on, n_solvers=0)
    assert engine.intent(w0, off, seed) == engine.intent(w1, s0, seed)


# --- どの軸の組み合わせでも不変条件（軸1〜7） ---

SOLV = [dict(n_solvers=S, solver_view=v) for S, v in itertools.product([0, 1, 3], [1.0, 0.5])]
GRID7 = [dict(**o, **d, **s) for o, d, s in itertools.product(OTHER, DECL, SOLV)]


@pytest.mark.parametrize("params", GRID7, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_axis1234567_trades_are_valid(params):
    sc = Scenario(n_buyers=30, n_sellers=30, solver_entry_cost=0.02, **params)
    seed = 3
    w = make_world(sc, seed)
    budget = w.budget
    for name, mech in MECHS.items():
        trades = mech(w, sc, seed)
        assert len({tr.buyer for tr in trades}) == len(trades), name
        items = [j for tr in trades for j in tr.items]
        assert len(set(items)) == len(items), name
        assert all(tr.price <= budget[tr.buyer] + 1e-12 for tr in trades), name
        assert all(tr.price >= float(w.c[list(tr.items)].sum()) - 1e-12 for tr in trades) \
            or name != "intent"
        r = evaluate(w, sc, trades, mechanism=name, seed=seed)
        assert r["efficiency"] <= 1.0 + 1e-9, name
        assert r["surplus"] == pytest.approx(r["gross_surplus"] - r["declare_cost_total"]
                                             - r["privacy_cost_total"] - r["solver_cost_total"])


# --- §4.1 solver の解の組み合わせ（merge） ---

def test_merge_hand_computation():
    # 解0（和 7）：A-X 5、B-Y 2。解1（和 6）：C-Y 4、B-Z 2。解2（和 4.5）：C-W 3、D-X 1.5。
    # 解0 から A-X・B-Y。解1 の C-Y（4）は Y が使用済み、B-Z は B が使用済み。解2 の C-W（3）は採用、
    # D-X は X が使用済み。→ A-X、B-Y、C-W（和 10）。"best" は解0 だけ（和 7）
    A, B, C, D = 0, 1, 2, 3
    X, Y, Z, W = 0, 1, 2, 3
    sols = [[((B, (Y,)), 2.0), ((A, (X,)), 5.0)],
            [((C, (Y,)), 4.0), ((B, (Z,)), 2.0)],
            [((D, (X,)), 1.5), ((C, (W,)), 3.0)]]
    assert merge(sols) == [((A, (X,)), 5.0), ((B, (Y,)), 2.0), ((C, (W,)), 3.0)]
    assert adopt(sols) == 0
    # 組の取引：品のどれかが使用済みなら採用しない
    assert merge([[((0, (0, 1)), 3.0)], [((1, (1, 2)), 2.0), ((2, (2,)), 1.0)]]) == \
        [((0, (0, 1)), 3.0), ((2, (2,)), 1.0)]


MERGE = [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
         dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2),
         dict(spec_dims=2, hard_share=0.3, declare_noise=0.2)]


@pytest.mark.parametrize("params", MERGE)
def test_merge_declared_surplus_at_least_best(params):
    # T=1（バッチ1回）で比べる。T>1 は前のバッチの取引で後のバッチが変わるので、バッチごとに比べる（下）
    more = 0
    for seed in range(5):
        sc = Scenario(n_buyers=30, n_sellers=30, n_solvers=3, solver_view=0.5, **params)
        m = _declared_total(sc, seed)
        b = _declared_total(replace(sc, solver_merge="best"), seed)
        assert m >= b - 1e-12, seed
        more += m > b + 1e-12
    assert more > 0


@pytest.mark.parametrize("t", [0, 2])
def test_merge_at_least_best_per_batch(t):
    sc = Scenario(n_buyers=40, n_sellers=40, n_periods=4, item_lifetime=2, n_types=3,
                  bundle_share=0.4, bundle_size=2)
    for seed in range(4):
        w = make_world(sc, seed)
        buyers = (w.arrive <= t) & (t <= w.deadline)
        sums = {how: sum(s for _, s in solve_greedy(w, t, buyers, w.live(t), 3, 0.5, seed, how))
                for how in ("merge", "best")}
        assert sums["merge"] >= sums["best"] - 1e-12


def test_merge_more_trades_than_best_at_half_view():
    def mean_trades(how):
        sc = Scenario(n_buyers=40, n_sellers=40, n_solvers=3, solver_view=0.5, solver_merge=how)
        return np.mean([len(engine.intent(make_world(sc, s), sc, s)) for s in range(10)])
    assert mean_trades("merge") > mean_trades("best")


def test_merge_default_and_s0_unchanged():
    # 既定は "merge"。S=0（中央の厳密解）では solver_merge は使わない
    assert Scenario().solver_merge == "merge"
    sc = Scenario(n_buyers=30, n_sellers=30, n_types=3, bundle_share=0.4, n_periods=3)
    w = make_world(sc, 1)
    assert engine.intent(w, sc, 1) == engine.intent(w, replace(sc, solver_merge="best"), 1)


# --- §4.1 merge の後の補充（refill） ---

REFILL = [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
          dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2),
          dict(intent_price="posted"), dict(n_periods=3, item_lifetime=1)]


@pytest.mark.parametrize("params", REFILL)
def test_merge_leaves_no_seen_buyer_with_free_option(params):
    # merge の後、どれかの solver に見られた買い手で取引していない人には、残りの品に正の選択肢が無い
    # （§4.1「どの solver にも見られなかった買い手だけが取引できない」）
    n_refilled = 0
    for seed in range(6):
        sc = Scenario(n_buyers=40, n_sellers=40, n_solvers=3, solver_view=0.5, **params)
        w = make_world(sc, seed)
        prices = w.c * (1.0 + sc.markup) if sc.intent_price == "posted" else None
        buyers, items = (w.arrive <= 0) & (0 <= w.deadline), w.live(0)
        info: dict = {}
        sols = greedy_solutions(w, 0, buyers, items, 3, 0.5, seed, prices=prices, info=info)
        got = solve_greedy(w, 0, buyers, items, 3, 0.5, seed, "merge", prices=prices)
        traded = {i for (i, _), _ in got}
        avail = items.copy()
        for (_, its), _ in got:
            avail[list(its)] = False
        opts = _Options(w, 0, buyers, items, prices)
        for i in info["seen"] - traded:
            assert opts.best(i, avail) is None, (seed, i)
        assert traded <= info["seen"]
        n_refilled += len(got) - len(merge(sols))
    assert n_refilled > 0


def test_refill_hand_computation():
    # 2×2（_two_by_two）：A は X 5・Y 4、B は X 4.5・Y 1。解0 が A-X、解1 が B-X だと、merge は A-X だけ。
    # 補充で B が残りの Y（1）を取る。
    from sim.solve import refill
    w = _two_by_two()
    items = np.ones(2, dtype=bool)
    buyers = np.ones(2, dtype=bool)
    opts = _Options(w, 0, buyers, items)
    first = {0: opts.best(0, items), 1: opts.best(1, items)}
    merged = merge([[((0, (0,)), first[0][1])], [((1, (0,)), first[1][1])]])
    assert [i for (i, _), _ in merged] == [0]
    out = refill(merged, items, dict(opts=opts, first=first, seen={0, 1}))
    assert [(i, its) for (i, its), _ in out] == [(1, (1,))]
