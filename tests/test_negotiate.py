"""§4.2 AI 交渉（negotiate）：LLM を使わない分散の交渉。中央の solver（intent）・貪欲 solver（軸7）と比べる。"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from sim import engine
from sim.evaluate import evaluate
from sim.scenario import Scenario
from sim.world import make_world


def _flat(w, v, b, c):
    # 不満の重み 0（仕様のずれが効かない）にして、余剰を v − c だけで手計算できる世界
    return replace(w, v=np.array(v, dtype=float), b=np.array(b, dtype=float),
                   c=np.array(c, dtype=float), w=np.zeros_like(w.w))


# --- 1. 手計算の例：2人が同じ1品を欲しい ---

def test_seller_takes_higher_price():
    sc = Scenario(n_buyers=2, n_sellers=1)
    # 余剰 s = v − c：買い手0 は 1、買い手1 は 2。価格 = c + 0.5·s：1.5 と 2.0。売り手は 2.0 の買い手1 を受ける。
    # 買い手0 は次の回にも試すが、品は売れているので取引なし。
    w = _flat(make_world(sc, 0), v=[2.0, 3.0], b=[10.0, 10.0], c=[1.0])
    assert engine.negotiate(w, sc, 0) == [engine.Trade(1, (0,), 2.0, 0)]
    # 買い手1 の予算を 1.2 にすると、価格は min(2.0, 1.2) = 1.2 < 1.5。売り手は余剰ではなく価格で選ぶので、
    # 余剰の小さい買い手0 を受ける
    w = _flat(make_world(sc, 0), v=[2.0, 3.0], b=[10.0, 1.2], c=[1.0])
    assert engine.negotiate(w, sc, 0) == [engine.Trade(0, (0,), 1.5, 0)]


# --- 2. 組の調整の失敗 ---

def _coordination_world():
    sc = Scenario(n_buyers=3, n_sellers=2, n_types=2, bundle_share=0.5, bundle_size=2)
    w = make_world(sc, 0)
    # 品0 は種類0、品1 は種類1、費用はどちらも 1。
    # 買い手0：組（種類0と1）。価値 2·2·1.5 = 6、余剰 4、価格 2 + 0.5·4 = 4、品あたり 2.0 ずつ。
    # 買い手1：単品（種類1）。余剰 3、価格 2.5 > 2.0 なので品1 は買い手1 を受ける。
    # 買い手2：単品（種類0）。余剰 1、価格 1.5 < 2.0 なので品0 は買い手0 を受けるが、組は品1 で断られて不成立。
    # 回1：品0 は残っている。買い手0 は種類1 の品が無いので提案しない。買い手2 が品0 を 1.5 で買う。
    w = _flat(w, v=[2.0, 4.0, 2.0], b=[10.0, 10.0, 10.0], c=[1.0, 1.0])
    want = np.array([[True, True], [False, True], [True, False]])
    w = replace(w, item_type=np.array([0, 1]), want=want, is_bundle=np.array([True, False, False]))
    return sc, w


def test_bundle_fails_and_its_other_item_stays_available():
    sc, w = _coordination_world()
    assert engine.negotiate(w, sc, 0) == [engine.Trade(1, (1,), 2.5, 0), engine.Trade(2, (0,), 1.5, 0)]
    # 1回だけなら、品0 は組に仮に受けられたまま売れ残る（調整の失敗の損）
    assert engine.negotiate(w, replace(sc, nego_rounds=1), 0) == [engine.Trade(1, (1,), 2.5, 0)]


# --- 3. どの条件でも成り立つこと ---

BUNDLES = [dict(), dict(n_types=3, bundle_share=0.4, bundle_size=2),
           dict(n_types=3, bundle_share=0.4, bundle_size=2, bundle_candidates_per_type=2)]
TIMINGS = [dict(), dict(n_periods=3, patience=2, decay=0.8, item_lifetime=2)]
OTHER = [dict(), dict(spec_dims=2, hard_share=0.3, declare_noise=0.2, declare_cost=0.01,
                      privacy_cost_mean=0.2, pref_concentration=0.5)]
PRICE = [dict(), dict(intent_price="posted", markup=0.3)]
GRID = [dict(**b, **t, **o, **p) for b, t, o, p in itertools.product(BUNDLES, TIMINGS, OTHER, PRICE)]


@pytest.mark.parametrize("params", GRID, ids=lambda p: "-".join(f"{v}" for v in p.values()))
def test_negotiate_trades_are_valid(params):
    sc = Scenario(n_buyers=30, n_sellers=30, **params)
    seed = 2
    w = make_world(sc, seed)
    trades = engine.negotiate(w, sc, seed)
    assert trades
    assert len({tr.buyer for tr in trades}) == len(trades)
    items = [j for tr in trades for j in tr.items]
    assert len(set(items)) == len(items)
    pairs = [(tr.buyer, tr.items) for tr in trades]
    periods = [tr.period for tr in trades]
    declared = engine.declare(w, sc, seed)
    participates, _, _ = engine.participant_costs(w, sc, seed)
    for tr, dval in zip(trades, declared.values(pairs, periods)):
        its = list(tr.items)
        assert participates[tr.buyer]
        assert w.live(tr.period)[its].all()
        assert w.arrive[tr.buyer] <= tr.period <= w.deadline[tr.buyer]
        assert tr.price <= w.budget[tr.buyer] + 1e-12
        if sc.intent_price == "posted":
            assert tr.price == pytest.approx((w.c[its] * 1.3).sum(), rel=1e-12)
            assert dval - tr.price >= -1e-9          # 宣言上の効用 ≥ 0
        else:
            assert w.c[its].sum() <= tr.price + 1e-12
    assert periods == sorted(periods)
    r = evaluate(w, sc, trades, mechanism="negotiate", seed=seed)
    assert r["efficiency"] <= 1.0 + 1e-9


# --- 4. 再現性、軸7と batch_interval を使わない ---

def test_deterministic_and_ignores_solver_axis_and_batching():
    sc = Scenario(n_buyers=40, n_sellers=40, n_types=3, bundle_share=0.3, bundle_size=2,
                  n_periods=3, patience=2)
    w = make_world(sc, 4)
    trades = engine.negotiate(w, sc, 4)
    assert trades and trades == engine.negotiate(w, sc, 4)
    assert trades == engine.negotiate(w, replace(sc, n_solvers=3, solver_view=0.5), 4)
    assert trades == engine.negotiate(w, replace(sc, batch_interval=2), 4)
    assert trades != engine.negotiate(w, replace(sc, nego_search=1), 4)  # 乱数は効いている


# --- 5. 探す範囲が広いほど、平均の効率が高い ---

def test_wider_search_and_more_rounds_raise_mean_efficiency():
    sc = Scenario()  # 60×60
    narrow, wide = [], []
    for seed in range(10):
        w = make_world(sc, seed)
        for out, kw in ((narrow, dict(nego_search=1, nego_rounds=1)),
                        (wide, dict(nego_search=sc.n_sellers, nego_rounds=10))):
            s = replace(sc, **kw)
            out.append(evaluate(w, s, engine.negotiate(w, s, seed), mechanism="negotiate",
                                seed=seed)["efficiency"])
    assert np.mean(wide) > np.mean(narrow)


# --- 6. 全部見えて回が足りれば、結果は極大（余剰が正の取引がもう残らない） ---

@pytest.mark.parametrize("price", ["share", "posted"])
def test_full_search_enough_rounds_is_maximal(price):
    # 単品・T=1・正確な宣言・nego_search ≥ 品の数・nego_rounds = 買い手の数。
    # 理由：見本は残っている品の全部なので、選択肢のある買い手は必ず提案する。単品の提案は、受けられた品が
    # その1品だけなので必ず成立し、提案のある回は1件以上成立する。提案の無い回があれば、状態はその後
    # 変わらない（選択肢のある買い手がいない）。無ければ n_buyers 回で全員が成立する。どちらでも、
    # 最後に、未成立の買い手に、売れ残りの品との余剰が正で予算（と定価の規則）を満たす組は無い。
    sc = Scenario(n_buyers=20, n_sellers=15, intent_price=price, nego_search=15, nego_rounds=20)
    for seed in range(10):
        w = make_world(sc, seed)
        trades = engine.negotiate(w, sc, seed)
        sold = np.zeros(w.n_sellers, dtype=bool)
        for tr in trades:
            sold[list(tr.items)] = True
        left = np.setdiff1d(np.arange(w.n_buyers), [tr.buyer for tr in trades])
        g = w.gain_matrix()[left][:, ~sold]
        if price == "share":
            ok = w.c[~sold][None, :] <= w.budget[left][:, None]
        else:
            p = w.c[~sold] * (1.0 + sc.markup)
            ok = (p[None, :] <= w.budget[left][:, None]) & (g + w.c[~sold][None, :] - p[None, :] >= 0)
        assert not (ok & (g > 0)).any(), seed


# --- 7. 評価：宣言とプライバシーの費用は intent と同じに引く ---

def test_evaluate_subtracts_participant_costs():
    sc = Scenario(n_buyers=30, n_sellers=30, spec_dims=2, declare_cost=0.05, privacy_cost_mean=0.2,
                  n_solvers=2, solver_entry_cost=0.1)
    seed = 3
    w = make_world(sc, seed)
    trades = engine.negotiate(w, sc, seed)
    part, dec, priv = engine.participant_costs(w, sc, seed)
    rn = evaluate(w, sc, trades, mechanism="negotiate", seed=seed)
    ri = evaluate(w, sc, engine.intent(w, sc, seed), mechanism="intent", seed=seed)
    assert dec.sum() > 0
    assert rn["declare_cost_total"] == ri["declare_cost_total"] == pytest.approx(dec.sum())
    assert rn["privacy_cost_total"] == ri["privacy_cost_total"] == pytest.approx(priv.sum())
    assert rn["participation_rate"] == ri["participation_rate"] == part.mean()
    assert rn["solver_cost_total"] == 0.0
    assert rn["surplus"] == pytest.approx(rn["gross_surplus"] - dec.sum() - priv.sum())
    with pytest.raises(ValueError, match="seed"):
        evaluate(w, sc, trades, mechanism="negotiate")


# --- 8. パラメータの範囲 ---

@pytest.mark.parametrize("name", ["nego_search", "nego_rounds"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, 2.0, True])
def test_bad_params_raise(name, bad):
    sc = Scenario(n_buyers=5, n_sellers=5, **{name: bad})
    with pytest.raises(ValueError, match=name):
        engine.negotiate(make_world(sc, 0), sc, 0)


def test_defaults():
    assert (Scenario().nego_search, Scenario().nego_rounds) == (5, 3)


# --- レビューの指摘で足した：同点・費用の比での分け方・見る品の選び方・費用 0 の組 ---

def test_tie_goes_to_smaller_buyer_index():
    sc = Scenario(n_buyers=2, n_sellers=1)
    # 2人とも余剰 2、価格 1 + 0.5·2 = 2.0 で同点。番号の小さい買い手0 が受けられる
    w = _flat(make_world(sc, 0), v=[3.0, 3.0], b=[10.0, 10.0], c=[1.0])
    assert engine.negotiate(w, replace(sc, nego_rounds=1), 0) == [engine.Trade(0, (0,), 2.0, 0)]


def _split_world():
    sc = Scenario(n_buyers=2, n_sellers=2, n_types=2, bundle_share=0.5, bundle_size=2, nego_rounds=1)
    w = _flat(make_world(sc, 0), v=[4.0, 6.0], b=[100.0, 100.0], c=[1.0, 3.0])
    want = np.array([[True, True], [True, False]])
    w = replace(w, item_type=np.array([0, 1]), want=want, is_bundle=np.array([True, False]))
    return sc, w


def test_bundle_price_is_split_by_cost():
    sc, w = _split_world()
    pen, ok = w.penalty_matrix(), w.feasible_matrix()
    value = w._bundle_value(0, (0, 1), pen, ok, 1.0)
    price0 = 4.0 + 0.5 * (value - 4.0)  # 組の価格 = 費用の和 4 + 0.5·余剰
    # 費用の比で分けると品0 には price0·1/4、等分なら price0/2。買い手1 の品0 への価格は 1 + 0.5·5 = 3.5。
    # この世界では 3.5 が両者の間に入るので、比で分けると買い手1 が品0 を取り、組は不成立（1回だけ）。
    assert price0 / 4 < 3.5 < price0 / 2, (value, price0)
    assert engine.negotiate(w, sc, 0) == [engine.Trade(1, (0,), 3.5, 0)]


def test_sample_is_smallest_u_of_stream_8():
    n = 10
    sc = Scenario(n_buyers=1, n_sellers=n, nego_search=1, nego_rounds=1)
    seed = 3
    # 品はどれも余剰が正（v=5、c=1）で同じ。見る1品がそのまま取引になる
    w = _flat(make_world(sc, seed), v=[5.0], b=[10.0], c=[1.0] * n)
    w = replace(w, listed=np.zeros(n, dtype=int))
    u = np.random.default_rng([seed, 8, 0, 0]).random((1, n))
    j = int(np.argmin(u[0]))
    # 番号順（品0）・u が最大の品・乱数列 7 の最小とは違う品になる seed を選んでいる
    u7 = np.random.default_rng([seed, 7, 0, 0]).random((1, n))
    assert j != 0 and j != int(np.argmax(u[0])) and j != int(np.argmin(u7[0]))
    trades = engine.negotiate(w, sc, seed)
    assert [tr.items for tr in trades] == [(j,)]


def test_zero_cost_bundle_does_not_raise():
    sc, w = _split_world()
    w = replace(w, c=np.array([0.0, 0.0]))
    trades = engine.negotiate(w, sc, 0)
    assert all(tr.price >= 0 for tr in trades)
