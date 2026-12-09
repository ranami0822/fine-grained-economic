import numpy as np
import pandas as pd

from sim.need_nt_summarize import g_nt, summarize


def _row(**kw):
    base = dict(source_file="t.csv", need_source="infer_both", price_form="asset", n_buyers=60, seed=0,
                a=1.0, q=0.0, delta=0.0, won_ref=1, won_dev=1, price_ref=0.1, price_dev=0.1,
                need_ref=0.5, need_dev=0.5, w_ref=0.2, G_w=0.0)
    base.update(kw)
    return base


def test_g_nt_formula():
    assert np.allclose(g_nt(np.array([0.1, -0.05]), np.array([0.5, 0.0]), 0.4), [0.1, 0.05])


def test_summarize_counts_price_channel_and_vstar():
    d = pd.DataFrame([
        # 正直な基準：c = w_ref + price_ref = 0.3, d f = 0.5 → c/(d f) = 0.6
        _row(),
        # 同じものを受け取って値下げ（Δp<0, ΔN=0）
        _row(delta=0.5, price_dev=0.07, G_w=0.03),
        # 新しく受け取る：p=0.2, d f=0.1 → v* = 2
        _row(delta=0.5, won_ref=0, price_ref=0.0, need_ref=0.0, price_dev=0.2, need_dev=0.1, G_w=0.1),
    ])
    s = summarize(d)
    assert len(s) == 1
    r = s.iloc[0]
    assert np.isclose(r["v_ref"], 0.6)
    assert r["n_sameN"] == 1 and r["share_sameN_dp_neg"] == 1.0
    assert r["n_bothwon_sameN"] == 1 and r["share_bothwon_dp_neg"] == 1.0
    assert r["n_newwin"] == 1 and np.isclose(r["median_vstar"], 2.0)
    # v_ref=0.6 のとき：1 行目 +0.03、2 行目 −0.2+0.06 < 0
    assert np.isclose(r["share_Gntref_pos"], 0.5)


def test_both_lost_rows_are_not_counted_as_same_good():
    d = pd.DataFrame([_row(), _row(delta=0.5, won_ref=0, won_dev=0, price_ref=0.0, price_dev=0.0,
                                   need_ref=0.0, need_dev=0.0)])
    r = summarize(d).iloc[0]
    assert r["n_sameN"] == 1 and r["share_sameN_dp_neg"] == 0.0
    assert r["n_bothwon_sameN"] == 0 and np.isnan(r["share_bothwon_dp_neg"])


def test_compare_detects_outcome_change_and_price_ratio():
    from sim.need_nt_summarize import compare
    old = pd.DataFrame([_row(focal=1), _row(focal=1, delta=0.5, price_dev=0.06),
                        _row(focal=2), _row(focal=2, delta=0.5, price_dev=0.08)])
    new = pd.DataFrame([_row(focal=1), _row(focal=1, delta=0.5, price_dev=0.1),
                        _row(focal=2), _row(focal=2, delta=0.5, won_dev=0, price_dev=0.0, need_dev=0.0)])
    c = compare(old, new).iloc[0]
    assert c["n_matched"] == 2 and np.isclose(c["share_outcome_same"], 0.5)
    assert np.isclose(c["mean_abs_dp_bothwon_old"], 0.03) and np.isclose(c["mean_abs_dp_bothwon_new"], 0.0)
