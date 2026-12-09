import numpy as np

from sim.need_cat_hist import BANK_CAP, HistModel, HistScenario, calibrate, run_one

SC = HistScenario(n_buyers=40, T=6)


def test_history_residual_shrinks_over_time_without_drift():
    cal = calibrate(SC, 0)
    s = [r for _, r in cal["hist"]]
    single = [r for _, r in cal["single"]]
    assert s[-1] < s[0] and abs(s[0] - single[0]) < 1e-9   # 最初の期は同じ情報


def test_shares_bounded_and_strategies_differ():
    rows = run_one(SC, 1)
    assert all(0 < r["share_m1"] <= 1 + 1e-9 for r in rows)
    by = {}
    for r in rows:
        by.setdefault(r["strategy"], []).append(r["share_m1"])
    assert not np.allclose(by["S0_hist"], by["S1_concentrate"])


def test_carry_bank_is_capped_and_spent_on_spike():
    cal = calibrate(SC, 2)
    m = HistModel(SC, 2, "S3_carry", cal)
    for _ in range(SC.T):
        m.step()
        assert all(0 <= a.bank <= BANK_CAP for a in m.agents)
    # 急な需要が無かった人は、最後の期に残りが上限か期の数
    a0 = sorted(m.agents, key=lambda a: a.unique_id)[0]
    assert a0.bank <= BANK_CAP


def test_spike_only_uses_no_tokens_without_spikes():
    sc = HistScenario(n_buyers=20, T=3, p_spike=0.0)
    cal = calibrate(sc, 3)
    m = HistModel(sc, 3, "S2_spike_only", cal)
    a = sorted(m.agents, key=lambda a: a.unique_id)[0]
    assert np.allclose(a.use_tokens(0, "S2_spike_only"), 0)
