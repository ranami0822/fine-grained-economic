import numpy as np

from sim.need_eff import _y3_task, liar_mask


def test_liar_mask_is_nested_and_sized():
    ms = [liar_mask(50, 3, phi) for phi in (0.0, 0.1, 0.3, 0.6, 1.0)]
    assert [int(m.sum()) for m in ms] == [0, 5, 15, 30, 50]
    for a, b in zip(ms, ms[1:]):
        assert not (a & ~b).any()


def test_upper_is_at_least_any_allocation_and_y3_shares_are_at_most_one():
    rows = _y3_task(({"rho": 0.0, "price_need": 0, "n_buyers": 30, "n_sellers": 20}, 0))
    shares = np.array([r["need_met_share"] for r in rows])
    assert (shares <= 1 + 1e-9).all() and (shares > 0).all()
    # 全員が同じ申告 q=1 なら、申告の需要度は全員 1 で情報が無い（φ=1 の行がある）
    assert any(r["candidate"] == "A" and r["phi"] == 1.0 and r["level"] == 1.0 for r in rows)
