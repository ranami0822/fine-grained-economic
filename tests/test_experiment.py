import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sim.engine import MECHANISMS
from sim.evaluate import evaluate
from sim.experiment import PARAMS, grid, run
from sim.scenario import Scenario
from sim.world import make_world

ROOT = Path(__file__).resolve().parent.parent
SMALL = Scenario(n_buyers=20, n_sellers=20)


def _same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def test_grid_is_cartesian_product():
    scs = grid(SMALL, {"spec_dims": [1, 3], "hard_share": [0, 0.5, 0.8]})
    assert len(scs) == 6
    assert {(s.spec_dims, s.hard_share) for s in scs} == {(d, h) for d in (1, 3) for h in (0, 0.5, 0.8)}
    assert grid(SMALL, {}) == [SMALL]


def test_grid_unknown_parameter_is_error():
    with pytest.raises(TypeError, match="no_such_param"):
        grid(SMALL, {"no_such_param": [1]})


def test_run_row_count_and_determinism():
    scs = grid(SMALL, {"spec_dims": [1, 3]})
    mechs = ["fcfs", "intent"]
    a = run(scs, mechs, [0, 1, 2])
    b = run(scs, mechs, [0, 1, 2])
    assert len(a) == 2 * 2 * 3
    strip = lambda rows: [{k: v for k, v in r.items() if k != "commit"} for r in rows]
    assert all(all(_same(x[k], y[k]) for k in x) for x, y in zip(strip(a), strip(b)))
    assert all(r["commit"] for r in a)


def test_all_off_rows_match_direct_evaluate():
    for row in run([SMALL], list(MECHANISMS), [0, 1]):
        world = make_world(SMALL, row["seed"])
        direct = evaluate(world, SMALL, MECHANISMS[row["mechanism"]](world, SMALL, row["seed"]))
        assert row["active_axes"] == ""
        for k, v in direct.items():
            assert _same(row[k], v), k


def test_unimplemented_axis_is_raised(monkeypatch):
    # 全軸が実装済み（軸7）なので、軸7を実装済みの一覧から一時的に外して確かめる（仕様の変更）
    monkeypatch.setattr("sim.scenario.IMPLEMENTED_AXES", frozenset({"pref_margin", "spec_dims",
                        "bundle", "timing", "declare", "privacy"}))
    with pytest.raises(NotImplementedError):
        run([Scenario(n_buyers=20, n_sellers=20, n_solvers=2)], ["fcfs"], [0])


def test_cli_writes_csv(tmp_path):
    cfg = {"base": {"n_buyers": 20, "n_sellers": 20, "budget_ratio": [0.5, 1.5]},
           "axes": {"spec_dims": [1, 3]}, "mechanisms": ["fcfs", "intent"], "seeds": [0, 1]}
    cfgf, out = tmp_path / "c.json", tmp_path / "sub" / "o.csv"
    cfgf.write_text(json.dumps(cfg))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run([sys.executable, "-m", "sim.experiment", "--config", str(cfgf), "--out", str(out)],
                   cwd=ROOT, env=env, check=True)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header[:len(PARAMS)] == PARAMS
    assert header[len(PARAMS):len(PARAMS) + 3] == ["active_axes", "mechanism", "seed"]
    assert header[-1] == "commit"
    assert len(rows) - 1 == 2 * 2 * 2
