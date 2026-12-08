"""Mesa 導入の確認（2026-12-08）。Mesa 3.5 の API で、seed ごとに再現でき、seed が違えば結果が変わること。
仕組みの規則は Mesa に預けない（CLAUDE.md のライブラリ選定）ので、ここでは進行の再現性だけを見る。"""
import warnings

import mesa


class _Agent(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.x = 0.0

    def step(self):
        self.x += self.model.rng.random()


class _Model(mesa.Model):
    def __init__(self, n, seed):
        super().__init__(rng=seed)
        _Agent.create_agents(self, n)

    def step(self):
        self.agents.shuffle_do("step")


def _run(seed, steps=5, n=10):
    m = _Model(n, seed)
    for _ in range(steps):
        m.step()
    return [a.x for a in m.agents]


def test_mesa_same_seed_reproduces_and_different_seed_differs():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)  # 非推奨の引数（seed=）に戻っていないこと
        assert _run(1) == _run(1)
        assert _run(1) != _run(2)
