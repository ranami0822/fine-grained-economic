"""段階2・道具A：ピア予測の支払い規則を、小さなゲームで厳密に調べる。乱数なし。

設計：research/stage2-liars/sim-design.md §0。支払い規則の出典は research/stage2-liars/literature/P-peerpred-escrow.md
（R5 = RBTS、R60 = Jurca & Faltings 2009、R4 = Ghosh ほか）。式は P-peerpred-escrow.md の記述に従う。

模型：N 人。商品の型 θ∈{良,悪}（事前 pg）。各人の信号 o∈{0,1} は θ のもとで独立に、P(o=1|良)=a、P(o=1|悪)=b。
報告 r∈{0,1}。純粋戦略は 4 つ（信号→報告）：真実 (0,1)、反転 (1,0)、常に1 (1,1)、常に0 (0,0)。
支払い規則 τ(r, n)：自分の報告 r と、他の N−1 人のうち 1 を報告した人数 n の関数（R60 §2 の形）。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import linprog

TRUTH, LIE, POS, NEG = (0, 1), (1, 0), (1, 1), (0, 0)
STRATS = {"真実": TRUTH, "反転": LIE, "常に1": POS, "常に0": NEG}
TOL = 1e-9


@dataclass(frozen=True)
class Prior:
    pg: float = 0.5   # P(良)
    a: float = 0.8    # P(o=1 | 良)
    b: float = 0.2    # P(o=1 | 悪)

    def p_o(self, o: int) -> float:
        p1 = self.pg * self.a + (1 - self.pg) * self.b
        return p1 if o == 1 else 1 - p1

    def p_theta_given_o(self, o: int) -> tuple[float, float]:
        """(P(良|o), P(悪|o))"""
        lg = self.a if o == 1 else 1 - self.a
        lb = self.b if o == 1 else 1 - self.b
        z = self.pg * lg + (1 - self.pg) * lb
        return self.pg * lg / z, (1 - self.pg) * lb / z


def _binom(n_trials: int, p: float) -> np.ndarray:
    return np.array([comb(n_trials, k) * p**k * (1 - p) ** (n_trials - k) for k in range(n_trials + 1)])


def report_count_dist(prior: Prior, o: int, groups: list[tuple[int, tuple[int, int]]]) -> np.ndarray:
    """自分の信号 o を条件に、他の人（groups = [(人数, 戦略), ...]）のうち 1 を報告する人数 n の分布。"""
    n_others = sum(c for c, _ in groups)
    dist = np.zeros(n_others + 1)
    for theta_prob, q in zip(prior.p_theta_given_o(o), (prior.a, prior.b)):
        d = np.array([1.0])
        for count, s in groups:
            r1 = q * s[1] + (1 - q) * s[0]  # θ のもとで 1 を報告する確率
            d = np.convolve(d, _binom(count, r1))
        dist += theta_prob * d
    return dist


def expected_payoff(tau: np.ndarray, prior: Prior, own: tuple[int, int], groups, effort: float = 0.0) -> float:
    """tau[r][n]。own の戦略で、groups の他の人に対して得る期待支払い（信号を使う戦略は effort を引く）。"""
    u = 0.0
    for o in (0, 1):
        dist = report_count_dist(prior, o, groups)
        u += prior.p_o(o) * float(tau[own[o]] @ dist)
    return u - (effort if own[0] != own[1] else 0.0)


def analyze(tau: np.ndarray, prior: Prior, N: int, effort: float = 0.0) -> dict:
    """対称な純粋戦略の均衡、共謀の利得、努力の費用の境目を表にする。"""
    names = list(STRATS)
    u = {s: expected_payoff(tau, prior, STRATS[s], [(N - 1, STRATS[s])], effort) for s in names}
    eq = []
    for s in names:
        best_dev = max(expected_payoff(tau, prior, STRATS[d], [(N - 1, STRATS[s])], effort) for d in names)
        if best_dev <= u[s] + TOL:
            eq.append(s)
    u_truth_free = expected_payoff(tau, prior, TRUTH, [(N - 1, TRUTH)], 0.0)
    coalition = {}
    for s in ("反転", "常に1", "常に0"):
        for k in range(2, N + 1):
            groups = [(k - 1, STRATS[s])] + ([(N - k, TRUTH)] if N - k > 0 else [])
            coalition[(s, k)] = expected_payoff(tau, prior, STRATS[s], groups, effort)
    # 努力の費用の境目：他が真実のとき、常に1／常に0 に外れて得をし始める費用 e*
    dev_const = max(expected_payoff(tau, prior, STRATS[d], [(N - 1, TRUTH)], 0.0) for d in ("常に1", "常に0"))
    return dict(u=u, equilibria=eq, u_truth=u["真実"], u_truth_free=u_truth_free,
                lie_equilibria=[s for s in eq if s != "真実"],
                lie_eq_beats_truth=[s for s in eq if s != "真実" and u[s] > u["真実"] + TOL],
                # 均衡でなくても、全員がその嘘を（拘束力のある約束で）とれば真実より高く払われる戦略
                lie_profile_beats_truth=[s for s in names if s != "真実" and u[s] > u["真実"] + TOL],
                truth_is_eq="真実" in eq, coalition=coalition,
                effort_threshold=u_truth_free - dev_const)


# ---------------------------------------------------------------- 支払い規則（tau[r][n]、n=0..N−1）

def rule_agreement(N: int) -> np.ndarray:
    """規則A：一致報酬（無作為な他の1人と同じ報告なら1）。期待値は一致した人の割合。"""
    n = np.arange(N)
    return np.array([(N - 1 - n) / (N - 1), n / (N - 1)])


def _truthful_dists(prior: Prior, N: int):
    return {o: report_count_dist(prior, o, [(N - 1, TRUTH)]) for o in (0, 1)}


def _ic_rows(prior: Prior, N: int, lam: float):
    """誘因両立（他が真実のとき真実が最適、余裕 lam）：A_ub x ≤ b_ub の行。変数 x = [τ(0,0..N−1), τ(1,0..N−1)]。"""
    d = _truthful_dists(prior, N)
    rows, rhs = [], []
    # o=1：Σ Pr[n|1](τ(1,n) − τ(0,n)) ≥ lam
    rows.append(np.concatenate([d[1], -d[1]])); rhs.append(-lam)
    # o=0：Σ Pr[n|0](τ(0,n) − τ(1,n)) ≥ lam
    rows.append(np.concatenate([-d[0], d[0]])); rhs.append(-lam)
    return rows, rhs, d


def _objective(prior: Prior, d) -> np.ndarray:
    """正直な報告者への期待支払い（τ(0,·) の係数と τ(1,·) の係数）。"""
    return np.concatenate([prior.p_o(0) * d[0], prior.p_o(1) * d[1]])


def rule_min_cost(prior: Prior, N: int, lam: float = 1.0) -> np.ndarray | None:
    """規則B：R60 LP 3.1。誘因両立を満たす期待支払い最小の規則。"""
    rows, rhs, d = _ic_rows(prior, N, lam)
    res = linprog(_objective(prior, d), A_ub=np.array(rows), b_ub=rhs, bounds=[(0, None)] * (2 * N), method="highs")
    return res.x.reshape(2, N) if res.success else None


def min_cost_closed_form(prior: Prior, N: int, lam: float = 1.0) -> np.ndarray:
    """R60 命題3.1 の閉じた式（P-peerpred-escrow.md）。LP の解と一致するはず（テストで確認）。"""
    d = _truthful_dists(prior, N)
    D = d[1][N - 1] * d[0][0] - d[0][N - 1] * d[1][0]
    tau = np.zeros((2, N))
    tau[0, 0] = lam * (d[0][N - 1] + d[1][N - 1]) / D
    tau[1, N - 1] = lam * (d[0][0] + d[1][0]) / D
    return tau


def rule_collusion_safe(prior: Prior, N: int, lam: float = 1.0, eps: float = 1e-3) -> np.ndarray | None:
    """規則C：規則B の制約に、対称な嘘の戦略（常に1・常に0・反転）が均衡にならない制約を足した LP（R60 §4.1.1 式(4)〜(8)）。
    反転の除外は「o=0 側」か「o=1 側」のどちらか一方でよいので、2つの LP を解いて安い方を採る。"""
    rows, rhs, d = _ic_rows(prior, N, lam)
    base = list(zip(rows, rhs))
    def e(r, n):  # τ(r,n) の添字
        return r * N + n
    extra = []
    # 常に1が均衡でない：τ(0,N−1) − τ(1,N−1) ≥ eps（式6）
    v = np.zeros(2 * N); v[e(0, N - 1)] = -1; v[e(1, N - 1)] = 1; extra.append((v, -eps))
    # 常に0が均衡でない：τ(1,0) − τ(0,0) ≥ eps（式7）
    v = np.zeros(2 * N); v[e(1, 0)] = -1; v[e(0, 0)] = 1; extra.append((v, -eps))
    best = None
    for side in (0, 1):
        # 反転が均衡でない：他が反転のとき、自分の信号 o=side で真実の報告 side が反転の報告 1−side より厳密に良い。
        # 他が反転のとき 1 と報告する人数は N−1−n'（n' は他の信号が1の人数、分布 d[o]）
        dist = d[side][::-1]  # 添字 m = N−1−n' に対する確率
        v = np.zeros(2 * N)
        for m in range(N):
            if side == 0:   # 真実=報告0：Σ(τ(0,m) − τ(1,m)) ≥ eps
                v[e(0, m)] -= dist[m]; v[e(1, m)] += dist[m]
            else:           # 真実=報告1：Σ(τ(1,m) − τ(0,m)) ≥ eps
                v[e(1, m)] -= dist[m]; v[e(0, m)] += dist[m]
        A = np.array([r for r, _ in base] + [x for x, _ in extra] + [v])
        b = np.array([c for _, c in base] + [c for _, c in extra] + [-eps])
        res = linprog(_objective(prior, d), A_ub=A, b_ub=b, bounds=[(0, None)] * (2 * N), method="highs")
        if res.success and (best is None or res.fun < best[0]):
            best = (res.fun, res.x.reshape(2, N))
    return best[1] if best else None


def rule_basic_brier(prior: Prior, N: int) -> np.ndarray:
    """規則E：R4 の雑音なし基本形。無作為な他の1人の報告 b_j を、自分の報告 r からの予想 p_r（他人が真実なら
    P(他人の信号=1 | 自分の信号=r)）で当てるブライアー得点 B(p,q) = 1 − 2(p − 2pq + q²)。期待値は他人の報告の割合で平均。"""
    def B(p, q):
        return 1 - 2 * (p - 2 * p * q + q * q)
    pr = {}
    for r in (0, 1):
        pg_o = prior.p_theta_given_o(r)
        pr[r] = pg_o[0] * prior.a + pg_o[1] * prior.b
    n = np.arange(N) / (N - 1)
    return np.array([(1 - n) * B(0, pr[0]) + n * B(1, pr[0]), (1 - n) * B(0, pr[1]) + n * B(1, pr[1])])


# ---------------------------------------------------------------- 規則D：RBTS（R5、n=3 以上）

def _Rq(y: float, x: int) -> float:
    return 2 * y - y * y if x == 1 else 1 - y * y


def rbts_payoff(x_i: int, y_i: float, y_j: float, x_k: int) -> float:
    """R5 式(7)(8)。参照者 j の予測 y_j から影の予測 y'_i を作り、相手 k の情報報告 x_k を当てる。"""
    delta = min(y_j, 1 - y_j)
    y_shadow = y_j + delta if x_i == 1 else y_j - delta
    return _Rq(y_shadow, x_k) + _Rq(y_i, x_k)


def rbts_analyze(prior: Prior, grid: int = 20) -> dict:
    """n=3 の RBTS。各人の戦略：信号 → (x, y)。i の参照者 j=i+1、相手 k=i+2。
    対称な戦略の組について、(x, y∈格子) への一方的な外れを全部試して均衡を調べる。"""
    ys = np.linspace(0, 1, grid + 1)
    p1 = {o: sum(w * q for w, q in zip(prior.p_theta_given_o(o), (prior.a, prior.b))) for o in (0, 1)}  # P(他の信号=1 | o)

    def strat_truth(o):
        return o, p1[o]

    cands = {
        "真実": strat_truth,
        "情報も予測も常に1": lambda o: (1, 1.0),
        "情報も予測も常に0": lambda o: (0, 0.0),
        "情報は反転・予測は反転側": lambda o: (1 - o, p1[1 - o]),
        "情報は常に1・予測は真実": lambda o: (1, p1[o]),
    }

    def joint(profile_i, profile_j, profile_k):
        """全員の信号を (θ, o_i, o_j, o_k) で列挙し、i の期待支払い（i の戦略は信号→(x,y) の関数）を返す。"""
        u = 0.0
        for th, w in ((0, prior.pg), (1, 1 - prior.pg)):
            q = prior.a if th == 0 else prior.b
            for oi, oj, ok in itertools.product((0, 1), repeat=3):
                pr = w * np.prod([q if o == 1 else 1 - q for o in (oi, oj, ok)])
                xi, yi = profile_i(oi)
                _, yj = profile_j(oj)
                xk, _ = profile_k(ok)
                u += pr * rbts_payoff(xi, yi, yj, xk)
        return u

    out = {}
    for name, s in cands.items():
        u_eq = joint(s, s, s)
        # i の信号ごとに最適な (x, y) を探す（信号ごとに分離できる）
        def best_dev():
            tot = 0.0
            for o in (0, 1):
                best = -1e9
                for x in (0, 1):
                    for y in ys:
                        dev = (lambda oo, o=o, x=x, y=y: (x, y) if oo == o else (x, y))
                        # 信号 o のときだけ (x,y)、条件付き期待値を信号 o に限って計算
                        val = 0.0
                        for th, w in ((0, prior.pg), (1, 1 - prior.pg)):
                            q = prior.a if th == 0 else prior.b
                            for oj, ok in itertools.product((0, 1), repeat=2):
                                pr = w * (q if o == 1 else 1 - q) * np.prod([q if z == 1 else 1 - q for z in (oj, ok)])
                                _, yj = s(oj)
                                xk, _ = s(ok)
                                val += pr * rbts_payoff(x, y, yj, xk)
                        best = max(best, val)
                tot += best
            return tot
        out[name] = dict(u=u_eq, best_deviation=best_dev(), is_equilibrium=best_dev() <= u_eq + 1e-9)
    return out
