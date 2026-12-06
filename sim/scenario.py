"""条件（Scenario）：土台のパラメータと、7つの軸のパラメータ。

既定値は「すべての軸が切」。そのとき今の土台（market・mechanisms・metrics）と同じ結果になる。
設計：research/stage1-intent/sim-design.md §4。
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Scenario:
    # 土台（既存の make_market と仕組みの引数）
    n_buyers: int = 60
    n_sellers: int = 60
    lam_mean: float = 1.0
    value_sigma: float = 0.5
    budget_ratio: tuple[float, float] = (0.5, 1.5)
    markup: float = 0.2
    n_bins: int = 3
    intent_share: float = 0.5  # インテント型の価格：Σ費用 + intent_share × 宣言上の余剰（§5）
    intent_price: str = "share"  # インテント型の価格の規則（§4.1）："share"（§5）か "posted"（定価）
    # AI 交渉（negotiate。§4.2）。軸ではない（AXES に入れない）。negotiate だけが使う
    nego_search: int = 5  # 各期・各回に、買い手のエージェントが欲しい種類ごとに見る品の数
    nego_rounds: int = 3  # 各期の提案の回数

    # 軸1 好みのばらつきと利幅
    pref_concentration: float = 0.0
    lam_spread: float = 1.0
    margin_shift: float = 0.0
    # 軸2 条件の次元、必須条件と好み
    spec_dims: int = 1
    hard_share: float = 0.0
    hard_tol: float = 0.2
    # 軸3 組み合わせ（バンドル）
    n_types: int = 1
    bundle_share: float = 0.0
    bundle_size: int = 2
    complementarity: float = 0.5
    bundle_candidates_per_type: int = 0  # 宣言の表現力 M。0 は打ち切りなし（§4 軸3）
    # 軸4 時期と減衰
    n_periods: int = 1
    patience: int | None = None  # None は n_periods（最後まで待てる）
    decay: float = 1.0
    batch_interval: int = 1
    item_lifetime: int | None = None  # 品の期限 L（§4.1）。None は最後の期まで残る
    # 軸5 表明の誤差と手間
    declare_noise: float = 0.0
    declare_levels: int = 0
    declare_cost: float = 0.0
    # 軸6 プライバシーの費用
    privacy_cost_mean: float = 0.0
    privacy_threshold: float = 1.0
    # 軸7 solver の数
    n_solvers: int = 0
    solver_view: float = 1.0
    solver_entry_cost: float = 0.0
    solver_merge: str = "merge"  # 解の組み合わせ（§4.1）："merge" または "best"（前の動き）


# 軸の名前 → その軸のパラメータ。順番は設計書の軸1〜7。
AXES: dict[str, tuple[str, ...]] = {
    "pref_margin": ("pref_concentration", "lam_spread", "margin_shift"),
    "spec_dims": ("spec_dims", "hard_share", "hard_tol"),
    "bundle": ("n_types", "bundle_share", "bundle_size", "complementarity",
               "bundle_candidates_per_type"),
    "timing": ("n_periods", "patience", "decay", "batch_interval", "item_lifetime"),
    "declare": ("declare_noise", "declare_levels", "declare_cost"),
    "privacy": ("privacy_cost_mean", "privacy_threshold"),
    "solvers": ("n_solvers", "solver_view", "solver_entry_cost", "solver_merge"),
}

# 実装済みの軸。ここに無い軸が切でない Scenario は NotImplementedError にする。
IMPLEMENTED_AXES: frozenset[str] = frozenset({"pref_margin", "spec_dims", "bundle", "timing",
                                             "declare", "privacy", "solvers"})

_DEFAULTS = {f.name: f.default for f in fields(Scenario)}


def axis_names() -> tuple[str, ...]:
    return tuple(AXES)


def axis_is_off(scenario: Scenario, axis: str) -> bool:
    """軸のパラメータがすべて既定値（切）なら True。効果の有無ではなく、値で判定する。"""
    return all(getattr(scenario, p) == _DEFAULTS[p] for p in AXES[axis])


def active_axes(scenario: Scenario) -> tuple[str, ...]:
    return tuple(a for a in AXES if not axis_is_off(scenario, a))


def check_implemented(scenario: Scenario) -> None:
    missing = [a for a in active_axes(scenario) if a not in IMPLEMENTED_AXES]
    if missing:
        detail = ", ".join(f"{a} ({', '.join(AXES[a])})" for a in missing)
        raise NotImplementedError(f"未実装の軸が切になっていない: {detail}")
