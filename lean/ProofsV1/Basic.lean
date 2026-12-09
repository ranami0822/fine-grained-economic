/-
仕組み v1 の価格とトークンの性質（research/stage2-liars/plan.md の J-9、mechanism-v1.md）。
価格は資産だけの累進（η=1）：受け取る人の集合 S、申告資産 A、集める額 R（受け取った品の費用の和）として
p_i = R · A_i / Σ_{j∈S} A_j。トークンの上乗せは d̃ = min(1, d̂ + β·t)。
-/
import Mathlib

open Finset

namespace ProofsV1

variable {ι κ : Type*}

/-- 資産だけの累進（η=1）の値段。 -/
noncomputable def price (S : Finset ι) (A : ι → ℝ) (R : ℝ) (i : ι) : ℝ :=
  R * A i / ∑ j ∈ S, A j

/-- T1 収支：集めた額の和は R（受け取った品の費用の和）に等しい。 -/
theorem price_sum (S : Finset ι) (A : ι → ℝ) (R : ℝ) (hpos : 0 < ∑ j ∈ S, A j) :
    ∑ i ∈ S, price S A R i = R := by
  unfold price
  rw [← Finset.sum_div, ← Finset.mul_sum]
  field_simp

/-- T2（前半）払える上限：上限 κ·A_i の和が R 以上なら、誰の値段も上限を超えない。 -/
theorem price_le_cap (S : Finset ι) (A : ι → ℝ) (R c : ℝ) (hA : ∀ i ∈ S, 0 ≤ A i)
    (hpos : 0 < ∑ j ∈ S, A j) (hR : R ≤ c * ∑ j ∈ S, A j) :
    ∀ i ∈ S, price S A R i ≤ c * A i := by
  intro i hi
  unfold price
  rw [div_le_iff₀ hpos]
  calc R * A i ≤ (c * ∑ j ∈ S, A j) * A i := mul_le_mul_of_nonneg_right hR (hA i hi)
    _ = c * A i * ∑ j ∈ S, A j := by ring

/-- T2（後半）逆向き：全員の値段が上限以下なら、R は上限の和以下。 -/
theorem cap_sum_of_price_le_cap (S : Finset ι) (A : ι → ℝ) (R c : ℝ)
    (hpos : 0 < ∑ j ∈ S, A j) (h : ∀ i ∈ S, price S A R i ≤ c * A i) :
    R ≤ c * ∑ j ∈ S, A j := by
  calc R = ∑ i ∈ S, price S A R i := (price_sum S A R hpos).symm
    _ ≤ ∑ i ∈ S, c * A i := Finset.sum_le_sum h
    _ = c * ∑ j ∈ S, A j := by rw [Finset.mul_sum]

/-- T2 まとめ：上限を超えないことは、R ≤ κ·Σ A と同値。 -/
theorem price_le_cap_iff (S : Finset ι) (A : ι → ℝ) (R c : ℝ) (hA : ∀ i ∈ S, 0 ≤ A i)
    (hpos : 0 < ∑ j ∈ S, A j) :
    (∀ i ∈ S, price S A R i ≤ c * A i) ↔ R ≤ c * ∑ j ∈ S, A j :=
  ⟨cap_sum_of_price_le_cap S A R c hpos, price_le_cap S A R c hA hpos⟩

/-- T3 売り手：売り手 j への払いは sold_j·c_j。R をその和と置くと、払いの和は集めた額に等しく、
各売り手は費用ちょうどを受け取る（費用を下回らない）。 -/
theorem sellers_paid_cost {σ : Type*} (T : Finset σ) (sold cost : σ → ℝ)
    (S : Finset ι) (A : ι → ℝ) (hpos : 0 < ∑ j ∈ S, A j) :
    ∑ i ∈ S, price S A (∑ j ∈ T, sold j * cost j) i = ∑ j ∈ T, sold j * cost j ∧
    ∀ j ∈ T, sold j * cost j ≤ sold j * cost j :=
  ⟨price_sum S A _ hpos, fun _ _ => le_rfl⟩

/-- トークンの上乗せ。 -/
noncomputable def boosted (dh β t : ℝ) : ℝ := min 1 (dh + β * t)

/-- T4(a) 上乗せは推し量りを下げず、1 を超えない。 -/
theorem boosted_bounds (dh β t : ℝ) (hdh : dh ≤ 1) (hβ : 0 ≤ β) (ht : 0 ≤ t) :
    dh ≤ boosted dh β t ∧ boosted dh β t ≤ 1 :=
  ⟨le_min hdh (le_add_of_nonneg_right (mul_nonneg hβ ht)), min_le_left _ _⟩

/-- T4(b) 一人の上乗せの和は β 以下（トークンの和が 1 以下のとき。t ≥ 0 は要らない）。 -/
theorem boosted_total (K : Finset κ) (dh t : κ → ℝ) (β : ℝ) (hβ : 0 ≤ β)
    (hsum : ∑ k ∈ K, t k ≤ 1) :
    ∑ k ∈ K, (boosted (dh k) β (t k) - dh k) ≤ β := by
  calc ∑ k ∈ K, (boosted (dh k) β (t k) - dh k) ≤ ∑ k ∈ K, β * t k := by
        apply Finset.sum_le_sum
        intro k _
        have : boosted (dh k) β (t k) ≤ dh k + β * t k := min_le_right _ _
        linarith
    _ = β * ∑ k ∈ K, t k := by rw [Finset.mul_sum]
    _ ≤ β * 1 := mul_le_mul_of_nonneg_left hsum hβ
    _ = β := mul_one β

/-- T4(c) 人 j の上乗せは、人 j のトークンだけで決まる（他人のトークンは効かない）。 -/
theorem boosted_local (dh : ι → κ → ℝ) (β : ℝ) (t t' : ι → κ → ℝ) (j : ι) (h : t j = t' j) :
    (fun k => boosted (dh j k) β (t j k)) = (fun k => boosted (dh j k) β (t' j k)) := by
  rw [h]

/-- T5 資産の嘘は得になる：他の人の資産の和 O > 0、R > 0 を固定すると、自分の申告資産 a の値段
R·a/(a + O) は a について狭義に増える。資産を小さく申告すると値段が下がる。 -/
theorem price_strictMono_own_asset (R O a a' : ℝ) (hR : 0 < R) (hO : 0 < O) (ha : 0 ≤ a)
    (hlt : a < a') : R * a / (a + O) < R * a' / (a' + O) := by
  have h1 : 0 < a + O := by linarith
  have h2 : 0 < a' + O := by linarith
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith [mul_pos hR hO]

end ProofsV1
