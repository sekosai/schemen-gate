/-
Copyright (c) 2026 Ryan R. All rights reserved.
Released under Apache 2.0; see LICENSES/Apache-2.0.txt.
Authors: Ryan R
-/
import GateSecurity

/-!
# AttentionLeakage — Perturbation Algebra of the Dot-Product Score

Local algebra for one unnormalized attention score `∑ j, q j * k j`
under a perturbation of the query or key.  "Contamination" in the
historical theorem names means only this score change.  It is not a
statement that one tenant's data reaches another tenant.

## Statement of Results

**Perturbation decomposition.**  The change in the j-th score
contribution under (q ↦ q+Δq, k ↦ k+Δk) is exactly
  Δscore_j = Δq_j · k_j + q_j · Δk_j + Δq_j · Δk_j

**Score-change witness** (`contamination_unavoidable`).  For any
Δq ≠ 0 there EXISTS a real key vector whose complete score changes.
The witness k = Δq is chosen from all of ℝⁿ.

**Coordinate magnitude.**  |Δq_j · k_j| = |Δq_j| · |k_j|.

**Masking.**  A mask that is zero at j removes the j-th contribution
for every key; a mask that is one at j leaves it unchanged.  A query
masked to one regime of a valid partition therefore receives no
contribution from another regime's coordinates.

**Coordinate sensitivity.**  (Δq_j · k_j)² = Δq_j² · k_j².

## What these results do not establish

The step from a score change to an observable cross-tenant effect
needs premises that are not formalized here:

1. *Cancellation.*  A non-zero coordinate change does not imply a
   non-zero total: §3 checks a perturbation and key for which every
   coordinate changes and the sum does not.
2. *Reachable keys.*  The witness is an arbitrary real vector.  No
   theorem shows that a trained key projection produces it, or how
   often a perturbed score changes on real inputs.
3. *Softmax invariance.*  Equal shifts of every score leave the
   attention weights unchanged, also checked in §3.
4. *Propagation.*  Nothing here follows a score change through the
   value projection, later layers, or decoding to an output.
5. *Exposure.*  A perturbation reaches another tenant only if routing,
   batching, caching, or shared training applies it to that tenant's
   request.  A correctly routed private adapter does not do so.

These are results about coordinates inside one dense head.  They do
not show that attention cannot be separated by regime: complete
per-regime attention state is a different construction and is outside
this module.  Whether an effect occurs in a given model is an
empirical question for the experiments.

## Axioms

ZERO new axioms.  All proofs derive from real arithmetic
and V1 (GateSecurity).
-/

set_option autoImplicit false

noncomputable section

namespace Schemen.AttentionLeakage

open Schemen


-- ════════════════════════════════════════════════════════════
-- §1. ATTENTION SCORE — POINTWISE CONTRIBUTION
--
-- The attention score QK^T = ∑_j q_j k_j.  We work
-- dimension-by-dimension: the j-th contribution is q_j * k_j.
-- The full score is the sum of these over all j.
-- ════════════════════════════════════════════════════════════

/-- The j-th dimension's contribution to the dot-product
    attention score.  The full score is ∑_j attnContrib q k j. -/
def attnContrib {n : ℕ} (q k : Vec n) (j : Fin n) : ℝ :=
  q j * k j


-- ════════════════════════════════════════════════════════════
-- §2. PERTURBATION DECOMPOSITION
--
-- When LoRA perturbs the query projection (q ↦ q + Δq) and/or
-- the key projection (k ↦ k + Δk), the change in each
-- dimension's score contribution decomposes exactly into
-- first-order cross-terms and a second-order interaction.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (Perturbation Decomposition, Full).**
    The change in the j-th attention score contribution under
    perturbation (q ↦ q+Δq, k ↦ k+Δk) decomposes as:
      Δscore_j = Δq_j · k_j + q_j · Δk_j + Δq_j · Δk_j
    The first two terms are first order in the perturbation; the
    third is the second-order interaction. -/
theorem perturbation_decomp {n : ℕ}
    (q dq k dk : Vec n) (j : Fin n) :
    attnContrib (fun i => q i + dq i) (fun i => k i + dk i) j
      - attnContrib q k j
    = dq j * k j + q j * dk j + dq j * dk j := by
  simp only [attnContrib]
  ring

/-- **Theorem (Query-Only Perturbation).**
    When only the query is perturbed, the score change at
    dimension j is exactly Δq_j · k_j, with no interaction term. -/
theorem query_perturbation {n : ℕ}
    (q dq k : Vec n) (j : Fin n) :
    attnContrib (fun i => q i + dq i) k j - attnContrib q k j
    = dq j * k j := by
  simp only [attnContrib]
  ring

/-- **Theorem (Key-Only Perturbation).**  Symmetric case. -/
theorem key_perturbation {n : ℕ}
    (q k dk : Vec n) (j : Fin n) :
    attnContrib q (fun i => k i + dk i) j - attnContrib q k j
    = q j * dk j := by
  simp only [attnContrib]
  ring


-- ════════════════════════════════════════════════════════════
-- §3. SCORE-CHANGE WITNESSES AND THEIR LIMITS
--
-- A non-zero perturbation changes the score for SOME real key.
-- The two examples at the end check why that existence result
-- does not imply an observable change for a given key.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (Coordinate Witness).**
    If the perturbation is non-zero at dimension j, the key
    value k_j = 1 produces a non-zero change in that
    dimension's contribution. -/
theorem contamination_witness {n : ℕ}
    (dq : Vec n) (j : Fin n) (hdq : dq j ≠ 0) :
    dq j * (1 : ℝ) ≠ 0 := by
  rwa [mul_one]

/-- **Theorem (Score-Change Witness).**
    For every non-zero query perturbation there exists a key
    vector for which the complete score, summed over all
    dimensions, changes.  The witness is k = Δq, whose score
    change is ∑ j, Δq_j² > 0.

    The historical name overstates the result.  This is existence
    over all real keys, not a claim that every key, a typical key,
    or any key reachable in a trained model shows a change. -/
theorem contamination_unavoidable {n : ℕ}
    (dq : Vec n) (h : ∃ j, dq j ≠ 0) :
    ∃ k : Vec n, ∑ j, attnContrib dq k j ≠ 0 := by
  obtain ⟨j, hj⟩ := h
  refine ⟨dq, ne_of_gt ?_⟩
  exact Finset.sum_pos' (fun i _ => mul_self_nonneg (dq i))
    ⟨j, Finset.mem_univ j, mul_self_pos.mpr hj⟩

/-- **Theorem (Both Signs Occur).**
    A non-zero perturbation at j raises that dimension's
    contribution for some key value and lowers it for another. -/
theorem antialigned_witness {n : ℕ}
    (dq : Vec n) (j : Fin n) (hdq : dq j ≠ 0) :
    (∃ kval : ℝ, 0 < dq j * kval) ∧ (∃ kval : ℝ, dq j * kval < 0) := by
  have hpos : 0 < dq j * dq j := mul_self_pos.mpr hdq
  exact ⟨⟨dq j, hpos⟩, ⟨-dq j, by rw [mul_neg]; exact neg_neg_of_pos hpos⟩⟩

/-- **Control (Cancellation).**  Every coordinate contribution
    changes and the total score does not: Δq = (1, 1), k = (1, -1).
    Coordinate-level change alone does not imply a score change. -/
example : ∃ dq k : Vec 2,
    (∀ j, attnContrib dq k j ≠ 0) ∧ ∑ j, attnContrib dq k j = 0 := by
  refine ⟨![1, 1], ![1, -1], ?_, ?_⟩
  · intro j
    fin_cases j <;> simp [attnContrib]
  · simp [attnContrib, Fin.sum_univ_two]

/-- **Control (Softmax Shift Invariance).**  Adding one constant to
    every score leaves each softmax weight unchanged.  A score
    change alone does not imply an attention-weight change. -/
example {n : ℕ} (z : Vec n) (c : ℝ) (i : Fin n) :
    Real.exp (z i + c) / ∑ j, Real.exp (z j + c)
      = Real.exp (z i) / ∑ j, Real.exp (z j) := by
  simp only [Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero c)


-- ════════════════════════════════════════════════════════════
-- §4. COORDINATE MAGNITUDE
--
-- The absolute change at each dimension is exactly
-- |Δq_j| · |k_j|.  These are per-coordinate identities; they do
-- not bound or determine the sum over dimensions.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (Coordinate Magnitude).**
    The absolute change at dimension j is exactly the product of
    the absolute perturbation and the absolute key value. -/
theorem contamination_magnitude {n : ℕ}
    (dq k : Vec n) (j : Fin n) :
    |dq j * k j| = |dq j| * |k j| :=
  abs_mul (dq j) (k j)

/-- **Theorem (Zero Perturbation, Zero Contamination).**
    If dimension j is not perturbed (Δq_j = 0), its score
    contribution does not change, for ALL key vectors. -/
theorem zero_perturbation_zero_contamination {n : ℕ}
    (k : Vec n) (j : Fin n) :
    (0 : ℝ) * k j = 0 :=
  zero_mul (k j)

/-- **Theorem (Contamination Scales with Perturbation).**
    The change at dimension j is linear in the perturbation at j.
    No relation to adapter rank is formalized. -/
theorem contamination_linear {n : ℕ}
    (dq k : Vec n) (α : ℝ) (j : Fin n) :
    (α * dq j) * k j = α * (dq j * k j) := by
  ring


-- ════════════════════════════════════════════════════════════
-- §5. MASKING ONE COORDINATE
--
-- A mask that is zero at j removes the j-th contribution; a mask
-- that is one at j leaves it unchanged.  Masking a subset of the
-- query says nothing about the coordinates left active.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (Mask Eliminates a Contribution).**
    A mask that is zero at dimension j removes that dimension's
    contribution to the score, for every key vector. -/
theorem mask_eliminates_contamination {n : ℕ}
    (dq k mask : Vec n) (j : Fin n) (hj : mask j = 0) :
    attnContrib (dq ⊙ mask) k j = 0 := by
  simp only [attnContrib, hmul, hj, mul_zero, zero_mul]

/-- **Theorem (Unmasked Contamination Persists).**
    Where the mask is 1, the j-th contribution is unchanged.
    Masking other dimensions does not alter it. -/
theorem unmasked_contamination_persists {n : ℕ}
    (dq k mask : Vec n) (j : Fin n) (hj : mask j = 1) :
    attnContrib (dq ⊙ mask) k j = attnContrib dq k j := by
  simp only [attnContrib, hmul, hj, mul_one]

/-- **Theorem (Residual Contamination Under Partial Mask).**
    A mask that is zero at j and one at j' removes the first
    contribution and preserves the second.  Partial masking acts
    only on the masked dimensions.  Whether the preserved ones
    carry another tenant's state depends on what was perturbed. -/
theorem residual_contamination {n : ℕ}
    (dq k mask : Vec n) (j j' : Fin n)
    (hj : mask j = 0) (hj' : mask j' = 1) :
    attnContrib (dq ⊙ mask) k j = 0
    ∧ attnContrib (dq ⊙ mask) k j' = attnContrib dq k j' := by
  constructor
  · simp only [attnContrib, hmul, hj, mul_zero, zero_mul]
  · simp only [attnContrib, hmul, hj', mul_one]


-- ════════════════════════════════════════════════════════════
-- §6. SUBSETS OF THE DOT PRODUCT
--
-- Every dimension can contribute, so a proper subset does not
-- reproduce the full score for all inputs.  A partition does
-- confine a masked query to its own coordinates; the cost is that
-- the masked score is a different, lower-dimensional score.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (Every Dimension Can Contribute).**
    For any dimension j there are a query and a key whose j-th
    contribution is non-zero. -/
theorem every_dimension_contributes {n : ℕ} (j : Fin n) :
    ∃ q k : Vec n, attnContrib q k j ≠ 0 :=
  ⟨fun _ => 1, fun _ => 1, by simp [attnContrib]⟩

/-- **Theorem (Zeroing a Dimension Changes the Score).**
    Zeroing dimension j changes that dimension's score
    contribution by exactly q_j · k_j.  When this product
    is non-zero, the contribution is not redundant. -/
theorem zeroing_changes_score {n : ℕ}
    (q k : Vec n) (j : Fin n) :
    attnContrib q k j - attnContrib (fun i => if i = j then 0 else q i) k j
    = q j * k j := by
  simp only [attnContrib]
  simp only [if_true]
  ring

/-- **Theorem (Gate Mask Partitions Score Contributions).**
    Under a valid partition, dimension j belongs to exactly one
    regime.  A query masked to any OTHER regime receives no
    contribution from j, whatever the key holds there.

    The premise is that the mask is applied to the query before the
    sum.  Once an unmasked score has been summed, a later mask
    cannot recover separate per-regime scores.  Keys and values that
    are shared at the ACTIVE coordinates are not separated by this
    theorem. -/
theorem partition_score_confinement {n R : ℕ}
    (P : ValidPartition n R) (r s : Fin R) (hrs : r ≠ s)
    (q k : Vec n) (j : Fin n) (hj : j ∈ P.groups r) :
    attnContrib (q ⊙ indicator (P.groups s)) k j = 0 := by
  have hjs : j ∉ P.groups s :=
    fun hjs => hrs (unique_membership P j r s hj hjs)
  simp only [attnContrib, hmul, indicator_not_mem _ j hjs]
  ring


-- ════════════════════════════════════════════════════════════
-- §7. COORDINATE SENSITIVITY
--
-- The squared change at dimension j is Δq_j² · k_j².  The name
-- "Fisher" is an analogy to this separable quadratic form; no
-- statistical model or Fisher information matrix is formalized.
-- The square of the summed score change also has cross terms that
-- this per-coordinate form does not include.
-- ════════════════════════════════════════════════════════════

/-- The squared sensitivity of dimension j's contribution to a
    perturbation of q_j, given key value k_j. -/
def fisherCoord {n : ℕ} (k : Vec n) (j : Fin n) : ℝ :=
  k j * k j

/-- **Theorem (Squared Contamination is Quadratic Form).**
    The squared change at dimension j is the product of the squared
    perturbation and the coordinate sensitivity. -/
theorem squared_contamination_quadratic {n : ℕ}
    (dq k : Vec n) (j : Fin n) :
    (dq j * k j) ^ 2 = dq j ^ 2 * fisherCoord k j := by
  simp only [fisherCoord]
  ring

/-- **Theorem (Fisher Coordinate is Non-Negative).**
    The sensitivity at every dimension is non-negative. -/
theorem fisher_coord_nonneg {n : ℕ}
    (k : Vec n) (j : Fin n) :
    0 ≤ fisherCoord k j := by
  simp only [fisherCoord]
  exact mul_self_nonneg (k j)

/-- **Theorem (Fisher Zero Iff Key Zero).**
    The sensitivity at dimension j is zero if and only if k_j = 0.
    How often trained keys are zero is not formalized. -/
theorem fisher_zero_iff {n : ℕ}
    (k : Vec n) (j : Fin n) :
    fisherCoord k j = 0 ↔ k j = 0 := by
  simp only [fisherCoord]
  exact mul_self_eq_zero


-- ════════════════════════════════════════════════════════════
-- §8. ONE ACTIVE COORDINATE
--
-- What the module establishes, in order:
-- 1. Δq ≠ 0 ⟹ ∃ k, the complete score changes  (§3)
-- 2. The change at j has magnitude |Δq_j| · |k_j|  (§4)
-- 3. A mask removes the coordinates it zeros and no others  (§5)
-- 4. A query masked to one regime ignores the others'
--    coordinates  (§6)
--
-- The obligations between these facts and an observable
-- cross-tenant effect are listed in the module header.
-- ════════════════════════════════════════════════════════════

/-- **Theorem (An Active Coordinate Still Changes).**
    If the mask is one at j', and both the perturbation and the key
    are non-zero there, the j'-th contribution changes regardless of
    the mask elsewhere.  This concerns one coordinate; the summed
    score can still cancel (§3). -/
theorem structural_chain {n : ℕ}
    (dq k mask : Vec n) (j' : Fin n)
    (hactive : mask j' = 1) (hne : dq j' ≠ 0) (hk : k j' ≠ 0) :
    attnContrib (dq ⊙ mask) k j' ≠ 0 := by
  simp only [attnContrib, hmul, hactive, mul_one]
  exact mul_ne_zero hne hk


end Schemen.AttentionLeakage
