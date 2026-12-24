# Formal claim boundaries

The supported claim map distinguishes local algebra, implementation tests, and
external cryptographic assumptions. The following corrections preserve the
runtime authorization, key derivation, and numerical Gate behavior.

## Recovery and cardinality

The former global `prf_brute_force_optimal` axiom has been removed. Its
historical name is now a theorem requiring an explicit
`FullEnumerationAssumption`; no instance of that premise is supplied. The
historical V2/V3/V4 wrapper constructors also require it. This is a deliberate
change to the research theorem interface, not a new security guarantee.

The binomial results count nominal supports. A successful guess need not
exhaust that space: among six equally likely supports, one fixed guess succeeds
with probability 1/6. The opaque `Recovers` declaration does not model sampled
keys, trained-weight observations, a strategy, or a success probability.
Deterministically deriving masks from a 32-byte key adds no key entropy. Neither
the candidate count nor the explicit premise establishes an AES-comparable
recovery-work bound.

Use `standard_support_count_ge_two_pow_256` and
`cross_regime_updates_and_mask_zero` for the actual arithmetic and local
exclusion statements. Historical names referring to AES strength or extraction
remain compatibility aliases with the narrower interpretation documented.

## Output validity and independence

`gated_output_valid_distribution` proves that real-valued masked logits produce
positive softmax probabilities summing to one when the output dimension is
nonempty. The compatibility name `wrong_key_valid_distribution` carries only
that statement. Neither establishes correctness, confidence, calibration, or
statistical concealment. Real arithmetic does not prove floating-point softmax
behavior for nonfinite active logits.

The security-relevant invariance results are separately scoped:

- `regime_output_independent_of_others`: fixing active hidden values, projection,
  and bias makes logits independent of inactive hidden coordinates. An upstream
  computation that changes active values is outside that premise.
- `autoregressive_independent_of_inactive`: adapter families agreeing on the
  active set give equal modeled generation, with the frozen functions, prompt,
  and deterministic sampler fixed. This is not a serving or GPU refinement proof.

Distinct regimes in one valid partition are disjoint. Masks derived from
different keys need not be. A raw mask is not an authorization decision;
governed requests must still be denied before protected access when authority
is invalid. No rejected request is routed into another tenant's lane.

## Attention score perturbation

[`AttentionLeakage.lean`](../research/cdp/proofs/security/AttentionLeakage.lean)
proves local algebra about one unnormalized dot-product score. Its historical
theorem names use "contamination" for a score change, not for one tenant's data
reaching another.

`contamination_unavoidable` states that every non-zero query perturbation has
some real key vector for which the complete summed score changes. It is an
existence result over all real keys. The following steps toward an observable
cross-tenant effect are not formalized:

- *Cancellation:* for a given key, non-zero coordinate changes can sum to zero.
- *Reachable keys:* no theorem shows that a trained key projection produces the
  witness, or how often a score changes on real inputs.
- *Softmax invariance:* an equal shift of every score leaves the attention
  weights unchanged.
- *Propagation:* no theorem follows a score change to a model output.
- *Exposure:* a perturbation affects another tenant only when routing, batching,
  caching, or shared training applies it to that tenant's request.

The module checks the cancellation and softmax cases as explicit controls.
`partition_score_confinement` shows that a query masked to one regime receives
no contribution from another regime's coordinates, so the module must not be
cited as proof that attention cannot be separated by regime. The paper's narrower
statement concerns coordinate subsets inside one dense shared head.

## Executable evidence

The [transitive axiom audit](../research/cdp/scripts/lean_claim_audit.lean)
includes the cardinality, output-validity, and independence results. Its
enforcement script rejects project-specific or unsafe axioms in the selected
theorems. Historical wrappers are excluded from that supported set.

The [finite controls](../research/cdp/experiments/tests/test_output_claim_boundaries.py)
retain a uniform valid distribution, a bias-only answer correct under both
regimes, and the six-support guessing example. The tensor independence control
includes an effective active-coordinate mutation as a positive control. These
tests falsify overbroad interpretations; they are not production cryptanalysis.

Wrong-regime task accuracy or concealment can be studied under explicit task,
data, observation, and evaluation protocols. Such empirical findings must not
be inferred from the softmax lemma alone.
