# Changelog

This project follows a research-release model: signed tags identify immutable
paper, proof, code, and artifact bundles. Result artifacts are never silently
replaced; corrections receive a new artifact and an explicit manifest note.

## Unreleased

- Refreshed the reproduction pins to Transformers 5.25.0 (was 5.10.1, affected
  by GHSA-p9cj-vqc4-6qf6) and sentence-transformers 5.6.0 (was 5.5.1, affected by
  GHSA-jhr6-gm9c-rqjv) in `requirements.txt` and the Modal launchers. Datasets
  moves to 5.1.0 because 5.0.1 cannot be installed with Transformers 5.25.0.
  Historical result receipts keep the versions they were made with; no new
  research run is claimed.
- Corrected `AttentionLeakage.lean`, whose prose claimed that cross-tenant
  contamination through attention is unavoidable and that attention cannot be
  partitioned. The theorems establish neither. The module now lists the
  unproved steps and checks cancellation and softmax shift invariance as
  controls. The full manuscript already states the narrower claim.
- Strengthened four statements in that module under their existing names:
  `contamination_unavoidable` now covers the complete summed score,
  `mask_eliminates_contamination` holds for every key,
  `antialigned_witness` proves both signs, and `every_dimension_contributes`
  refers to the modeled score. The declaration count is unchanged.

- Folded the curated Schemen-gated Transformer regime-lane paper, correction
  history, claim ledger, selected evidence, and executable toy controls into
  the canonical Gate research arm.
- Reconciled the earlier archived head-partition hypothesis with the later
  complete-attention-alternative result without changing the original CDP
  manuscript's claim set.

## 1.0.4 - Release candidate

- Align the reproduction dependency contract and citation metadata with Gate
  1.0.4. Preserve the original experimental measurements, receipts, and 1.0.2
  recertification configuration; no new research run is claimed.

## 1.0.3 - Release candidate

- Align the reproduction dependency contract and citation metadata with Gate
  1.0.3. Preserve the original experimental measurements, receipts, and 1.0.2
  recertification configuration; no new research run is claimed.

## 1.0.2 - Release candidate

- Added reproducible Lean and GitHub CI configuration.
- Added public setup, local examples, and a safe Modal onboarding canary.
- Refreshed runnable reproduction pins to Torch 2.13.0, datasets 5.0.1,
  cryptography 50.0.0, and Modal 1.5.4. Historical result receipts remain
  unchanged and any rerun produces a new artifact.
- Added community health, citation, security, and open-source release guidance.
- Corrected proof-suite axiom inventory wording and build compatibility.
- Clarified the external AuthN, boundary AuthZ, and downstream Regime AuthN
  chain; documented PKCS#12, self-signed root pinning, and hardware-custody
  limits in the paper and claim boundaries.
