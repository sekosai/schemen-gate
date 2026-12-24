# API stability contract

Schemen Gate follows Semantic Versioning for the installed Python package. The
version identifies software behavior; authenticated token, lockbox, receipt,
and release-identity schemas retain their own explicit schema or format
versions.

## Public Python API

Every name exported by `schemen_gate.__all__` is a supported public API in the
1.x line. Underscore-prefixed modules and names are implementation details even
when tests import them to exercise a boundary directly.

For the remainder of 1.x, the project will not silently:

- remove or rename a public export;
- make a required argument incompatible with a previously valid call;
- change an authenticated field's meaning while retaining its schema version;
- widen authority, downgrade a denial, or make a fail-closed check optional;
  or
- change a serialized contract without an explicit version and migration path.

New optional arguments and new exports may be added in a minor release.
Ordinary removals require deprecation in a prior minor release and a major
version. A security correction may reject input that was ambiguous, malformed,
non-finite, out of bounds, or previously admitted only because of a fail-open
bug; that tightening is not treated as supported-input breakage.

## Recommended integration surface

The export list is broad because 1.x keeps every published name. A new
integration needs only a few of them. Choose one row; the rows are independent.

| Your task | Names to use |
|---|---|
| Gate an activation | `GateMask` |
| Verify a signed grant and resolve its Gate | `load_lockbox`, `verify_authority`, `verify_grant_provenance`, `unseal_grant`, `redeem_mask_token`, `fingerprint_from_x509`, `RevocationCheck`, `RevocationPolicy` |
| Issue a signed grant | `GateKey`, `RegimeCapability`, `HierarchyDef`, `Pkcs12KeyProvider`, `create_lockbox`, `seal_grant`, `save_lockbox` |
| Admit one exact operation, once | `GateKey`, `OperationTransitionAAD`, `OperationProposalOrigin`, `NATIVE_ROUTE`, `LEARNED_ROUTE`, `issue_operation_gate`, `OperationGateVerifier` |

For a first integration, use the second row. The
[AI PKI quickstart](../examples/ai_pki_quickstart.py) issues and verifies a grant
in one process, without saving the lockbox, and shows two denials. PyTorch users
can apply the resolved mask with `schemen_gate.torch.GateLayer`.

The remaining exports cover Cargo and gated retrieval, capability delegation,
SPIFFE workloads, vector transport, wire schemas, and error types. Use them when
a task needs them; the [usage guide](USAGE.md#other-primitives) describes each
group. This table is guidance and does not narrow the contract above: every name
in `schemen_gate.__all__` has the same 1.x compatibility commitment.

## Optional capabilities

The optional `schemen_gate.torch` module exposes `GateLayer` and `apply_mask`
under this Python API contract once released; it is imported explicitly and
does not add Torch to the core dependency set. The C++ header is distributed
through Git and must be built against the consumer's exact LibTorch ABI.

An optional public API has the same stability contract once its documented
extra is installed. Importing the base package does not install or initialize
those dependencies. Missing extras fail at the point the optional capability is
used; they do not change the core `GateMask` behavior.

The dependency and installation map is in [`DEPENDENCIES.md`](DEPENDENCIES.md).
Platform-native key custody remains an adapter boundary: the included PKCS#12
provider is portable software-key loading and does not claim hardware-backed
residence.

## Schemas and stored artifacts

Semantic Versioning does not replace protocol versioning. Callers should bind
and verify the Gate release identity and the contract's own schema/version
fields. A reader may support more than one historical schema explicitly, but it
must not guess a schema from shape or silently reinterpret unknown fields.

Historical paper receipts remain immutable evidence of the environment that
created them. A newer library release does not rewrite those receipts or imply
that every old experimental artifact is a supported runtime input.

## Repository-only surfaces

Hydra (Transformer regime lanes) and training/adaptation protocols are
**experimental and not production-ready**. Their controlled validation does
not promote them to supported production implementations.

The exact code-ownership split is recorded in
[`HYDRA_CODE_BOUNDARY.md`](HYDRA_CODE_BOUNDARY.md). In particular, the stable
row-folding exports are generic representation helpers retained for 1.x
compatibility; they do not implement Hydra topology or Gate authority.

Research runners, paper build files, release-maintainer scripts, benchmarks,
and checked-in result records are reviewable and versioned with the Git tag,
but they are not installed Python APIs. Their command contracts are documented
at their entry points. Changes to an empirical method require a new result
artifact rather than rewriting the retained result.

No feature is implicitly "experimental" merely because it is less commonly
used. If a future provisional API is added, it must be placed in an explicitly
named experimental namespace, labeled in its documentation, and excluded from
the stable export list until promoted.
