# Changelog
All notable changes will be documented here.
## [0.2.0]
### Fixed
- Eigenvalues of trees were wrong: power iteration cannot separate the pairs `+x` and `-x`.
- `unique_count` subtracted pairs from functions (ten identical functions gave 5).
- A parse error in `update` or `process` left functions and fingerprints out of step.
- `update` after `register` without `process` mismatched names and fingerprints.
- `from_sexp` accepted unbalanced input and glued `(a(b` into one atom.
- `cluster` with `k = 1` returned the first fingerprint instead of the mean; `max_iters = 0` panicked.
- Loaded or oversized data could panic.

### Changed (breaking)
- Fingerprints have a new `scale` field; ones saved by 0.1.0 do not load and must be recomputed.
- `from_eigenvalues`, `with_capacity` and `add_node` return `Result`; graphs are limited to 2048 nodes.
- Duplicate detection and `StructuralDiff::spectral_similarity` take size into account.
- `from_sexp` requires exactly one well-formed expression; the root has depth 0.

## [0.1.0] - 2026-06-08
### Added
- Initial release
