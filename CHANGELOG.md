# Changelog

All notable changes to `partial-identification-lp` are recorded here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the crate follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-30

Patch release: package metadata, a measured MSRV, and mechanical lint
cleanups. **No public API change, no dependency added, no `unsafe`**,
zero dependencies, MIT.

### Added
- **ob-06 F9 — manifest metadata.** `Cargo.toml` now carries
  `documentation = "https://docs.rs/partial-identification-lp"` (crates.io
  showed `documentation: None`) and `homepage` pointing at the repository
  (`https://github.com/SuperInstance/partial-identification-lp`, not a
  self-referential crates.io link).
- **A measured MSRV.** The crate now declares `rust-version = "1.70"`. The
  floor was measured, not guessed: `cargo +1.70.0 test --release` passes on
  this crate (11 unit tests plus 1 doctest) [measured]. 1.70 is the oldest
  toolchain installed here, so the true floor may be lower; the declared
  value is the conservative one that is verified.

### Changed
- The published 0.1.0 source was neither rustfmt-clean nor clippy-clean on
  the toolchain used here (rustc/clippy 1.99.1), so this patch carries
  mechanical fixes only: the eleven `needless_range_loop` loops rewritten
  as iterator loops, one private parameter narrowed from `&mut Vec<usize>`
  to `&mut [usize]`, and the two simplifications clippy suggested
  (`extra.min(usize::MAX)` to `extra`, and `map_or(true, …)` to
  `is_none() || is_some_and(…)`, which keeps the crate buildable on
  Rust 1.70 — `Option::is_none_or` would need 1.82). The solver's
  arithmetic is unchanged: the `proving_ground` example prints the same
  bounds and the same FNV checksum (`34a9532823d66506`) as the published
  0.1.0 [measured].

### Documentation
- The README of the published crate carried no stale "not yet on crates.io"
  text, so it is unchanged.

### Open (deliberately not in this patch)
The following findings of the outside review of the published crate need
API work rather than a docs patch, so they stay open:
- **ob-06 F5** — there is no `Observed::from_counts`: the joint of observed
  outcome/treatment counts must be assembled by hand
  (`Observed { p11, p01, p10, p00 }`), and the `y0 + 2*y1 + 4*d`
  flattening of the 16 response types lives only in a private closure.
- **ob-06 F6** — `sensitivity_sweep` cannot sweep the crate's own
  estimands: the built-in estimands return `Bounds` whose `problem` field
  is private, so a caller cannot build the `LpProblem` a sweep needs.
- **ob-06 F7** — `impl Display for Error` formats the error with `{:?}`.

### Compatibility
- **No public API break.** Every public type, function and number is
  unchanged: `bounds`, `conditional_bounds`, `sensitivity_sweep`,
  `ate_bounds`, `missing_mean_bounds`, `iv_ate_bounds` and
  `frechet_bounds` keep their signatures and their results.

## [0.1.0]

Initial release. Zero dependencies, MIT.
