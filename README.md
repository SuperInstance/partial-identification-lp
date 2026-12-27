# partial-identification-lp

Sharp bounds for quantities the data do not point-identify, computed as
linear programs — and, following Ben-Michael (arXiv:2506.12215, *Partial
identification via conditional linear programs*), as **conditional** LPs:
one LP per covariate stratum, aggregated by stratum weight. Every bound
ships with a certificate (optimal basis) that an independent checker
re-derives duals from and verifies: primal feasibility, dual feasibility,
duality gap.

Built 2026-12-27 (third shift) as the paper-scout flagship: the scout found
no repo implementing the paper's framework; `manski-bounds` covered only
the single-mean special case.

## The idea

The data constrain the unknown joint distribution of potential outcomes to
a convex polytope; the parameter is a linear functional on it. The sharp
identified set is `[min cᵀx, max cᵀx]` — two LPs. Assumptions (monotonicity,
IV structure, sensitivity Γ) enter as extra linear constraints, never as
hidden defaults. `Identification::{Point, Bounded, Unidentified}` says
honestly which situation you are in.

## What's inside

- `solve` / `bounds`: dense revised simplex, Bland anti-cycling, ≤256
  constraints, certificate per bound (`Certificate::verify`).
- `conditional_bounds`: Ben-Michael aggregation over strata, per-stratum
  certificates.
- `sensitivity_sweep`: nested-assumption families (e.g. Γ).
- Estimands: `ate_bounds` (Manski, optional monotone response),
  `missing_mean_bounds` (Γ selection-odds), `iv_ate_bounds`
  (Balke–Pearl, 16 response types), `frechet_bounds`.

## Not this? Look next

- Point estimate under point-identifying assumptions → an estimator
  library; here assumptions only shrink a set.
- Single missing-mean Manski bound, minimal deps → `manski-bounds`.
- Confidence intervals / debiased conditional-LP estimators (the paper's
  inference layer) → **not implemented**; see Limits. Plug-in bounds with
  certificates are the deliverable; sampling uncertainty is a layer above.
- Large-scale LP → a real solver; this one is certificate-first, dense.

## Goes with

`manski-bounds`, `anytime-valid` / `e-process` (sequential uncertainty
around a bound), `escrow-crdt` / `linear-budget` (same conserved-quantity
discipline in coordination).

## Limits (honest)

- f64 simplex: certificates verify feasibility/gap to a stated tolerance,
  they are not exact-rational proofs. Well-scaled probability LPs are the
  intended domain.
- No inference: no standard errors, no debiasing, no entropic smoothing
  (the paper's second estimator). Those need a data model this crate
  deliberately does not invent.
- Medicaid application from the paper not reproduced (no data access).

## Help improve

Debiased estimator with influence-function correction using the dual
multipliers this crate already certifies; exact-rational mode for small
LPs; HonestDiD-style sensitivity sets. Issues/PRs welcome — a failing
fixture with known sharp bounds is the most valuable contribution.

## Proving ground

`cargo run --release --example proving_ground` — conditional vs pooled
widths, Γ sweep, Balke–Pearl width, FNV checksum (Thor aarch64 vs ProArt
x86_64 must match). Numbers in the synergy note.

MIT. Zero dependencies.
