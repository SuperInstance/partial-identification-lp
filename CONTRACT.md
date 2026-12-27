# CONTRACT — partial-identification-lp

## Guarantees
- `bounds` returns sharp LP bounds: both endpoints attained at feasible
  points (certificates carry them), no feasible point outside.
- `Certificate::verify(p, tol)` independently rebuilds the standard form,
  solves Bᵀy = c_B, checks primal/dual feasibility + duality gap ≤ tol
  (scaled). Tampered value/x/basis fails.
- Infeasible/unbounded are `Error`s, never numbers.
- `conditional_bounds` weights must sum to 1; aggregate = Σ wₛ·boundₛ.

## Non-guarantees
- No sampling inference (SEs/CIs/debiasing). Plug-in/population bounds.
- f64 arithmetic: verification is to tolerance, not exact proof.
- Dense solver limits: ≤256 constraints, ≤1024 variables.

## Invariants
- Artificial variables are zero in every returned solution.
- `lo <= hi` whenever both solves succeed.
