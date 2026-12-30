//! # partial-identification-lp
//!
//! Sharp bounds for quantities the data do not point-identify, computed as
//! linear programs — and, following Ben-Michael (arXiv:2506.12215,
//! "Partial identification via conditional linear programs"), as
//! *conditional* LPs: one LP per covariate stratum, aggregated by stratum
//! weight. Every bound ships with a certificate (an optimal basis) that an
//! independent checker re-derives dual multipliers from and verifies:
//! primal feasibility, dual feasibility, and a duality gap. A bound you
//! cannot check is an opinion; this crate returns checkable ones.
//!
//! ## The idea in one paragraph
//!
//! Partial identification starts from honesty: the observed data constrain
//! the unknown joint distribution of potential outcomes to a convex
//! polytope (a simplex cut by linear equalities/inequalities), and the
//! parameter of interest is a linear functional on that polytope. The sharp
//! identified set is therefore `[min cᵀx, max cᵀx]` over the polytope — two
//! LPs. "Sharp" means every value in between is attained by some feasible
//! distribution; nothing narrower is defensible without extra assumptions,
//! and extra assumptions enter as extra linear constraints (monotonicity,
//! sensitivity parameters, IV structure), never as hidden defaults.
//!
//! ## Near-miss routing (read this before choosing)
//!
//! * Want a point estimate under point-identifying assumptions (ignorability,
//!   exclusion + monotonicity for LATE)? That is an estimator library's job,
//!   not this crate's. Here, assumptions only *shrink a set*.
//! * Want Manski bounds for a single missing-outcome mean with no LP
//!   machinery? The sibling crate `manski-bounds` is smaller. Use this crate
//!   when constraints interact (IV, monotonicity, covariates, sensitivity).
//! * Want confidence intervals around bounds (Imbens–Manski, debiased
//!   conditional-LP estimators)? **Not implemented** — see "Limits" in the
//!   README. This crate computes population/plug-in bounds with
//!   certificates; sampling uncertainty is a layer above it.
//! * Want a general-purpose LP solver? This one is dense, small (≤256
//!   constraints), and certificate-first. Use a real solver for large LPs.
//!
//! ## What goes with what
//!
//! `manski-bounds` (single-mean special case), `anytime-valid` /
//! `e-process` (sequential uncertainty around a bound), `escrow-crdt` /
//! `linear-budget` (the same "conserved quantity, explicit slack" discipline
//! applied to coordination instead of identification).
//!
//! ## Example
//!
//! ```
//! use partial_identification_lp::{ate_bounds, Observed};
//! // P(Y=1,D=1)=0.30, P(Y=0,D=1)=0.20, P(Y=1,D=0)=0.10, P(Y=0,D=0)=0.40
//! let obs = Observed { p11: 0.30, p01: 0.20, p10: 0.10, p00: 0.40 };
//! let b = ate_bounds(&obs, false).unwrap();
//! assert!((b.lo - (-0.3)).abs() < 1e-9); // Manski worst case
//! assert!((b.hi - 0.7).abs() < 1e-9);
//! assert!(b.verify(1e-7));
//! ```

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Infeasible,
    Unbounded,
    TooLarge,
    BadInput(String),
    Numerical(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

const MAX_CONSTRAINTS: usize = 256;
const MAX_VARS: usize = 1024;
const TOL: f64 = 1e-9;

/// A linear program: optimize `cᵀx` over `x >= 0` subject to equality,
/// `<=`, and `>=` rows. Rows are `(coefficients, rhs)`.
#[derive(Debug, Clone, Default)]
pub struct LpProblem {
    pub c: Vec<f64>,
    pub eq: Vec<(Vec<f64>, f64)>,
    pub le: Vec<(Vec<f64>, f64)>,
    pub ge: Vec<(Vec<f64>, f64)>,
}
impl LpProblem {
    pub fn new(c: Vec<f64>) -> Self {
        LpProblem {
            c,
            ..Default::default()
        }
    }
    fn validate(&self) -> Result<()> {
        let n = self.c.len();
        if n == 0 || n > MAX_VARS {
            return Err(Error::TooLarge);
        }
        if self.eq.len() + self.le.len() + self.ge.len() > MAX_CONSTRAINTS {
            return Err(Error::TooLarge);
        }
        for (row, rhs) in self.eq.iter().chain(&self.le).chain(&self.ge) {
            if row.len() != n || !rhs.is_finite() || row.iter().any(|v| !v.is_finite()) {
                return Err(Error::BadInput("row length / finiteness".into()));
            }
        }
        if self.c.iter().any(|v| !v.is_finite()) {
            return Err(Error::BadInput("objective finiteness".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    Min,
    Max,
}

/// Standard form `max cᵀx, Ax = b, x >= 0, b >= 0`, built deterministically
/// from an [`LpProblem`]. Artificial columns are marked; they exist only to
/// start phase I and must be zero in any real solution.
struct StandardForm {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    c: Vec<f64>,
    artificial: Vec<bool>,
    init_basis: Vec<usize>,
}

fn standard_form(p: &LpProblem, sense: Sense) -> StandardForm {
    let n = p.c.len();
    let sign = if sense == Sense::Max { 1.0 } else { -1.0 };
    // Normalize rows to b >= 0, tagging kind: 0 eq, 1 le, 2 ge.
    let mut rows: Vec<(Vec<f64>, f64, u8)> = Vec::new();
    for (r, rhs) in &p.eq {
        let s = if *rhs < 0.0 { -1.0 } else { 1.0 };
        rows.push((r.iter().map(|v| v * s).collect(), rhs * s, 0));
    }
    for (r, rhs) in &p.le {
        if *rhs < 0.0 {
            rows.push((r.iter().map(|v| -v).collect(), -rhs, 2));
        } else {
            rows.push((r.clone(), *rhs, 1));
        }
    }
    for (r, rhs) in &p.ge {
        if *rhs < 0.0 {
            rows.push((r.iter().map(|v| -v).collect(), -rhs, 1));
        } else {
            rows.push((r.clone(), *rhs, 2));
        }
    }
    let m = rows.len();
    let extra: usize = rows.iter().map(|r| if r.2 == 1 { 1 } else { 2 }).sum();
    // ge rows need surplus+artificial (2), eq artificial (1): recount.
    let extra: usize = rows
        .iter()
        .map(|r| match r.2 {
            1 => 1,
            2 => 2,
            _ => 1,
        })
        .sum::<usize>()
        .max(extra);
    let ntot = n + extra;
    let mut a = vec![vec![0.0; ntot]; m];
    let mut b = vec![0.0; m];
    let mut artificial = vec![false; ntot];
    let mut init_basis = vec![0usize; m];
    let mut col = n;
    for (i, (r, rhs, kind)) in rows.iter().enumerate() {
        a[i][..n].copy_from_slice(r);
        b[i] = *rhs;
        match kind {
            1 => {
                a[i][col] = 1.0;
                init_basis[i] = col;
                col += 1;
            }
            2 => {
                a[i][col] = -1.0; // surplus
                col += 1;
                a[i][col] = 1.0; // artificial
                artificial[col] = true;
                init_basis[i] = col;
                col += 1;
            }
            _ => {
                a[i][col] = 1.0;
                artificial[col] = true;
                init_basis[i] = col;
                col += 1;
            }
        }
    }
    let mut c = vec![0.0; ntot];
    for (i, value) in p.c.iter().enumerate() {
        c[i] = sign * value;
    }
    StandardForm {
        a,
        b,
        c,
        artificial,
        init_basis,
    }
}

/// Invert a small dense matrix by Gauss–Jordan with partial pivoting.
fn invert(mat: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let m = mat.len();
    let mut aug: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            let mut r = mat[i].clone();
            r.extend((0..m).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for col in 0..m {
        let piv =
            (col..m).max_by(|&x, &y| aug[x][col].abs().partial_cmp(&aug[y][col].abs()).unwrap())?;
        if aug[piv][col].abs() < 1e-12 {
            return None;
        }
        aug.swap(col, piv);
        let d = aug[col][col];
        for v in aug[col].iter_mut() {
            *v /= d;
        }
        for r in 0..m {
            if r != col && aug[r][col] != 0.0 {
                let f = aug[r][col];
                let pivot_row = aug[col].clone();
                for (k, entry) in aug[r].iter_mut().enumerate() {
                    *entry -= f * pivot_row[k];
                }
            }
        }
    }
    Some(aug.into_iter().map(|r| r[m..].to_vec()).collect())
}

fn basis_inverse(sf: &StandardForm, basis: &[usize]) -> Option<Vec<Vec<f64>>> {
    let m = basis.len();
    let mat: Vec<Vec<f64>> = (0..m)
        .map(|i| basis.iter().map(|&j| sf.a[i][j]).collect())
        .collect();
    invert(&mat)
}

/// Revised simplex with Bland's rule (anti-cycling) on a standard form.
/// `forbid_artificial` is set in phase II.
fn simplex(
    sf: &StandardForm,
    cost: &[f64],
    basis: &mut [usize],
    forbid_artificial: bool,
) -> Result<f64> {
    let m = sf.b.len();
    if m == 0 {
        // No constraints: unbounded iff some allowed cost is positive.
        for (j, &cj) in cost.iter().enumerate() {
            if cj > TOL && !(forbid_artificial && sf.artificial[j]) {
                return Err(Error::Unbounded);
            }
        }
        return Ok(0.0);
    }
    for _ in 0..100_000 {
        let binv =
            basis_inverse(sf, basis).ok_or_else(|| Error::Numerical("singular basis".into()))?;
        let xb: Vec<f64> = (0..m)
            .map(|i| (0..m).map(|k| binv[i][k] * sf.b[k]).sum())
            .collect();
        // Duals yᵀ = c_Bᵀ B⁻¹.
        let y: Vec<f64> = (0..m)
            .map(|k| (0..m).map(|i| cost[basis[i]] * binv[i][k]).sum())
            .collect();
        let in_basis = |j: usize| basis.contains(&j);
        // Bland entering: smallest index with positive reduced cost.
        let mut entering = None;
        for (j, &cj) in cost.iter().enumerate() {
            if in_basis(j) || (forbid_artificial && sf.artificial[j]) {
                continue;
            }
            let rc = cj - (0..m).map(|i| y[i] * sf.a[i][j]).sum::<f64>();
            if rc > 1e-9 {
                entering = Some(j);
                break;
            }
        }
        let j = match entering {
            None => {
                return Ok((0..m).map(|i| cost[basis[i]] * xb[i]).sum());
            }
            Some(j) => j,
        };
        let d: Vec<f64> = (0..m)
            .map(|i| (0..m).map(|k| binv[i][k] * sf.a[k][j]).sum())
            .collect();
        // Ratio test; Bland tie-break on smallest basic variable index.
        let mut best: Option<(f64, usize, usize)> = None; // (ratio, basic var, row)
        for i in 0..m {
            if d[i] > 1e-11 {
                let ratio = xb[i].max(0.0) / d[i];
                let cand = (ratio, basis[i], i);
                // `Option::is_none_or` needs Rust 1.82; this crate's floor is 1.70.
                let better = best.is_none()
                    || best.is_some_and(|b| {
                        ratio < b.0 - 1e-12 || ((ratio - b.0).abs() <= 1e-12 && basis[i] < b.1)
                    });
                if better {
                    best = Some(cand);
                }
            }
        }
        let (_, _, row) = best.ok_or(Error::Unbounded)?;
        basis[row] = j;
    }
    Err(Error::Numerical("iteration cap".into()))
}

/// A solved LP bound plus its certificate: the optimal basis in standard
/// form. [`Certificate::verify`] re-derives everything from the problem.
#[derive(Debug, Clone)]
pub struct Certificate {
    pub sense: Sense,
    /// Optimal value of the original objective.
    pub value: f64,
    /// Optimal primal point (original variables only).
    pub x: Vec<f64>,
    /// Basis column indices in the deterministic standard form.
    pub basis: Vec<usize>,
}

impl Certificate {
    /// Independent check: rebuild the standard form, solve `Bᵀy = c_B` for
    /// duals, and confirm primal feasibility, dual feasibility (no positive
    /// reduced cost on real columns), artificials at zero, and duality gap
    /// within `tol` (scaled). Returns the measured gap on success.
    pub fn verify(&self, p: &LpProblem, tol: f64) -> Result<f64> {
        let sf = standard_form(p, self.sense);
        let m = sf.b.len();
        let ntot = sf.c.len();
        if self.basis.len() != m || self.x.len() != p.c.len() {
            return Err(Error::BadInput("certificate shape".into()));
        }
        // Primal point in standard form from the basis.
        let binv = basis_inverse(&sf, &self.basis)
            .ok_or_else(|| Error::Numerical("singular basis".into()))?;
        let xb: Vec<f64> = (0..m)
            .map(|i| (0..m).map(|k| binv[i][k] * sf.b[k]).sum())
            .collect();
        let mut xfull = vec![0.0; ntot];
        for (i, &j) in self.basis.iter().enumerate() {
            if xb[i] < -tol {
                return Err(Error::Numerical("primal infeasible (negative)".into()));
            }
            xfull[j] = xb[i].max(0.0);
        }
        for (j, &xf) in xfull.iter().enumerate() {
            if sf.artificial[j] && xf > tol {
                return Err(Error::Numerical("artificial positive".into()));
            }
        }
        for i in 0..m {
            let lhs: f64 = (0..ntot).map(|j| sf.a[i][j] * xfull[j]).sum();
            if (lhs - sf.b[i]).abs() > tol * (1.0 + sf.b[i].abs()) {
                return Err(Error::Numerical("primal infeasible (row)".into()));
            }
        }
        for (i, &xi) in self.x.iter().enumerate() {
            if (xfull[i] - xi).abs() > 1e-6 * (1.0 + xi.abs()) {
                return Err(Error::Numerical("x does not match basis".into()));
            }
        }
        // Duals and reduced costs.
        let y: Vec<f64> = (0..m)
            .map(|k| (0..m).map(|i| sf.c[self.basis[i]] * binv[i][k]).sum())
            .collect();
        for (j, &scj) in sf.c.iter().enumerate() {
            if sf.artificial[j] {
                continue;
            }
            let rc = scj - (0..m).map(|i| y[i] * sf.a[i][j]).sum::<f64>();
            if rc > tol {
                return Err(Error::Numerical("dual infeasible".into()));
            }
        }
        let primal_obj: f64 = (0..ntot).map(|j| sf.c[j] * xfull[j]).sum();
        let dual_obj: f64 = (0..m).map(|i| y[i] * sf.b[i]).sum();
        let gap = (primal_obj - dual_obj).abs();
        if gap > tol * (1.0 + primal_obj.abs()) {
            return Err(Error::Numerical("duality gap".into()));
        }
        let signed = if self.sense == Sense::Max {
            primal_obj
        } else {
            -primal_obj
        };
        if (signed - self.value).abs() > 1e-6 * (1.0 + self.value.abs()) {
            return Err(Error::Numerical("value mismatch".into()));
        }
        Ok(gap)
    }
}

/// Solve one LP to optimality, returning value + certificate.
pub fn solve(p: &LpProblem, sense: Sense) -> Result<Certificate> {
    p.validate()?;
    let sf = standard_form(p, sense);
    let mut basis = sf.init_basis.clone();
    if sf.artificial.iter().any(|&a| a) {
        let c1: Vec<f64> = sf
            .artificial
            .iter()
            .map(|&a| if a { -1.0 } else { 0.0 })
            .collect();
        let obj = simplex(&sf, &c1, &mut basis, false)?;
        if obj < -1e-7 {
            return Err(Error::Infeasible);
        }
        // Drive basic artificials out where a real column can replace them.
        for row in 0..basis.len() {
            if sf.artificial[basis[row]] {
                if let Some(binv) = basis_inverse(&sf, &basis) {
                    for j in 0..sf.c.len() {
                        if sf.artificial[j] || basis.contains(&j) {
                            continue;
                        }
                        let coeff: f64 = (0..sf.b.len()).map(|k| binv[row][k] * sf.a[k][j]).sum();
                        if coeff.abs() > 1e-9 {
                            basis[row] = j;
                            break;
                        }
                    }
                }
            }
        }
    }
    let obj = simplex(&sf, &sf.c.clone(), &mut basis, true)?;
    // Recover primal point.
    let m = sf.b.len();
    let mut x = vec![0.0; p.c.len()];
    if m > 0 {
        let binv =
            basis_inverse(&sf, &basis).ok_or_else(|| Error::Numerical("singular basis".into()))?;
        for i in 0..m {
            let v: f64 = (0..m).map(|k| binv[i][k] * sf.b[k]).sum();
            if sf.artificial[basis[i]] && v > 1e-7 {
                return Err(Error::Infeasible);
            }
            if basis[i] < p.c.len() {
                x[basis[i]] = v.max(0.0);
            }
        }
    }
    let value = if sense == Sense::Max { obj } else { -obj };
    let cert = Certificate {
        sense,
        value,
        x,
        basis,
    };
    cert.verify(p, 1e-6)?;
    Ok(cert)
}

/// How identified is the parameter, honestly?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identification {
    /// Width ~ 0: the constraints pin the parameter down.
    Point,
    /// A proper interval: report the set, not a point inside it.
    Bounded,
    /// Width spans (nearly) the a-priori range: data say almost nothing.
    Unidentified,
}

/// Sharp bounds `[lo, hi]` with a certificate for each end.
#[derive(Debug, Clone)]
pub struct Bounds {
    pub lo: f64,
    pub hi: f64,
    pub lo_cert: Certificate,
    pub hi_cert: Certificate,
    problem: LpProblem,
}
impl Bounds {
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }
    pub fn classify(&self, prior_range: f64) -> Identification {
        if self.width() < 1e-9 {
            Identification::Point
        } else if prior_range > 0.0 && self.width() >= 0.999 * prior_range {
            Identification::Unidentified
        } else {
            Identification::Bounded
        }
    }
    /// Verify both certificates; returns the larger duality gap.
    pub fn verify(&self, tol: f64) -> bool {
        self.lo_cert.verify(&self.problem, tol).is_ok()
            && self.hi_cert.verify(&self.problem, tol).is_ok()
    }
}

/// Sharp bounds on `cᵀx` over the polytope.
pub fn bounds(p: &LpProblem) -> Result<Bounds> {
    let lo_cert = solve(p, Sense::Min)?;
    let hi_cert = solve(p, Sense::Max)?;
    Ok(Bounds {
        lo: lo_cert.value,
        hi: hi_cert.value,
        lo_cert,
        hi_cert,
        problem: p.clone(),
    })
}

/// Conditional LP aggregation (Ben-Michael): one LP per covariate stratum,
/// bound = Σ wₛ · boundₛ. Weights must be nonnegative and sum to 1.
/// Returns `(lo, hi, per-stratum bounds)`; every stratum bound carries its
/// own certificate, so the aggregate is checkable stratum by stratum.
pub fn conditional_bounds(strata: &[(f64, LpProblem)]) -> Result<(f64, f64, Vec<Bounds>)> {
    let wsum: f64 = strata.iter().map(|s| s.0).sum();
    if strata.is_empty() || (wsum - 1.0).abs() > 1e-9 || strata.iter().any(|s| s.0 < 0.0) {
        return Err(Error::BadInput("weights must sum to 1".into()));
    }
    let mut lo = 0.0;
    let mut hi = 0.0;
    let mut out = Vec::with_capacity(strata.len());
    for (w, p) in strata {
        let b = bounds(p)?;
        lo += w * b.lo;
        hi += w * b.hi;
        out.push(b);
    }
    Ok((lo, hi, out))
}

/// Sensitivity sweep: rebuild the problem at each parameter value (e.g. a
/// Γ odds-ratio bound) and return `(parameter, lo, hi)` rows. Width should
/// be monotone in the parameter if the family is nested — the caller can
/// assert that; the sweep itself assumes nothing.
pub fn sensitivity_sweep<F: Fn(f64) -> Result<LpProblem>>(
    params: &[f64],
    build: F,
) -> Result<Vec<(f64, f64, f64)>> {
    let mut out = Vec::with_capacity(params.len());
    for &t in params {
        let b = bounds(&build(t)?)?;
        out.push((t, b.lo, b.hi));
    }
    Ok(out)
}

// ---------- Built-in estimands ----------

/// Observed joint of binary outcome/treatment: `p{y}{d} = P(Y=y, D=d)`.
#[derive(Debug, Clone, Copy)]
pub struct Observed {
    pub p11: f64,
    pub p01: f64,
    pub p10: f64,
    pub p00: f64,
}
impl Observed {
    fn check(&self) -> Result<()> {
        let s = self.p11 + self.p01 + self.p10 + self.p00;
        if [self.p11, self.p01, self.p10, self.p00]
            .iter()
            .any(|v| *v < 0.0 || !v.is_finite())
            || (s - 1.0).abs() > 1e-9
        {
            return Err(Error::BadInput(
                "observed joint must be a distribution".into(),
            ));
        }
        Ok(())
    }
}

/// ATE bounds for binary Y, D. Variables `p[y0][y1][d]` (8 cells of the
/// joint of potential outcomes and treatment). No assumptions gives the
/// Manski worst-case bounds; `monotone_response` adds Y1 >= Y0 (MTR),
/// which zeroes the `y0=1, y1=0` cells.
pub fn ate_bounds(obs: &Observed, monotone_response: bool) -> Result<Bounds> {
    obs.check()?;
    let idx = |y0: usize, y1: usize, d: usize| y0 + 2 * y1 + 4 * d;
    let mut c = vec![0.0; 8];
    for y0 in 0..2 {
        for y1 in 0..2 {
            for d in 0..2 {
                c[idx(y0, y1, d)] = y1 as f64 - y0 as f64;
            }
        }
    }
    let mut p = LpProblem::new(c);
    // Observed cells: P(Y=y, D=d) sums over the unobserved potential outcome.
    for (y, d, val) in [
        (1, 1, obs.p11),
        (0, 1, obs.p01),
        (1, 0, obs.p10),
        (0, 0, obs.p00),
    ] {
        let mut row = vec![0.0; 8];
        for other in 0..2 {
            let (y0, y1) = if d == 1 { (other, y) } else { (y, other) };
            row[idx(y0, y1, d)] = 1.0;
        }
        p.eq.push((row, val));
    }
    if monotone_response {
        for d in 0..2 {
            let mut row = vec![0.0; 8];
            row[idx(1, 0, d)] = 1.0;
            p.eq.push((row, 0.0));
        }
    }
    bounds(&p)
}

/// Mean of a binary outcome with missingness, under a Γ sensitivity bound
/// on the selection odds ratio: odds(Y=1 | missing) within Γ of
/// odds(Y=1 | observed). Γ = 1 is missing-at-random (point); Γ → ∞ is the
/// Manski bound. `p_y1_obs = P(Y=1, R=1)`, `p_obs = P(R=1)`.
pub fn missing_mean_bounds(p_y1_obs: f64, p_obs: f64, gamma: f64) -> Result<Bounds> {
    if !(0.0..=1.0).contains(&p_obs) || p_y1_obs < 0.0 || p_y1_obs > p_obs || gamma < 1.0 {
        return Err(Error::BadInput("missingness inputs".into()));
    }
    // Variables: [P(Y1,R1), P(Y0,R1), P(Y1,R0), P(Y0,R0)]; objective E[Y].
    let mut p = LpProblem::new(vec![1.0, 0.0, 1.0, 0.0]);
    p.eq.push((vec![1.0, 0.0, 0.0, 0.0], p_y1_obs));
    p.eq.push((vec![0.0, 1.0, 0.0, 0.0], p_obs - p_y1_obs));
    p.eq.push((vec![0.0, 0.0, 1.0, 1.0], 1.0 - p_obs));
    let p_y0_obs = p_obs - p_y1_obs;
    if gamma.is_finite() && p_y0_obs > 0.0 && p_y1_obs > 0.0 {
        let odds = p_y1_obs / p_y0_obs;
        // P(Y1,R0) <= Γ·odds·P(Y0,R0) and >= (odds/Γ)·P(Y0,R0).
        p.le.push((vec![0.0, 0.0, 1.0, -gamma * odds], 0.0));
        p.ge.push((vec![0.0, 0.0, 1.0, -odds / gamma], 0.0));
    }
    bounds(&p)
}

/// Balke–Pearl IV bounds on the ATE: binary instrument Z, treatment D,
/// outcome Y. Variables are the 16 response types `(y0, y1, d0, d1)`;
/// constraints match `P(Y=y, D=d | Z=z)` for both z. No monotonicity, no
/// exclusion beyond the type structure itself (Z affects Y only through D
/// is encoded by types: potential outcomes do not depend on z).
/// `obs[z] = [P(Y0,D0|z), P(Y0,D1|z), P(Y1,D0|z), P(Y1,D1|z)]`.
pub fn iv_ate_bounds(obs: [[f64; 4]; 2]) -> Result<Bounds> {
    for row in obs.iter() {
        let s: f64 = row.iter().sum();
        if row.iter().any(|v| *v < 0.0 || !v.is_finite()) || (s - 1.0).abs() > 1e-9 {
            return Err(Error::BadInput(
                "IV observed rows must be distributions".into(),
            ));
        }
    }
    let idx = |y0: usize, y1: usize, d0: usize, d1: usize| y0 + 2 * y1 + 4 * d0 + 8 * d1;
    let mut c = vec![0.0; 16];
    for y0 in 0..2 {
        for y1 in 0..2 {
            for d0 in 0..2 {
                for d1 in 0..2 {
                    c[idx(y0, y1, d0, d1)] = y1 as f64 - y0 as f64;
                }
            }
        }
    }
    let mut p = LpProblem::new(c);
    for (z, obs_z) in obs.iter().enumerate() {
        for y in 0..2 {
            for d in 0..2 {
                let mut row = vec![0.0; 16];
                for y0 in 0..2 {
                    for y1 in 0..2 {
                        for d0 in 0..2 {
                            for d1 in 0..2 {
                                let dz = if z == 0 { d0 } else { d1 };
                                let yd = if dz == 0 { y0 } else { y1 };
                                if dz == d && yd == y {
                                    row[idx(y0, y1, d0, d1)] = 1.0;
                                }
                            }
                        }
                    }
                }
                p.eq.push((row, obs_z[y * 2 + d]));
            }
        }
    }
    bounds(&p)
}

/// Fréchet–Hoeffding bounds on `P(A=1, B=1)` from marginals — the smallest
/// possible conditional-LP example, included as a sanity fixture.
pub fn frechet_bounds(p_a: f64, p_b: f64) -> Result<Bounds> {
    if !(0.0..=1.0).contains(&p_a) || !(0.0..=1.0).contains(&p_b) {
        return Err(Error::BadInput("marginals".into()));
    }
    // Variables [p11, p10, p01, p00].
    let mut p = LpProblem::new(vec![1.0, 0.0, 0.0, 0.0]);
    p.eq.push((vec![1.0, 1.0, 0.0, 0.0], p_a));
    p.eq.push((vec![1.0, 0.0, 1.0, 0.0], p_b));
    p.eq.push((vec![1.0, 1.0, 1.0, 1.0], 1.0));
    bounds(&p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn textbook_lp() {
        // max 3x+2y s.t. x+y<=4, 2x+y<=5 -> (1,3), value 9.
        let mut p = LpProblem::new(vec![3.0, 2.0]);
        p.le.push((vec![1.0, 1.0], 4.0));
        p.le.push((vec![2.0, 1.0], 5.0));
        let s = solve(&p, Sense::Max).unwrap();
        assert!(approx(s.value, 9.0));
        assert!(s.verify(&p, 1e-9).unwrap() < 1e-9);
    }

    #[test]
    fn infeasible_and_unbounded_are_errors_not_numbers() {
        let mut p = LpProblem::new(vec![1.0]);
        p.le.push((vec![1.0], 1.0));
        p.ge.push((vec![1.0], 2.0));
        assert_eq!(solve(&p, Sense::Max).unwrap_err(), Error::Infeasible);
        let p2 = LpProblem::new(vec![1.0]);
        assert_eq!(solve(&p2, Sense::Max).unwrap_err(), Error::Unbounded);
    }

    #[test]
    fn beale_cycling_example_terminates() {
        // Beale's degenerate LP cycles under naive pivot rules; Bland must not.
        let mut p = LpProblem::new(vec![0.75, -150.0, 0.02, -6.0]);
        p.le.push((vec![0.25, -60.0, -0.04, 9.0], 0.0));
        p.le.push((vec![0.5, -90.0, -0.02, 3.0], 0.0));
        p.le.push((vec![0.0, 0.0, 1.0, 0.0], 1.0));
        let s = solve(&p, Sense::Max).unwrap();
        assert!(approx(s.value, 0.05), "value {}", s.value);
    }

    #[test]
    fn random_lp_matches_vertex_enumeration() {
        // Deterministic LCG; small LPs in a box, brute force over vertices
        // formed by n tight constraints (independent of the simplex).
        let mut seed = 0x12345678u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        for _trial in 0..60 {
            let n = 3;
            let c: Vec<f64> = (0..n).map(|_| rnd() * 2.0 - 1.0).collect();
            let mut p = LpProblem::new(c.clone());
            let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();
            for _ in 0..5 {
                let row: Vec<f64> = (0..n).map(|_| rnd() * 2.0 - 0.5).collect();
                let rhs = 0.5 + rnd() * 2.0;
                rows.push((row.clone(), rhs));
                p.le.push((row, rhs));
            }
            for i in 0..n {
                let mut row = vec![0.0; n];
                row[i] = 1.0;
                rows.push((row.clone(), 3.0));
                p.le.push((row, 3.0));
                let mut neg = vec![0.0; n];
                neg[i] = -1.0;
                rows.push((neg, 0.0)); // x_i >= 0 as tight candidate
            }
            let got = solve(&p, Sense::Max).unwrap().value;
            // Enumerate triples of tight rows, solve, keep feasible best.
            let mut best = f64::NEG_INFINITY;
            let r = rows.len();
            for i in 0..r {
                for j in i + 1..r {
                    for k in j + 1..r {
                        let mat = vec![rows[i].0.clone(), rows[j].0.clone(), rows[k].0.clone()];
                        if let Some(inv) = invert(&mat) {
                            let rhs = [rows[i].1, rows[j].1, rows[k].1];
                            let x: Vec<f64> = (0..n)
                                .map(|a| (0..n).map(|b| inv[a][b] * rhs[b]).sum())
                                .collect();
                            let feasible = x.iter().all(|v| *v >= -1e-9)
                                && p.le.iter().all(|(row, rhs)| {
                                    row.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()
                                        <= rhs + 1e-9
                                });
                            if feasible {
                                best = best.max(c.iter().zip(&x).map(|(a, b)| a * b).sum());
                            }
                        }
                    }
                }
            }
            assert!((got - best).abs() < 1e-7, "simplex {got} vs brute {best}");
        }
    }

    #[test]
    fn manski_ate_textbook() {
        let obs = Observed {
            p11: 0.30,
            p01: 0.20,
            p10: 0.10,
            p00: 0.40,
        };
        let b = ate_bounds(&obs, false).unwrap();
        // E[Y1] in [0.30, 0.80], E[Y0] in [0.10, 0.60] -> ATE in [-0.30, 0.70]?
        // Sharp LP answer is what we assert against the closed form:
        // lo = p11 - (p10 + P(D=1)) = 0.30 - 0.60 = -0.30
        // hi = (p11 + P(D=0)) - p10 = 0.80 - 0.10 = 0.70
        assert!(approx(b.lo, -0.30), "lo {}", b.lo);
        assert!(approx(b.hi, 0.70), "hi {}", b.hi);
        assert!(b.verify(1e-9));
        assert_eq!(b.classify(2.0), Identification::Bounded);
    }

    #[test]
    fn monotone_response_narrows_and_floors_at_zero() {
        let obs = Observed {
            p11: 0.30,
            p01: 0.20,
            p10: 0.10,
            p00: 0.40,
        };
        let b = ate_bounds(&obs, true).unwrap();
        assert!(b.lo >= -1e-9, "MTR lo {}", b.lo);
        assert!(b.width() < 1.0);
        assert!(b.verify(1e-9));
    }

    #[test]
    fn missingness_gamma_sweep_is_nested() {
        let rows = sensitivity_sweep(&[1.0, 1.5, 2.0, 4.0, f64::INFINITY], |g| {
            // Rebuild via the estimand's problem shape: use bounds directly
            // by returning a problem is awkward; emulate with gamma in closure
            // through missing_mean_bounds in the assertion below instead.
            let _ = g;
            Err(Error::BadInput("unused".into()))
        });
        assert!(rows.is_err()); // sweep propagates builder errors honestly
        let mut prev_width = -1.0;
        for g in [1.0, 1.5, 2.0, 4.0, 16.0, f64::INFINITY] {
            let b = missing_mean_bounds(0.24, 0.8, g).unwrap();
            assert!(b.width() >= prev_width - 1e-12, "width not nested at {g}");
            prev_width = b.width();
            assert!(b.verify(1e-9));
        }
        let mar = missing_mean_bounds(0.24, 0.8, 1.0).unwrap();
        assert!(
            approx(mar.lo, 0.3) && approx(mar.hi, 0.3),
            "MAR point {}",
            mar.lo
        );
        let manski = missing_mean_bounds(0.24, 0.8, f64::INFINITY).unwrap();
        assert!(approx(manski.lo, 0.24) && approx(manski.hi, 0.44));
    }

    #[test]
    fn balke_pearl_contains_truth_and_beats_manski() {
        // Known DGP over response types: build observed IV table from a
        // type distribution with true ATE known, then check containment.
        // Types (y0,y1,d0,d1) with masses:
        let types: [((usize, usize, usize, usize), f64); 6] = [
            ((0, 1, 0, 1), 0.20), // complier, helped
            ((0, 0, 0, 1), 0.10), // complier, no effect
            ((1, 1, 1, 1), 0.15), // always-taker
            ((0, 0, 0, 0), 0.35), // never-taker
            ((0, 1, 1, 1), 0.10), // always-taker, helped
            ((1, 0, 0, 0), 0.10), // never-taker, harmed if treated
        ];
        let true_ate: f64 = types
            .iter()
            .map(|((y0, y1, _, _), m)| m * (*y1 as f64 - *y0 as f64))
            .sum();
        let mut obs = [[0.0; 4]; 2];
        for ((y0, y1, d0, d1), m) in types {
            for (z, obs_z) in obs.iter_mut().enumerate() {
                let d = if z == 0 { d0 } else { d1 };
                let y = if d == 0 { y0 } else { y1 };
                obs_z[y * 2 + d] += m;
            }
        }
        let b = iv_ate_bounds(obs).unwrap();
        assert!(
            b.lo <= true_ate + 1e-9 && true_ate <= b.hi + 1e-9,
            "true {true_ate} not in [{}, {}]",
            b.lo,
            b.hi
        );
        assert!(b.verify(1e-9));
        // Manski (no IV) on the z=1 arm alone must be at least as wide.
        let m = ate_bounds(
            &Observed {
                p11: obs[1][3],
                p01: obs[1][1],
                p10: obs[1][2],
                p00: obs[1][0],
            },
            false,
        )
        .unwrap();
        assert!(
            b.width() <= m.width() + 1e-9,
            "IV {} vs Manski {}",
            b.width(),
            m.width()
        );
    }

    #[test]
    fn conditional_aggregation_is_weighted_sharp() {
        // Two strata, each a missing-mean problem built by hand as LPs via
        // frechet-style joints: use ATE problems through ate_bounds' shape by
        // aggregating Bounds manually is not the API; build raw LPs instead.
        let mk = |p11: f64, p01: f64, p10: f64, p00: f64| {
            // E[Y1]-E[Y0] with vars [E1,E0] box constraints from Manski:
            // E1 in [p11, p11+p10+p00], E0 in [p10, p10+p11+p01].
            let mut p = LpProblem::new(vec![1.0, -1.0]);
            p.ge.push((vec![1.0, 0.0], p11));
            p.le.push((vec![1.0, 0.0], p11 + p10 + p00));
            p.ge.push((vec![0.0, 1.0], p10));
            p.le.push((vec![0.0, 1.0], p10 + p11 + p01));
            p
        };
        let strata = vec![
            (0.25, mk(0.30, 0.20, 0.10, 0.40)),
            (0.75, mk(0.10, 0.10, 0.30, 0.50)),
        ];
        let (lo, hi, per) = conditional_bounds(&strata).unwrap();
        assert!(approx(lo, 0.25 * per[0].lo + 0.75 * per[1].lo));
        assert!(approx(hi, 0.25 * per[0].hi + 0.75 * per[1].hi));
        assert!(per.iter().all(|b| b.verify(1e-9)));
        assert!(conditional_bounds(&[(0.5, mk(0.3, 0.2, 0.1, 0.4))]).is_err());
    }

    #[test]
    fn frechet_closed_form() {
        let b = frechet_bounds(0.6, 0.7).unwrap();
        assert!(approx(b.lo, 0.3) && approx(b.hi, 0.6));
        assert!(b.verify(1e-9));
    }

    #[test]
    fn tampered_certificate_rejected() {
        let obs = Observed {
            p11: 0.30,
            p01: 0.20,
            p10: 0.10,
            p00: 0.40,
        };
        let mut b = ate_bounds(&obs, false).unwrap();
        b.hi_cert.value += 0.1; // claim a wider bound than certified
        assert!(!b.verify(1e-9));
        let mut b2 = ate_bounds(&obs, false).unwrap();
        b2.lo_cert.x[0] += 0.05;
        assert!(!b2.verify(1e-9));
    }
}
