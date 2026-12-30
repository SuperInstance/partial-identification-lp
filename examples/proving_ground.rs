//! Proving ground: synthetic strata, conditional LP vs pooled Manski,
//! IV bounds vs Manski, Gamma sweep. Deterministic; prints an FNV checksum
//! of rounded outputs so Thor (aarch64) and ProArt (x86_64) can be compared
//! byte-for-byte.
use partial_identification_lp::*;

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let mut lines = String::new();
    // 8 synthetic strata with varying compliance/outcome joints.
    let mut strata = Vec::new();
    let mut pooled = Observed {
        p11: 0.0,
        p01: 0.0,
        p10: 0.0,
        p00: 0.0,
    };
    for s in 0..8 {
        let w = 1.0 / 8.0;
        let p11 = 0.10 + 0.03 * s as f64;
        let p01 = 0.25 - 0.015 * s as f64;
        let p10 = 0.08 + 0.01 * s as f64;
        let p00 = 1.0 - p11 - p01 - p10;
        pooled.p11 += w * p11;
        pooled.p01 += w * p01;
        pooled.p10 += w * p10;
        pooled.p00 += w * p00;
        // Stratum LP in the 8-cell potential-outcome form, rebuilt via the
        // public estimand by aggregating its bounds' problem shape: use a
        // box LP equivalent for aggregation demonstration.
        let mut p = LpProblem::new(vec![1.0, -1.0]);
        p.ge.push((vec![1.0, 0.0], p11));
        p.le.push((vec![1.0, 0.0], p11 + p10 + p00));
        p.ge.push((vec![0.0, 1.0], p10));
        p.le.push((vec![0.0, 1.0], p10 + p11 + p01));
        strata.push((w, p));
    }
    let (lo, hi, per) = conditional_bounds(&strata).unwrap();
    let pooled_b = ate_bounds(&pooled, false).unwrap();
    lines += &format!(
        "conditional-ate [{lo:.6}, {hi:.6}] width {:.6} certs {}\n",
        hi - lo,
        per.iter().all(|b| b.verify(1e-9))
    );
    lines += &format!(
        "pooled-manski [{:.6}, {:.6}] width {:.6} (no assumptions: conditioning alone cannot narrow)\n",
        pooled_b.lo,
        pooled_b.hi,
        pooled_b.width()
    );
    // Where conditioning pays: a per-stratum Gamma=2 selection bound is
    // stronger than the same Gamma imposed only on the pooled population.
    let (mut clo, mut chi, mut pool_y1, mut pool_obs) = (0.0, 0.0, 0.0, 0.0);
    for s in 0..8 {
        let p_obs = 0.55 + 0.05 * s as f64;
        let p_y1 = p_obs * (0.15 + 0.07 * s as f64);
        pool_y1 += p_y1 / 8.0;
        pool_obs += p_obs / 8.0;
        let b = missing_mean_bounds(p_y1, p_obs, 2.0).unwrap();
        clo += b.lo / 8.0;
        chi += b.hi / 8.0;
    }
    let pooled_g = missing_mean_bounds(pool_y1, pool_obs, 2.0).unwrap();
    lines += &format!(
        "gamma2 conditional [{clo:.6}, {chi:.6}] width {:.6} vs pooled width {:.6}\n",
        chi - clo,
        pooled_g.width()
    );
    for g in [1.0, 1.5, 2.0, 4.0, f64::INFINITY] {
        let b = missing_mean_bounds(0.24, 0.8, g).unwrap();
        lines += &format!(
            "gamma {g}: [{:.6}, {:.6}] width {:.6}\n",
            b.lo,
            b.hi,
            b.width()
        );
    }
    let iv = iv_ate_bounds([[0.55, 0.05, 0.25, 0.15], [0.20, 0.20, 0.10, 0.50]]).unwrap();
    lines += &format!(
        "balke-pearl [{:.6}, {:.6}] width {:.6} cert {}\n",
        iv.lo,
        iv.hi,
        iv.width(),
        iv.verify(1e-9)
    );
    print!("{lines}");
    println!("checksum {:016x}", fnv(&lines));
}
