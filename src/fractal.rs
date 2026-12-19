//! Fast float64 path: divergence computation for the Collatz-map fractal.

use num_complex::Complex64;
use std::f64::consts::PI;

pub const FIX_CRITICAL_POINTS: bool = true;
pub const MAX_ITER: u32 = 60;

// Precomputed for the "shortcut" variant of the map (SHORTCUT = true in the Python original).
pub const CUTOFF_RE: f64 = 7.564545572282618e153;
pub const CUTOFF_IM: f64 = 112.10398935569289;
pub const INNER_FIXED_POINT: f64 = 0.277733766171606;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DivType {
    Converged,
    MaxIter,
    CutoffRe,
    CutoffIm,
}

fn smooth(x: f64, k: i32) -> f64 {
    let y = (PI * x).exp_m1() / PI.exp_m1();
    if k <= 1 {
        y
    } else {
        smooth(y, 6.min(k - 1))
    }
}

fn get_delta(x: f64, cutoff: f64) -> f64 {
    let nu = (x.abs() / cutoff).ln() / (PI * cutoff - cutoff.ln());
    let nu = nu.clamp(0.0, 1.0);
    smooth(1.0 - nu, 2)
}

/// Returns (g, divergence type), with g == -1.0 when the point converged or hit MAX_ITER.
#[inline]
pub fn divergence_count(z0: Complex64) -> (f64, DivType) {
    let mut z = z0;
    for k in 0..MAX_ITER {
        let c = (z * PI).cos();
        let z_fix = if FIX_CRITICAL_POINTS {
            (Complex64::new(0.5, 0.0) - c) * (z * PI).sin() / PI
        } else {
            Complex64::new(0.0, 0.0)
        };
        z = Complex64::new(0.25, 0.0) + z - (Complex64::new(0.25, 0.0) + Complex64::new(0.5, 0.0) * z) * c + z_fix;

        if z.im.abs() > CUTOFF_IM {
            return (k as f64 + get_delta(z.im, CUTOFF_IM), DivType::CutoffIm);
        }
        if z.re.abs() > CUTOFF_RE {
            return (k as f64 + get_delta(z.re, CUTOFF_RE), DivType::CutoffRe);
        }
        if z.norm() < INNER_FIXED_POINT {
            return (-1.0, DivType::Converged);
        }
    }
    (-1.0, DivType::MaxIter)
}

/// Maps the raw escape value `g` to a cyclic [0,1] value for colormap lookup, or -1 if undefined.
#[inline]
pub fn cyclic_map(g: f64) -> f64 {
    const FREQ_DIV: f64 = 12.0;
    let g = (0.0f64.max((g - 1.0) / FREQ_DIV)).ln_1p();
    if g >= 2f64.powi(51) {
        return -1.0;
    }
    1.0 - (2.0 * (g - g.floor()) - 1.0).abs()
}
