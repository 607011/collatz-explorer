//! Arbitrary-precision (GMP/MPFR/MPC via `rug`) path for deep zoom, mirroring
//! the Python original's mpmath-based `divergence_count_mp`.

use rug::{Complex, Float};

pub const MAX_ITER: u32 = super::fractal::MAX_ITER;

/// Bits-of-precision for a given number of requested decimal digits.
pub fn bits_for_digits(digits: u32) -> u32 {
    ((digits as f64) * std::f64::consts::LOG2_10).ceil() as u32 + 16
}

pub struct MpConstants {
    pub prec: u32,
    pub cutoff_re: Float,
    pub cutoff_im: Float,
    pub inner_fixed_point: Float,
    pub pi: Complex,
    pub half: Complex,
    pub quarter: Complex,
}

impl MpConstants {
    pub fn new(prec: u32) -> Self {
        let p = (prec, prec);
        MpConstants {
            prec,
            cutoff_re: Float::with_val(prec, crate::fractal::CUTOFF_RE),
            cutoff_im: Float::with_val(prec, crate::fractal::CUTOFF_IM),
            inner_fixed_point: Float::with_val(prec, crate::fractal::INNER_FIXED_POINT),
            pi: Complex::with_val(p, (Float::with_val(prec, rug::float::Constant::Pi), Float::with_val(prec, 0))),
            half: Complex::with_val(p, (Float::with_val(prec, 0.5), Float::with_val(prec, 0))),
            quarter: Complex::with_val(p, (Float::with_val(prec, 0.25), Float::with_val(prec, 0))),
        }
    }
}

fn complex_abs(z: &Complex) -> Float {
    let re = z.real().clone();
    let im = z.imag().clone();
    (re.clone() * re + im.clone() * im).sqrt()
}

fn smooth_mp(x: Float, k: i32, pi: &Float) -> Float {
    let em1 = pi.clone().exp_m1();
    let y = (pi.clone() * x).exp_m1() / em1;
    if k <= 1 {
        y
    } else {
        smooth_mp(y, 6.min(k - 1), pi)
    }
}

fn get_delta_mp(x: &Float, cutoff: &Float, pi: &Float) -> Float {
    let nu = (x.clone().abs() / cutoff.clone()).ln() / (pi.clone() * cutoff.clone() - cutoff.clone().ln());
    let zero = Float::with_val(x.prec(), 0);
    let one = Float::with_val(x.prec(), 1);
    let nu = nu.max(&zero).min(&one);
    smooth_mp(one - nu, 2, pi)
}

/// Returns g (the escape value), or -1.0 if the point converged / hit MAX_ITER.
pub fn divergence_count_mp(z0: &Complex, c: &MpConstants) -> f64 {
    let mut z = z0.clone();
    let pi_re = Float::with_val(c.prec, rug::float::Constant::Pi);
    for k in 0..MAX_ITER {
        let cosz = (z.clone() * c.pi.clone()).cos();
        let sinz = (z.clone() * c.pi.clone()).sin();
        let z_fix = (c.half.clone() - cosz.clone()) * sinz / c.pi.clone();
        z = c.quarter.clone() + z.clone() - (c.quarter.clone() + c.half.clone() * z.clone()) * cosz + z_fix;

        let im_abs = z.imag().clone().abs();
        if im_abs > c.cutoff_im {
            return k as f64 + get_delta_mp(z.imag(), &c.cutoff_im, &pi_re).to_f64();
        }
        let re_abs = z.real().clone().abs();
        if re_abs > c.cutoff_re {
            return k as f64 + get_delta_mp(z.real(), &c.cutoff_re, &pi_re).to_f64();
        }
        if complex_abs(&z) < c.inner_fixed_point {
            return -1.0;
        }
    }
    -1.0
}
