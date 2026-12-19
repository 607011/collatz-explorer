//! Parallel arbitrary-precision rendering (deep zoom path).

use crate::fractal::cyclic_map;
use crate::fractal_mp::{divergence_count_mp, MpConstants};
use rayon::prelude::*;
use rug::{Complex, Float};

#[inline]
fn lookup(g: f64, cmap: &[[u8; 3]]) -> [u8; 3] {
    if g >= 0.0 {
        let t = cyclic_map(g);
        if t < 0.0 {
            return [0, 0, 0];
        }
        let idx = ((t * (cmap.len() - 1) as f64).round() as isize).clamp(0, (cmap.len() - 1) as isize) as usize;
        cmap[idx]
    } else {
        [0, 0, 0]
    }
}

/// Renders rows `[start_y, end_y)` using arbitrary-precision arithmetic (rug / GMP+MPFR+MPC).
/// `x_min`..`y_max` are passed as decimal strings so callers can carry more precision than f64.
#[allow(clippy::too_many_arguments)]
pub fn render_block_mp(
    start_y: usize,
    end_y: usize,
    width: usize,
    height: usize,
    x_min: &Float,
    x_max: &Float,
    y_min: &Float,
    y_max: &Float,
    cmap: &[[u8; 3]],
    prec: u32,
) -> Vec<u8> {
    let n_rows = end_y - start_y;
    let mut buf = vec![0u8; n_rows * width * 3];
    let re_span = Float::with_val(prec, x_max - x_min);
    let im_span = Float::with_val(prec, y_max - y_min);
    let width_f = Float::with_val(prec, width);
    let height_f = Float::with_val(prec, height);
    let consts = MpConstants::new(prec);

    buf.par_chunks_mut(width * 3).enumerate().for_each(|(rel_y, row)| {
        let y = start_y + rel_y;
        let im = Float::with_val(prec, y_max - Float::with_val(prec, &im_span * Float::with_val(prec, y)) / &height_f);
        for px in 0..width {
            let re = Float::with_val(prec, x_min + Float::with_val(prec, &re_span * Float::with_val(prec, px)) / &width_f);
            let z = Complex::with_val((prec, prec), (re, im.clone()));
            let g = divergence_count_mp(&z, &consts);
            let rgb = lookup(g, cmap);
            row[px * 3] = rgb[0];
            row[px * 3 + 1] = rgb[1];
            row[px * 3 + 2] = rgb[2];
        }
    });
    buf
}
