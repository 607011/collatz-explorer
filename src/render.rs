//! Parallel (rayon) rendering of image rows for the fast float64 path.

use crate::fractal::{cyclic_map, divergence_count};
use num_complex::Complex64;
use rayon::prelude::*;

#[inline]
fn pixel_to_z(px: usize, y: usize, width: usize, height: usize, x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Complex64 {
    let re = x_min + (x_max - x_min) * (px as f64) / (width as f64);
    let im = y_max - (y_max - y_min) * (y as f64) / (height as f64);
    Complex64::new(re, im)
}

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

/// Renders rows `[start_y, end_y)` of a `width`x`height` image into a tightly
/// packed RGB buffer, in parallel across rows.
pub fn render_block(
    start_y: usize,
    end_y: usize,
    width: usize,
    height: usize,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    cmap: &[[u8; 3]],
) -> Vec<u8> {
    let n_rows = end_y - start_y;
    let mut buf = vec![0u8; n_rows * width * 3];
    buf.par_chunks_mut(width * 3).enumerate().for_each(|(rel_y, row)| {
        let y = start_y + rel_y;
        for px in 0..width {
            let z = pixel_to_z(px, y, width, height, x_min, x_max, y_min, y_max);
            let (g, _div_type) = divergence_count(z);
            let rgb = lookup(g, cmap);
            row[px * 3] = rgb[0];
            row[px * 3 + 1] = rgb[1];
            row[px * 3 + 2] = rgb[2];
        }
    });
    buf
}
