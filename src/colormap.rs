//! Precomputed colormap lookup tables, matching the matplotlib colormaps used
//! by the Python original (inferno, magma, plasma, viridis, cividis, turbo).

pub const CMAP_LEN: usize = 2000;

pub const COLORMAP_OPTIONS: [&str; 6] = ["inferno", "magma", "plasma", "viridis", "cividis", "turbo"];
pub const DEFAULT_COLORMAP: &str = "inferno";

fn gradient_for(name: &str) -> colorous::Gradient {
    match name {
        "inferno" => colorous::INFERNO,
        "magma" => colorous::MAGMA,
        "plasma" => colorous::PLASMA,
        "viridis" => colorous::VIRIDIS,
        "cividis" => colorous::CIVIDIS,
        "turbo" => colorous::TURBO,
        _ => colorous::INFERNO,
    }
}

/// Samples `CMAP_LEN` RGB entries from the named colormap, skipping the first
/// ~2% of the range (mirrors the Python original, which drops the darkest
/// few percent of each colormap before resampling).
pub fn build_colormap_array(name: &str) -> Vec<[u8; 3]> {
    let grad = gradient_for(name);
    (0..CMAP_LEN)
        .map(|i| {
            let t = 0.02 + 0.98 * (i as f64) / ((CMAP_LEN - 1) as f64);
            let c = grad.eval_continuous(t);
            [c.r, c.g, c.b]
        })
        .collect()
}
