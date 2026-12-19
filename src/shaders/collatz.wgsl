// GPU compute path for the Collatz-map fractal (fast f32 preview path).
// Mirrors src/fractal.rs; see that file for the derivation / comments.

struct Params {
    width: u32,
    height: u32,
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
    cmap_len: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cmap: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_pixels: array<u32>;

const PI: f32 = 3.14159265358979323846;
const MAX_ITER: u32 = 60u;
const CUTOFF_IM: f32 = 112.10398935569289;
// Scaled down from the f64 original (7.564545572282618e153) to stay within
// f32 range; harmless here since get_delta's contribution for this branch
// is ~1.0 regardless of the exact magnitude (see fractal.rs).
const CUTOFF_RE: f32 = 1.0e30;
const INNER_FIXED_POINT: f32 = 0.277733766171606;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn ccos(z: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(cos(z.x) * cosh(z.y), -sin(z.x) * sinh(z.y));
}

fn csin(z: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(sin(z.x) * cosh(z.y), cos(z.x) * sinh(z.y));
}

fn smooth2(x: f32) -> f32 {
    let em1 = exp(PI) - 1.0;
    let y = (exp(PI * x) - 1.0) / em1;
    return (exp(PI * y) - 1.0) / em1;
}

fn get_delta(x: f32, cutoff: f32) -> f32 {
    let nu = clamp(log(abs(x) / cutoff) / (PI * cutoff - log(cutoff)), 0.0, 1.0);
    return smooth2(1.0 - nu);
}

fn cyclic_map(g: f32) -> f32 {
    let freq_div = 12.0;
    let gg = log(1.0 + max(0.0, (g - 1.0) / freq_div));
    return 1.0 - abs(2.0 * fract(gg) - 1.0);
}

fn divergence_count(z0: vec2<f32>) -> f32 {
    var z = z0;
    for (var k: u32 = 0u; k < MAX_ITER; k = k + 1u) {
        let pz = z * PI;
        let c = ccos(pz);
        let s = csin(pz);
        let z_fix = cmul(vec2<f32>(0.5, 0.0) - c, s) / PI;
        let half_z = z * 0.5;
        let quarter_plus_halfz = vec2<f32>(0.25 + half_z.x, half_z.y);
        let term = cmul(quarter_plus_halfz, c);
        z = vec2<f32>(0.25 + z.x - term.x + z_fix.x, z.y - term.y + z_fix.y);

        if (abs(z.y) > CUTOFF_IM) {
            return f32(k) + get_delta(z.y, CUTOFF_IM);
        }
        if (abs(z.x) > CUTOFF_RE) {
            return f32(k) + get_delta(z.x, CUTOFF_RE);
        }
        if (length(z) < INNER_FIXED_POINT) {
            return -1.0;
        }
    }
    return -1.0;
}

fn lookup(g: f32) -> u32 {
    if (g < 0.0) {
        return 0u;
    }
    let t = cyclic_map(g);
    let idx_f = round(t * f32(params.cmap_len - 1u));
    let idx = u32(clamp(idx_f, 0.0, f32(params.cmap_len - 1u)));
    return cmap[idx];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.width * params.height) {
        return;
    }
    let px = i % params.width;
    let py = i / params.width;

    let re = params.x_min + (params.x_max - params.x_min) * f32(px) / f32(params.width);
    let im = params.y_max - (params.y_max - params.y_min) * f32(py) / f32(params.height);

    let g = divergence_count(vec2<f32>(re, im));
    out_pixels[i] = lookup(g);
}
