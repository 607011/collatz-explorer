# Collatz Explorer

An interactive explorer for the Collatz-map fractal on the complex plane, with real-time pan/zoom, selectable colormaps, and arbitrary-precision deep zoom.

<img width="1392" height="864" alt="grafik" src="https://github.com/user-attachments/assets/02ea4894-031d-43cb-96f5-9dad2a45bc7e" />


This repository contains:

- **Rust implementation** (repository root) — the actively developed, high-performance version. Uses [`egui`/`eframe`](https://github.com/emilk/egui) for the UI, [`wgpu`](https://github.com/gfx-rs/wgpu) (Metal on Apple Silicon) with a [`rayon`](https://github.com/rayon-rs/rayon)-parallel CPU fallback for the fast preview rendering, and [`rug`](https://crates.io/crates/rug) (GMP/MPFR/MPC) for arbitrary-precision deep-zoom rendering.
- **[`prototype/`](prototype/)** — the original Python prototype (matplotlib + Numba + mpmath), kept for reference.

## What am I looking at?

The classic Collatz conjecture iterates, for a positive integer *n*: halve it if even, or apply `3n+1` if odd, and asks whether this always reaches 1.

To turn that into a fractal, the two integer branches are replaced by a single formula that agrees with them on the real axis but is defined for any complex number *z*, using `cos(πz)` to smoothly switch between the "even" and "odd" case (it is `+1` on even integers, `-1` on odd ones):

```
z ↦ 0.25 + z − (0.25 + 0.5·z)·cos(πz) + correction term
```

(the `correction term` keeps every integer a fixed point of the map, matching the original conjecture's behavior at those points.) This repository renders the "shortcut" variant, which combines the halving and `3n+1` steps.

Each pixel represents a starting value *z* in the complex plane. The app iterates the map up to 60 times and colors the pixel by *how fast* the iterate escapes to infinity — the same escape-time technique used for the Mandelbrot set. Points that converge to the map's small inner fixed point (not infinity) are painted black. Zooming far enough in reveals self-similar detail at every scale, which is why the deep-zoom mode switches from ordinary 64-bit floats to arbitrary-precision arithmetic.

## Features

- GPU-accelerated rendering via `wgpu` (Metal on Apple Silicon), with an automatic CPU fallback if no compatible GPU is found
- Real-time rendering of the Collatz-map fractal at interactive frame rates
- Double-click to zoom in, double-right-click to zoom out, drag to zoom into a rectangle
- Six selectable colormaps (inferno, magma, plasma, viridis, cividis, turbo)
- Automatic switch to arbitrary-precision arithmetic for deep zooms beyond `f64` precision
- Save the current view as a PNG (`S` key)
- Reset to the initial view (`R` key), cycle precision mode (`P` key)

The status overlay shows which backend rendered the current view (`mode=wgpu (f32, GPU)`, `mode=float64+rayon`, or `mode=gmp/mpfr (… dps)` for deep zoom). The GPU path uses 32-bit floats, which is plenty for the fractal's visible structure; once a zoom gets deep enough to need more precision than `f32` (or `f64`) can offer, rendering automatically moves to the CPU-based arbitrary-precision path.

## Building and running

Requires a Rust toolchain ([rustup.rs](https://rustup.rs)) and, for deep-zoom support, GMP/MPFR/MPC (on macOS: `brew install gmp mpfr libmpc`).

```bash
cargo run --release
```

## Python prototype

The original prototype lives in [`prototype/`](prototype/) and requires [Pipenv](https://pipenv.pypa.io):

```bash
cd prototype
pipenv install
pipenv run python frac.py
```

## Releases

Pushing a git tag (e.g. `v1.0.0`) triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which builds release binaries for Linux and macOS and attaches them to a GitHub Release.
