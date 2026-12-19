# Collatz Explorer

An interactive explorer for the Collatz-map fractal on the complex plane, with real-time pan/zoom, selectable colormaps, and arbitrary-precision deep zoom.

<img width="1392" height="864" alt="grafik" src="https://github.com/user-attachments/assets/02ea4894-031d-43cb-96f5-9dad2a45bc7e" />


This repository contains:

- **Rust implementation** (repository root) — the actively developed, high-performance version. Uses [`egui`/`eframe`](https://github.com/emilk/egui) for the UI, [`rayon`](https://github.com/rayon-rs/rayon) for parallel pixel rendering, and [`rug`](https://crates.io/crates/rug) (GMP/MPFR/MPC) for arbitrary-precision deep-zoom rendering.
- **[`prototype/`](prototype/)** — the original Python prototype (matplotlib + Numba + mpmath), kept for reference.

## Features

- Real-time rendering of the Collatz-map fractal at interactive frame rates
- Double-click to zoom in, double-right-click to zoom out, drag to zoom into a rectangle
- Six selectable colormaps (inferno, magma, plasma, viridis, cividis, turbo)
- Automatic switch to arbitrary-precision arithmetic for deep zooms beyond `f64` precision
- Save the current view as a PNG (`S` key)
- Reset to the initial view (`R` key), cycle precision mode (`P` key)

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

Pushing a git tag (e.g. `v1.0.0`) triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which builds release binaries for Linux, macOS and Windows and attaches them to a GitHub Release.
