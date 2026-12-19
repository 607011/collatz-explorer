use crate::colormap::{build_colormap_array, COLORMAP_OPTIONS, DEFAULT_COLORMAP};
use crate::fractal_mp::bits_for_digits;
use crate::gpu::GpuContext;
use crate::{render, render_mp};
use eframe::egui;
use rug::Float;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;

const STORE_PREC: u32 = 2048;
const ROWS_PER_STEP: usize = 24;
const ZOOM_FACTOR: f64 = 0.5;
// Auto-mode thresholds on pixel_step (re_range / width) for switching
// rendering backend as the view gets deeper: GPU (f32) -> CPU (f64) -> GMP
// (arbitrary precision). Each is set with headroom above where that
// backend's numeric type actually runs out of precision (~1.2e-7 relative
// for f32, ~2.2e-16 for f64, for values of order 1).
const GPU_PIXEL_STEP: f64 = 1e-6;
const DEEP_ZOOM_PIXEL_STEP: f64 = 1e-14;
const MP_DPS_PADDING: u32 = 20;
const MP_DPS_MIN: u32 = 50;
const MP_DPS_MAX: u32 = 500;
const PRECISION_MODES: [&str; 4] = ["auto", "gpu", "cpu", "mp"];

const RESOLUTION: f64 = 1920.0 * 1080.0;
const ASPECT_RATIO: f64 = 21.0 / 9.0;
const INITIAL_RE_RANGE: f64 = 10.0;

enum RenderMsg {
    Rows { start_y: usize, data: Vec<u8> },
    Done { elapsed_ms: f64 },
}

pub struct FractalApp {
    center_re: Float,
    center_im: Float,
    re_range: Float,
    width: usize,
    height: usize,
    aspect_ratio: f64,
    precision_mode: usize,
    current_dps: u32,
    colormap_name: String,
    cmap_cache: HashMap<String, Vec<[u8; 3]>>,
    image_data: Vec<u8>,
    texture: Option<egui::TextureHandle>,
    texture_dirty: bool,
    render_token: Arc<AtomicUsize>,
    rx: Option<mpsc::Receiver<RenderMsg>>,
    current_y: usize,
    render_started_at: Instant,
    done_message: String,
    saved_message: Option<String>,
    drag_start_screen: Option<egui::Pos2>,
    drag_current_screen: Option<egui::Pos2>,
    last_canvas_size: (usize, usize),
    gpu: Option<Arc<GpuContext>>,
    last_backend: &'static str,
}

impl Default for FractalApp {
    fn default() -> Self {
        let initial_width = ((RESOLUTION * ASPECT_RATIO).sqrt()).round() as usize;
        let initial_height = (initial_width as f64 / ASPECT_RATIO).round() as usize;

        let mut app = FractalApp {
            center_re: Float::with_val(STORE_PREC, 0),
            center_im: Float::with_val(STORE_PREC, 0),
            re_range: Float::with_val(STORE_PREC, INITIAL_RE_RANGE),
            width: initial_width,
            height: initial_height,
            aspect_ratio: initial_width as f64 / initial_height as f64,
            precision_mode: 0,
            current_dps: MP_DPS_MIN,
            colormap_name: DEFAULT_COLORMAP.to_string(),
            cmap_cache: HashMap::new(),
            image_data: vec![0u8; initial_width * initial_height * 3],
            texture: None,
            texture_dirty: true,
            render_token: Arc::new(AtomicUsize::new(0)),
            rx: None,
            current_y: 0,
            render_started_at: Instant::now(),
            done_message: String::new(),
            saved_message: None,
            drag_start_screen: None,
            drag_current_screen: None,
            last_canvas_size: (initial_width, initial_height),
            gpu: pollster::block_on(GpuContext::new()).map(Arc::new),
            last_backend: "cpu",
        };
        for name in COLORMAP_OPTIONS {
            app.cmap_cache.insert(name.to_string(), build_colormap_array(name));
        }
        app.start_render();
        app
    }
}

impl FractalApp {
    fn cmap(&self) -> &[[u8; 3]] {
        &self.cmap_cache[&self.colormap_name]
    }

    fn bounds(&self) -> (Float, Float, Float, Float) {
        let half_range = self.re_range.clone() / 2u32;
        let x_min = self.center_re.clone() - half_range.clone();
        let x_max = self.center_re.clone() + half_range;
        let y_half = self.re_range.clone() / (2.0 * self.aspect_ratio);
        let y_min = self.center_im.clone() - y_half.clone();
        let y_max = self.center_im.clone() + y_half;
        (x_min, x_max, y_min, y_max)
    }

    fn bounds_f64(&self) -> (f64, f64, f64, f64) {
        let (x_min, x_max, y_min, y_max) = self.bounds();
        (x_min.to_f64(), x_max.to_f64(), y_min.to_f64(), y_max.to_f64())
    }

    fn update_canvas_size(&mut self, width: usize, height: usize) -> bool {
        let width = width.max(2);
        let height = height.max(2);
        if width == self.width && height == self.height {
            return false;
        }
        self.width = width;
        self.height = height;
        self.aspect_ratio = width as f64 / height as f64;
        self.image_data = vec![0u8; width * height * 3];
        true
    }

    /// Picks the rendering backend ("gpu", "cpu" or "mp") for the given
    /// pixel step, honoring an explicit precision_mode override, falling
    /// back from "gpu" to "cpu" when no GPU context is available, and
    /// updating current_dps for the "mp" case.
    fn select_backend(&mut self, pixel_step: &Float) -> &'static str {
        let step = pixel_step.to_f64();
        let mut backend = match PRECISION_MODES[self.precision_mode] {
            "gpu" => "gpu",
            "cpu" => "cpu",
            "mp" => "mp",
            _ => {
                if step < DEEP_ZOOM_PIXEL_STEP {
                    "mp"
                } else if step < GPU_PIXEL_STEP {
                    "cpu"
                } else {
                    "gpu"
                }
            }
        };
        if backend == "gpu" && self.gpu.is_none() {
            backend = "cpu";
        }

        if backend == "mp" {
            let neg_log10 = -pixel_step.clone().log10();
            let target_dps = neg_log10.ceil().to_f64() as i64 + MP_DPS_PADDING as i64;
            self.current_dps = target_dps.clamp(MP_DPS_MIN as i64, MP_DPS_MAX as i64) as u32;
        } else {
            self.current_dps = MP_DPS_MIN;
        }
        backend
    }

    fn start_render(&mut self) {
        let token = self.render_token.fetch_add(1, Ordering::SeqCst) + 1;
        self.current_y = 0;
        self.render_started_at = Instant::now();
        self.image_data.fill(0);
        self.texture_dirty = true;
        self.drag_start_screen = None;
        self.drag_current_screen = None;
        self.done_message.clear();

        let pixel_step = self.re_range.clone() / self.width as u32;
        let backend = self.select_backend(&pixel_step);
        self.last_backend = backend;

        let (x_min, x_max, y_min, y_max) = self.bounds();
        let width = self.width;
        let height = self.height;
        let cmap = self.cmap().to_vec();
        let dps = self.current_dps;
        let render_token = Arc::clone(&self.render_token);
        let gpu = if backend == "gpu" { self.gpu.clone() } else { None };

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);

        thread::spawn(move || {
            let started = Instant::now();
            if backend == "mp" {
                let bits = bits_for_digits(dps);
                let x_min = Float::with_val(bits, &x_min);
                let x_max = Float::with_val(bits, &x_max);
                let y_min = Float::with_val(bits, &y_min);
                let y_max = Float::with_val(bits, &y_max);
                let mut y = 0usize;
                while y < height {
                    if render_token.load(Ordering::SeqCst) != token {
                        return;
                    }
                    let end_y = (y + ROWS_PER_STEP).min(height);
                    let data = render_mp::render_block_mp(y, end_y, width, height, &x_min, &x_max, &y_min, &y_max, &cmap, bits);
                    if tx.send(RenderMsg::Rows { start_y: y, data }).is_err() {
                        return;
                    }
                    y = end_y;
                }
            } else if let Some(gpu) = gpu {
                let data = gpu.render_full(width, height, x_min.to_f64() as f32, x_max.to_f64() as f32, y_min.to_f64() as f32, y_max.to_f64() as f32, &cmap);
                if render_token.load(Ordering::SeqCst) != token {
                    return;
                }
                if tx.send(RenderMsg::Rows { start_y: 0, data }).is_err() {
                    return;
                }
            } else {
                let x_min = x_min.to_f64();
                let x_max = x_max.to_f64();
                let y_min = y_min.to_f64();
                let y_max = y_max.to_f64();
                let mut y = 0usize;
                while y < height {
                    if render_token.load(Ordering::SeqCst) != token {
                        return;
                    }
                    let end_y = (y + ROWS_PER_STEP).min(height);
                    let data = render::render_block(y, end_y, width, height, x_min, x_max, y_min, y_max, &cmap);
                    if tx.send(RenderMsg::Rows { start_y: y, data }).is_err() {
                        return;
                    }
                    y = end_y;
                }
            }
            if render_token.load(Ordering::SeqCst) == token {
                let _ = tx.send(RenderMsg::Done {
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                });
            }
        });
    }

    fn poll_render(&mut self) {
        let Some(rx) = &self.rx else { return };
        let mut received = false;
        while let Ok(msg) = rx.try_recv() {
            received = true;
            match msg {
                RenderMsg::Rows { start_y, data } => {
                    let row_len = self.width * 3;
                    let n_rows = data.len() / row_len;
                    let dst_start = start_y * row_len;
                    self.image_data[dst_start..dst_start + data.len()].copy_from_slice(&data);
                    self.current_y = start_y + n_rows;
                    self.texture_dirty = true;
                }
                RenderMsg::Done { elapsed_ms } => {
                    self.done_message = format!("Done in {elapsed_ms:.0} ms");
                }
            }
        }
        if received {
            self.texture_dirty = true;
        }
    }

    fn reset_view(&mut self) {
        self.center_re = Float::with_val(STORE_PREC, 0);
        self.center_im = Float::with_val(STORE_PREC, 0);
        self.re_range = Float::with_val(STORE_PREC, INITIAL_RE_RANGE);
        self.start_render();
    }

    fn zoom_at(&mut self, fx: f64, fy: f64, factor: f64) {
        self.center_re = Float::with_val(STORE_PREC, fx);
        self.center_im = Float::with_val(STORE_PREC, fy);
        self.re_range = self.re_range.clone() * factor;
        self.start_render();
    }

    fn zoom_rect(&mut self, cx: f64, cy: f64, selected_re_range: f64) {
        self.center_re = Float::with_val(STORE_PREC, cx);
        self.center_im = Float::with_val(STORE_PREC, cy);
        self.re_range = Float::with_val(STORE_PREC, selected_re_range);
        self.start_render();
    }

    fn save_image(&mut self) {
        let timestamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let filename = format!("Collatz_Shortcut_{timestamp}.png");
        match image::RgbImage::from_raw(self.width as u32, self.height as u32, self.image_data.clone()) {
            Some(img) => match img.save(&filename) {
                Ok(()) => self.saved_message = Some(format!("Saved image as {filename}")),
                Err(e) => self.saved_message = Some(format!("Save failed: {e}")),
            },
            None => self.saved_message = Some("Save failed: buffer size mismatch".to_string()),
        }
    }

    fn status_text(&self) -> String {
        let progress = if self.current_y >= self.height {
            self.done_message.clone()
        } else {
            format!("Rendering... {:.1}%", 100.0 * self.current_y as f64 / self.height as f64)
        };
        let mode = match self.last_backend {
            "mp" => format!("mode=gmp/mpfr ({} dps)", self.current_dps),
            "gpu" => "mode=wgpu (f32, GPU)".to_string(),
            _ => "mode=float64+rayon".to_string(),
        };
        format!(
            "{progress}\ncenter=({:.12}, {:.12})\nrange={:.12}\ncolormap={}\nprecision={} | {mode}",
            self.center_re.to_f64(),
            self.center_im.to_f64(),
            self.re_range.to_f64(),
            self.colormap_name,
            PRECISION_MODES[self.precision_mode],
        )
    }
}

impl eframe::App for FractalApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_render();

        egui::SidePanel::right("colormap_panel")
            .resizable(false)
            .exact_width(140.0)
            .show(ctx, |ui| {
                ui.add_space(8.0);
                ui.heading("Color scheme");
                let mut changed = false;
                for name in COLORMAP_OPTIONS {
                    if ui.radio(self.colormap_name == name, name).clicked() && self.colormap_name != name {
                        self.colormap_name = name.to_string();
                        changed = true;
                    }
                }
                if changed {
                    self.start_render();
                }
                ui.separator();
                ui.label("R: reset");
                ui.label("S: save PNG");
                ui.label("P: precision mode");
                ui.label("Double-click: zoom in");
                ui.label("Double-right-click: zoom out");
                ui.label("Drag: rectangle zoom");
                if let Some(msg) = &self.saved_message {
                    ui.separator();
                    ui.label(msg);
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let available = ui.available_size();
            let new_w = available.x.max(2.0) as usize;
            let new_h = available.y.max(2.0) as usize;
            if (new_w, new_h) != self.last_canvas_size {
                self.last_canvas_size = (new_w, new_h);
                if self.update_canvas_size(new_w, new_h) {
                    self.start_render();
                }
            }

            if self.texture_dirty {
                let color_image = egui::ColorImage::from_rgb([self.width, self.height], &self.image_data);
                match &mut self.texture {
                    Some(tex) => tex.set(color_image, egui::TextureOptions::NEAREST),
                    None => self.texture = Some(ctx.load_texture("fractal", color_image, egui::TextureOptions::NEAREST)),
                }
                self.texture_dirty = false;
            }

            let texture = self.texture.as_ref().unwrap();
            let response = ui.add(
                egui::Image::new(texture)
                    .fit_to_exact_size(ui.available_size())
                    .sense(egui::Sense::click_and_drag()),
            );
            let rect = response.rect;
            let (x_min, x_max, y_min, y_max) = self.bounds_f64();
            let to_fractal = |pos: egui::Pos2| -> (f64, f64) {
                let fx = x_min + (x_max - x_min) * ((pos.x - rect.left()) / rect.width()) as f64;
                let fy = y_max - (y_max - y_min) * ((pos.y - rect.top()) / rect.height()) as f64;
                (fx, fy)
            };

            // Double-click zoom in / double-right-click zoom out.
            if response.double_clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let (fx, fy) = to_fractal(pos);
                    self.zoom_at(fx, fy, ZOOM_FACTOR);
                }
            }
            let right_double_click = ctx.input(|i| i.pointer.button_double_clicked(egui::PointerButton::Secondary));
            if right_double_click && response.hovered() {
                if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                    let (fx, fy) = to_fractal(pos);
                    self.zoom_at(fx, fy, 1.0 / ZOOM_FACTOR);
                }
            }

            // Drag rectangle zoom.
            if response.drag_started() {
                self.drag_start_screen = response.interact_pointer_pos();
                self.drag_current_screen = self.drag_start_screen;
            } else if response.dragged() {
                self.drag_current_screen = response.interact_pointer_pos();
            } else if response.drag_stopped() {
                if let (Some(start), Some(end)) = (self.drag_start_screen, self.drag_current_screen) {
                    let (x0, y0) = to_fractal(start);
                    let (x1, y1) = to_fractal(end);
                    let dx = (x1 - x0).abs();
                    let dy = (y1 - y0).abs();
                    let min_span = self.re_range.to_f64() * 1e-4;
                    if dx >= min_span && dy >= min_span / self.aspect_ratio {
                        let cx = (x0 + x1) / 2.0;
                        let cy = (y0 + y1) / 2.0;
                        let selected_re_range = dx.max(dy * self.aspect_ratio);
                        self.zoom_rect(cx, cy, selected_re_range);
                    }
                }
                self.drag_start_screen = None;
                self.drag_current_screen = None;
            }

            // Selection rectangle overlay while dragging.
            if let (Some(start), Some(end)) = (self.drag_start_screen, self.drag_current_screen) {
                let sel = egui::Rect::from_two_pos(start, end);
                ui.painter().rect_stroke(sel, 0.0, egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
            }

            // Status overlay (top-left).
            let status = self.status_text();
            let status_pos = rect.left_top() + egui::vec2(8.0, 8.0);
            ui.painter().text(
                status_pos,
                egui::Align2::LEFT_TOP,
                status,
                egui::FontId::monospace(13.0),
                egui::Color32::WHITE,
            );

            // Keyboard shortcuts.
            if ctx.input(|i| i.key_pressed(egui::Key::R)) {
                self.reset_view();
            }
            if ctx.input(|i| i.key_pressed(egui::Key::S)) {
                self.save_image();
            }
            if ctx.input(|i| i.key_pressed(egui::Key::P)) {
                self.precision_mode = (self.precision_mode + 1) % PRECISION_MODES.len();
                self.start_render();
            }
        });

        if self.current_y < self.height {
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}
