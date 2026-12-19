mod app;
mod colormap;
mod fractal;
mod fractal_mp;
mod gpu;
mod render;
mod render_mp;

use app::FractalApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native("Collatz Explorer", options, Box::new(|_cc| Ok(Box::new(FractalApp::default()))))
}
