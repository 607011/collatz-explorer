//! GPU-accelerated rendering via wgpu (Metal on Apple Silicon, Vulkan/DX12
//! elsewhere). Computes the same divergence map as `render::render_block`,
//! but in f32 on the GPU, for the whole image in one dispatch. Falls back
//! gracefully (returns `None` from `GpuContext::new`) when no compute-capable
//! adapter is available, in which case the caller uses the CPU/rayon path.

use std::sync::Mutex;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
    cmap_len: u32,
    _pad: u32,
}

struct Buffers {
    width: usize,
    height: usize,
    cmap_len: usize,
    uniform: wgpu::Buffer,
    cmap: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    // Cached GPU-side buffers, recreated when size/cmap length changes.
    buffers: Mutex<Option<Buffers>>,
}

impl GpuContext {
    pub async fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await?;
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("collatz-explorer gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("collatz compute shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/collatz.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("collatz bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("collatz pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("collatz compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Some(GpuContext {
            device,
            queue,
            pipeline,
            bind_group_layout,
            buffers: Mutex::new(None),
        })
    }

    fn ensure_buffers(&self, width: usize, height: usize, cmap: &[[u8; 3]]) {
        let mut guard = self.buffers.lock().unwrap();
        let needs_new = match &*guard {
            Some(b) => b.width != width || b.height != height || b.cmap_len != cmap.len(),
            None => true,
        };
        if needs_new {
            let n_pixels = width * height;
            let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let cmap_packed: Vec<u32> = cmap.iter().map(|c| pack_rgb(*c)).collect();
            let cmap_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cmap"),
                contents: bytemuck::cast_slice(&cmap_packed),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("output"),
                size: (n_pixels * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: (n_pixels * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("collatz bind group"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cmap_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: output.as_entire_binding() },
                ],
            });
            *guard = Some(Buffers {
                width,
                height,
                cmap_len: cmap.len(),
                uniform,
                cmap: cmap_buf,
                output,
                staging,
                bind_group,
            });
        } else if let Some(b) = &*guard {
            // Colormap contents may have changed even if its length didn't.
            let cmap_packed: Vec<u32> = cmap.iter().map(|c| pack_rgb(*c)).collect();
            self.queue.write_buffer(&b.cmap, 0, bytemuck::cast_slice(&cmap_packed));
        }
    }

    /// Renders the whole image in one GPU dispatch and returns a tightly
    /// packed RGB buffer (height*width*3 bytes), matching the CPU path.
    pub fn render_full(
        &self,
        width: usize,
        height: usize,
        x_min: f32,
        x_max: f32,
        y_min: f32,
        y_max: f32,
        cmap: &[[u8; 3]],
    ) -> Vec<u8> {
        self.ensure_buffers(width, height, cmap);
        let guard = self.buffers.lock().unwrap();
        let b = guard.as_ref().unwrap();

        let params = Params {
            width: width as u32,
            height: height as u32,
            x_min,
            x_max,
            y_min,
            y_max,
            cmap_len: cmap.len() as u32,
            _pad: 0,
        };
        self.queue.write_buffer(&b.uniform, 0, bytemuck::bytes_of(&params));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("collatz encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("collatz compute pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &b.bind_group, &[]);
            let n_pixels = (width * height) as u32;
            let workgroups = n_pixels.div_ceil(64);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        let byte_len = (width * height * 4) as u64;
        encoder.copy_buffer_to_buffer(&b.output, 0, &b.staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = b.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map_async callback dropped").expect("buffer mapping failed");

        let data = slice.get_mapped_range();
        let packed: &[u32] = bytemuck::cast_slice(&data);
        let mut rgb = vec![0u8; width * height * 3];
        for (i, p) in packed.iter().enumerate() {
            rgb[i * 3] = (*p & 0xff) as u8;
            rgb[i * 3 + 1] = ((*p >> 8) & 0xff) as u8;
            rgb[i * 3 + 2] = ((*p >> 16) & 0xff) as u8;
        }
        drop(data);
        b.staging.unmap();
        rgb
    }
}

fn pack_rgb(c: [u8; 3]) -> u32 {
    (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16)
}
