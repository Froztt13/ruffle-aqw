use crate::filters::{FilterVertex, Filters};
use crate::layouts::BindLayouts;
use crate::pipelines::VERTEX_BUFFERS_DESCRIPTION_POS_UV;
use crate::shaders::Shaders;
use crate::{
    BitmapSamplers, Pipelines, PosColorVertex, PosUvVertex, PosVertex, create_buffer_with_data,
};
use fnv::FnvHashMap;
use std::fmt::Debug;
use std::hash::{Hash as _, Hasher as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::Backend;

pub struct Descriptors {
    pub wgpu_instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub limits: wgpu::Limits,
    pub backend: Backend,
    /// Turu: whether draws can start at a vertex offset (`base_vertex`). OpenGL ES 3.0 and 3.1
    /// lack `glDrawElementsInstancedBaseVertex`; the shape arena's shared buffers need it.
    pub base_vertex: bool,
    pub queue: wgpu::Queue,
    pub bitmap_samplers: BitmapSamplers,
    pub bind_layouts: BindLayouts,
    pub quad: Quad,
    copy_pipeline: Mutex<FnvHashMap<(u32, wgpu::TextureFormat), wgpu::RenderPipeline>>,
    pub shaders: Shaders,
    /// AQW build: one cell per combination, built outside the map lock, so a combination
    /// being built (e.g. by `warm_up`) doesn't block the others.
    pipelines: Mutex<FnvHashMap<(u32, wgpu::TextureFormat), Arc<OnceLock<Arc<Pipelines>>>>>,
    pub filters: Filters,
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
    warm_up_started: AtomicBool,
}

impl Debug for Descriptors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Descriptors")
    }
}

/// Turu: PCI/Khronos vendor ID for Imagination Technologies (PowerVR).
const VENDOR_IMGTEC: u32 = 0x1010;

/// Turu: whether the adapter is a PowerVR GPU running on the OpenGL / OpenGL ES backend.
fn is_powervr_gl(info: &wgpu::AdapterInfo) -> bool {
    info.backend == Backend::Gl
        && (info.vendor == VENDOR_IMGTEC
            || info
                .name
                .as_bytes()
                .windows(b"powervr".len())
                .any(|w| w.eq_ignore_ascii_case(b"powervr")))
}

/// Turu: decides whether draws can use `base_vertex` offsets.
///
/// PowerVR OpenGL ES 3.2 drivers (such as Rogue GE8320) misdraw with
/// `glDrawElementsInstancedBaseVertex`, so `base_vertex` defaults off there unless
/// `RUFFLE_BASE_VERTEX=1` overrides it; `RUFFLE_NO_BASE_VERTEX` always disables it.
fn resolve_base_vertex(
    info: &wgpu::AdapterInfo,
    downlevel: wgpu::DownlevelFlags,
    force_on: bool,
    force_off: bool,
) -> bool {
    if force_off || !downlevel.contains(wgpu::DownlevelFlags::BASE_VERTEX) {
        return false;
    }
    if is_powervr_gl(info) { force_on } else { true }
}

/// Turu: formats the PowerVR OpenGL quirk suffix for [`device_summary`], or `None` on other
/// adapters so `Client log` / `DiagnosticReport` captures the active quirk state.
fn powervr_gl_quirk_note(
    info: &wgpu::AdapterInfo,
    base_vertex: bool,
    gl_levers_env: Option<&str>,
) -> Option<String> {
    if !is_powervr_gl(info) {
        return None;
    }
    Some(format!(
        "; PowerVR OpenGL quirk: base_vertex {}, RUFFLE_GL_LEVERS={}",
        if base_vertex { "on (override)" } else { "off" },
        gl_levers_env.unwrap_or("none (PowerVR default)"),
    ))
}

/// Turu: the API version, the downlevel flags and the limits the renderer depends on, for logs
/// and bug reports (a driver that misdraws says nothing, so a report has to say what it was).
pub fn device_summary(adapter: &wgpu::Adapter, limits: &wgpu::Limits, base_vertex: bool) -> String {
    let info = adapter.get_info();
    let downlevel = adapter.get_downlevel_capabilities();
    let quirk = powervr_gl_quirk_note(
        &info,
        base_vertex,
        std::env::var("RUFFLE_GL_LEVERS").ok().as_deref(),
    )
    .unwrap_or_default();
    format!(
        "Device: {:?} {} ({}); base_vertex draws: {base_vertex}; downlevel {:?}; limits: uniform binding {} B ({} transforms per draw), texture 2D {}, color attachments {}{quirk}",
        info.backend,
        info.driver_info,
        info.name,
        downlevel.flags,
        limits.max_uniform_buffer_binding_size,
        crate::dynamic_transforms::transforms_per_draw(limits),
        limits.max_texture_dimension_2d,
        limits.max_color_attachments,
    )
}

impl Descriptors {
    /// Turu: [`device_summary`] of this device.
    pub fn device_summary(&self) -> String {
        device_summary(&self.adapter, &self.limits, self.base_vertex)
    }

    pub fn new(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        Self::new_with_pipeline_cache(instance, adapter, device, queue, None)
    }

    /// Creates [`Descriptors`] and, when `cache_dir` is provided and the adapter supports
    /// `wgpu::Features::PIPELINE_CACHE` (Vulkan), loads a driver-keyed disk pipeline cache.
    pub fn new_with_pipeline_cache(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        cache_dir: Option<&Path>,
    ) -> Self {
        let limits = device.limits();
        let bind_layouts = BindLayouts::new(&device);
        let bitmap_samplers = BitmapSamplers::new(&device);
        let shaders = Shaders::new(&device);
        let quad = Quad::new(&device);
        let filters = Filters::new(&device);
        let info = adapter.get_info();
        let backend = info.backend;
        let (pipeline_cache, pipeline_cache_path) =
            load_disk_pipeline_cache(&device, &info, cache_dir);
        // Turu: `RUFFLE_NO_BASE_VERTEX=1` forces the per-shape-slice path; on PowerVR OpenGL ES
        // `base_vertex` defaults off unless `RUFFLE_BASE_VERTEX=1` overrides it.
        let force_off = std::env::var_os("RUFFLE_NO_BASE_VERTEX").is_some();
        let force_on = std::env::var("RUFFLE_BASE_VERTEX").is_ok_and(|v| !v.is_empty() && v != "0");
        let base_vertex = resolve_base_vertex(
            &info,
            adapter.get_downlevel_capabilities().flags,
            force_on,
            force_off,
        );
        // Turu: what the device is, in one line (on `ruffle_aqw_perf`, which the Android app's
        // log filter lets through at info; this crate's own target it holds at warn).
        tracing::info!(
            target: "ruffle_aqw_perf",
            "{}",
            device_summary(&adapter, &limits, base_vertex)
        );

        Self {
            wgpu_instance: instance,
            adapter,
            device,
            limits,
            backend,
            base_vertex,
            queue,
            bitmap_samplers,
            bind_layouts,
            quad,
            copy_pipeline: Default::default(),
            shaders,
            pipelines: Default::default(),
            filters,
            pipeline_cache,
            pipeline_cache_path,
            warm_up_started: AtomicBool::new(false),
        }
    }

    /// Persists compiled Vulkan pipeline cache bytes to disk if a cache directory was configured.
    pub fn save_pipeline_cache(&self) {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return;
        };
        let Some(bytes) = cache.get_data() else {
            return;
        };
        const MAX_CACHE_BYTES: usize = 32 * 1024 * 1024;
        if bytes.is_empty() || bytes.len() > MAX_CACHE_BYTES {
            return;
        }
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("bin.tmp");
        if std::fs::write(&tmp, &bytes).is_ok() {
            if std::fs::rename(&tmp, path).is_ok() {
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "Saved {} KB of compiled pipelines to {}",
                    bytes.len() / 1024,
                    path.display()
                );
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    /// AQW build: on DirectX 12, creating a render pipeline compiles its shaders (with the
    /// slow FXC compiler), and Ruffle creates ~90 of them the first time it draws with a new
    /// MSAA sample count, plus filter pipelines on first use: multi-second freezes when
    /// entering a room or seeing an effect for the first time (2.8 s entering Yulgar on a
    /// Ryzen 9). Builds them all on background threads at startup, while AQW is loading.
    /// Vulkan doesn't need this (no freezes there), so it does nothing on other backends.
    ///
    /// Turu: OpenGL too (docs/GL_RENDERER_PROPOSAL.md in Turu, G5a): a pipeline's first use
    /// translates its shaders to GLSL and has the driver compile and link them. A GL program
    /// depends only on the shaders and their bindings (the backend's program cache is keyed by
    /// those), not on the sample count or the target's format, so one sample count and one
    /// format build every program; the pipelines made later for the others find them cached.
    /// On one thread: every compile holds the GL context's lock, so more threads only take
    /// turns. `RUFFLE_GL_WARM_UP=0` turns it off.
    pub fn warm_up(self: &Arc<Self>, target_format: wgpu::TextureFormat) {
        let gl = self.backend == Backend::Gl
            && std::env::var("RUFFLE_GL_WARM_UP").map_or(true, |v| v != "0");
        if (self.backend != Backend::Dx12 && !gl)
            || self.warm_up_started.swap(true, Ordering::SeqCst)
        {
            return;
        }
        let mut formats = vec![target_format];
        if !gl && !formats.contains(&wgpu::TextureFormat::Rgba8Unorm) {
            formats.push(wgpu::TextureFormat::Rgba8Unorm);
        }
        // AQW's quality: High = 4x, Medium = 2x, Low = 1x (offscreen layers too).
        let mut sample_counts: Vec<u32> = if gl {
            vec![1]
        } else {
            [4, 2, 1]
                .into_iter()
                .map(|count| {
                    crate::utils::supported_sample_count(&self.adapter, count, target_format)
                })
                .collect()
        };
        sample_counts.dedup();
        let started = std::time::Instant::now();
        let mut jobs: Vec<Box<dyn FnOnce(&Descriptors) + Send>> = Vec::new();
        for &format in &formats {
            for &count in &sample_counts {
                jobs.push(Box::new(move |d: &Descriptors| {
                    let pipelines = d.pipelines(count, format);
                    // The blends read from an atlas page have pipelines of their own, each
                    // made on first use otherwise: on an Intel UHD 620 that froze the
                    // picture for 50 to 120 ms per blend mode in the middle of play (571 ms
                    // once). After the others, the modes AQW draws most first.
                    if crate::surface::commands::page_blends_enabled() {
                        use crate::blend::ComplexBlend;
                        for blend in [
                            ComplexBlend::Overlay,
                            ComplexBlend::Multiply,
                            ComplexBlend::HardLight,
                            ComplexBlend::Lighten,
                            ComplexBlend::Darken,
                            ComplexBlend::Difference,
                            ComplexBlend::Invert,
                        ] {
                            pipelines.complex_blend_page(d, blend);
                        }
                    }
                }));
            }
            jobs.push(Box::new(move |d: &Descriptors| {
                d.copy_pipeline(format, 1);
            }));
        }
        jobs.push(Box::new(|d: &Descriptors| d.filters.warm_up(d, 1)));
        if gl {
            let descriptors = self.clone();
            let _ = std::thread::Builder::new()
                .name("gl warm-up".into())
                .spawn(move || {
                    crate::perf_counters::timers::untimed_thread();
                    for job in jobs {
                        job(&descriptors);
                    }
                    tracing::info!(
                        target: "ruffle_aqw_perf",
                        "OpenGL pipelines ready after {:.1} s",
                        started.elapsed().as_secs_f64()
                    );
                });
            return;
        }
        let remaining = Arc::new(std::sync::atomic::AtomicUsize::new(jobs.len()));
        for (index, job) in jobs.into_iter().enumerate() {
            let descriptors = self.clone();
            let remaining = remaining.clone();
            let _ = std::thread::Builder::new()
                .name(format!("dx12 warm-up {index}"))
                .spawn(move || {
                    crate::perf_counters::timers::untimed_thread();
                    job(&descriptors);
                    if remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                        tracing::info!(
                            target: "ruffle_aqw_perf",
                            "DirectX 12 pipelines ready after {:.1} s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                });
        }
    }

    pub fn copy_pipeline(
        &self,
        format: wgpu::TextureFormat,
        msaa_sample_count: u32,
    ) -> wgpu::RenderPipeline {
        let mut pipelines = self
            .copy_pipeline
            .lock()
            .expect("Pipelines should not be already locked");
        pipelines
            .entry((msaa_sample_count, format))
            .or_insert_with(|| {
                let _timer = crate::perf_counters::timers::Scoped::new(
                    crate::perf_counters::timers::PIPELINE,
                );
                let copy_texture_pipeline_layout =
                    &self
                        .device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: create_debug_label!("Copy pipeline layout").as_deref(),
                            bind_group_layouts: &[
                                Some(&self.bind_layouts.globals),
                                None,
                                Some(&self.bind_layouts.bitmap),
                            ],
                            immediate_size: 0,
                        });
                self.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: create_debug_label!("Copy pipeline").as_deref(),
                        layout: Some(copy_texture_pipeline_layout),
                        vertex: wgpu::VertexState {
                            module: &self.shaders.copy_shader,
                            entry_point: Some("main_vertex"),
                            buffers: &VERTEX_BUFFERS_DESCRIPTION_POS_UV,
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &self.shaders.copy_shader,
                            entry_point: Some("main_fragment"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                // All of our blending has been done by now, so we want
                                // to overwrite the target pixels without any blending
                                blend: Some(wgpu::BlendState::REPLACE),
                                write_mask: Default::default(),
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            strip_index_format: None,
                            front_face: wgpu::FrontFace::Ccw,
                            cull_mode: None,
                            polygon_mode: wgpu::PolygonMode::default(),
                            unclipped_depth: false,
                            conservative: false,
                        },
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState {
                            count: msaa_sample_count,
                            mask: !0,
                            alpha_to_coverage_enabled: false,
                        },
                        multiview_mask: None,
                        cache: self.pipeline_cache.as_ref(),
                    })
            })
            .clone()
    }

    pub fn pipelines(&self, msaa_sample_count: u32, format: wgpu::TextureFormat) -> Arc<Pipelines> {
        let cell = self
            .pipelines
            .lock()
            .expect("Pipelines should not be already locked")
            .entry((msaa_sample_count, format))
            .or_default()
            .clone();
        cell.get_or_init(|| {
            let _timer =
                crate::perf_counters::timers::Scoped::new(crate::perf_counters::timers::PIPELINE);
            Arc::new(Pipelines::new(
                &self.device,
                &self.shaders,
                format,
                msaa_sample_count,
                &self.bind_layouts,
                self.pipeline_cache.as_ref(),
            ))
        })
        .clone()
    }
}

fn load_disk_pipeline_cache(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    cache_dir: Option<&Path>,
) -> (Option<wgpu::PipelineCache>, Option<PathBuf>) {
    let Some(dir) = cache_dir else {
        return (None, None);
    };
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return (None, None);
    }

    let mut hasher = fnv::FnvHasher::default();
    info.vendor.hash(&mut hasher);
    info.device.hash(&mut hasher);
    info.name.hash(&mut hasher);
    info.driver.hash(&mut hasher);
    info.driver_info.hash(&mut hasher);
    (info.backend as u8).hash(&mut hasher);
    let key = hasher.finish();
    let path = dir.join(format!("wgpu_pipeline_cache_{key:016x}.bin"));

    const MAX_CACHE_BYTES: u64 = 32 * 1024 * 1024;
    let initial_data = std::fs::metadata(&path)
        .ok()
        .filter(|m| m.is_file() && m.len() > 0 && m.len() <= MAX_CACHE_BYTES)
        .and_then(|_| std::fs::read(&path).ok());

    if let Some(ref bytes) = initial_data {
        tracing::info!(
            target: "ruffle_aqw_perf",
            "Loaded {} KB of cached pipelines from {}",
            bytes.len() / 1024,
            path.display()
        );
    }

    // SAFETY: `data` comes strictly from a previous `PipelineCache::get_data()` call for this
    // adapter/driver key, and `fallback: true` guarantees safe fallback on driver mismatch.
    let cache = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("ruffle_wgpu_pipeline_cache"),
            data: initial_data.as_deref(),
            fallback: true,
        })
    };
    (Some(cache), Some(path))
}

pub struct Quad {
    pub vertices_pos: wgpu::Buffer,
    pub vertices_pos_uv: wgpu::Buffer,
    pub vertices_pos_color: wgpu::Buffer,
    pub filter_vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    pub indices_line: wgpu::Buffer,
    pub indices_line_rect: wgpu::Buffer,
}

impl Quad {
    pub fn new(device: &wgpu::Device) -> Self {
        let vertices_pos = [
            PosVertex {
                position: [0.0, 0.0],
            },
            PosVertex {
                position: [1.0, 0.0],
            },
            PosVertex {
                position: [1.0, 1.0],
            },
            PosVertex {
                position: [0.0, 1.0],
            },
        ];
        let vertices_pos_uv = [
            PosUvVertex {
                position: [0.0, 0.0],
                uv: [0.0, 0.0, 1.0],
            },
            PosUvVertex {
                position: [1.0, 0.0],
                uv: [1.0, 0.0, 1.0],
            },
            PosUvVertex {
                position: [1.0, 1.0],
                uv: [1.0, 1.0, 1.0],
            },
            PosUvVertex {
                position: [0.0, 1.0],
                uv: [0.0, 1.0, 1.0],
            },
        ];
        let vertices_pos_color = [
            PosColorVertex {
                position: [0.0, 0.0],
                color: [255, 255, 255, 255],
            },
            PosColorVertex {
                position: [1.0, 0.0],
                color: [255, 255, 255, 255],
            },
            PosColorVertex {
                position: [1.0, 1.0],
                color: [255, 255, 255, 255],
            },
            PosColorVertex {
                position: [0.0, 1.0],
                color: [255, 255, 255, 255],
            },
        ];
        let filter_vertices = [
            FilterVertex {
                position: [0.0, 0.0],
                uv: [0.0, 0.0],
            },
            FilterVertex {
                position: [1.0, 0.0],
                uv: [1.0, 0.0],
            },
            FilterVertex {
                position: [1.0, 1.0],
                uv: [1.0, 1.0],
            },
            FilterVertex {
                position: [0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let indices_line: [u32; 2] = [0, 1];
        let indices_line_rect: [u32; 5] = [0, 1, 2, 3, 0];

        let vbo_pos = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&vertices_pos),
            wgpu::BufferUsages::VERTEX,
            create_debug_label!("Quad vbo (pos)"),
        );

        let vbo_pos_uv = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&vertices_pos_uv),
            wgpu::BufferUsages::VERTEX,
            create_debug_label!("Quad vbo (pos & uv)"),
        );

        let vbo_pos_color = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&vertices_pos_color),
            wgpu::BufferUsages::VERTEX,
            create_debug_label!("Quad vbo (pos & color)"),
        );

        let vbo_filter = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&filter_vertices),
            wgpu::BufferUsages::VERTEX,
            create_debug_label!("Quad vbo (filter)"),
        );

        let ibo = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
            create_debug_label!("Quad ibo"),
        );
        let ibo_line = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&indices_line),
            wgpu::BufferUsages::INDEX,
            create_debug_label!("Line ibo"),
        );
        let ibo_line_rect = create_buffer_with_data(
            device,
            bytemuck::cast_slice(&indices_line_rect),
            wgpu::BufferUsages::INDEX,
            create_debug_label!("Line rect ibo"),
        );

        Self {
            vertices_pos: vbo_pos,
            vertices_pos_uv: vbo_pos_uv,
            vertices_pos_color: vbo_pos_color,
            filter_vertices: vbo_filter,
            indices: ibo,
            indices_line: ibo_line,
            indices_line_rect: ibo_line_rect,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter_info(backend: Backend, vendor: u32, name: &str) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.to_owned(),
            vendor,
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, backend)
        }
    }

    #[test]
    fn resolve_base_vertex_disables_by_default_on_powervr_gl() {
        let pvr_gl = adapter_info(Backend::Gl, VENDOR_IMGTEC, "PowerVR Rogue GE8320");
        let pvr_gl_name_only = adapter_info(Backend::Gl, 0, "PowerVR Rogue GE8320");
        let with_bv = wgpu::DownlevelFlags::BASE_VERTEX;
        let without_bv = wgpu::DownlevelFlags::empty();

        assert!(!resolve_base_vertex(&pvr_gl, with_bv, false, false));
        assert!(!resolve_base_vertex(
            &pvr_gl_name_only,
            with_bv,
            false,
            false
        ));
        assert!(resolve_base_vertex(&pvr_gl, with_bv, true, false));
        assert!(!resolve_base_vertex(&pvr_gl, with_bv, true, true));
        assert!(!resolve_base_vertex(&pvr_gl, without_bv, true, false));
    }

    #[test]
    fn resolve_base_vertex_leaves_powervr_vulkan_and_other_gl_unaffected() {
        let pvr_vk = adapter_info(Backend::Vulkan, VENDOR_IMGTEC, "PowerVR Rogue GE8320");
        let adreno_gl = adapter_info(Backend::Gl, 0x5143, "Adreno (TM) 619");
        let with_bv = wgpu::DownlevelFlags::BASE_VERTEX;
        let without_bv = wgpu::DownlevelFlags::empty();

        assert!(resolve_base_vertex(&pvr_vk, with_bv, false, false));
        assert!(!resolve_base_vertex(&pvr_vk, with_bv, false, true));

        // Non-PowerVR GLES 3.2 (has BASE_VERTEX) vs GLES 3.0 (lacks BASE_VERTEX).
        assert!(resolve_base_vertex(&adreno_gl, with_bv, false, false));
        assert!(!resolve_base_vertex(&adreno_gl, with_bv, false, true));
        assert!(!resolve_base_vertex(&adreno_gl, without_bv, false, false));
    }

    #[test]
    fn powervr_gl_quirk_note_formats_powervr_gl_and_skips_other_adapters() {
        let pvr_gl = adapter_info(Backend::Gl, VENDOR_IMGTEC, "PowerVR Rogue GE8320");
        let pvr_vk = adapter_info(Backend::Vulkan, VENDOR_IMGTEC, "PowerVR Rogue GE8320");
        let adreno_gl = adapter_info(Backend::Gl, 0x5143, "Adreno (TM) 619");

        assert_eq!(
            powervr_gl_quirk_note(&pvr_gl, false, None).as_deref(),
            Some(
                "; PowerVR OpenGL quirk: base_vertex off, RUFFLE_GL_LEVERS=none (PowerVR default)"
            )
        );
        assert_eq!(
            powervr_gl_quirk_note(&pvr_gl, true, Some("fbo,state")).as_deref(),
            Some("; PowerVR OpenGL quirk: base_vertex on (override), RUFFLE_GL_LEVERS=fbo,state")
        );
        assert_eq!(powervr_gl_quirk_note(&pvr_vk, true, None), None);
        assert_eq!(powervr_gl_quirk_note(&adreno_gl, true, None), None);
    }
}
