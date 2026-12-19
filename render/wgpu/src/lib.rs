// Remove this when we decide on how to handle multithreaded rendering (especially on wasm)
#![allow(clippy::arc_with_non_send_sync)]

use crate::backend::ActiveFrame;
use crate::bitmaps::BitmapSamplers;
use crate::buffer_pool::{BufferPool, PoolEntry};
use crate::mesh::BitmapBinds;
use crate::pipelines::Pipelines;
use crate::target::{RenderTarget, SwapChainTarget};
use crate::utils::{
    BufferDimensions, capture_image, create_buffer_with_data, format_list, get_backend_names,
};
use bytemuck::{Pod, Zeroable};
use descriptors::Descriptors;
use enum_map::Enum;
use ruffle_render::backend::RawTexture;
use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl, PixelRegion, SyncHandle};
use ruffle_render::shape_utils::GradientType;
use ruffle_render::tessellator::{Gradient as TessGradient, Vertex as TessVertex};
use std::any::Any;
use std::cell::{Cell, OnceCell};
use std::sync::Arc;
use swf::GradientSpread;
pub use wgpu;
pub use wgpu_profiler;

type Error = Box<dyn std::error::Error>;

#[macro_use]
pub mod utils;
mod arena;
/// Turu: the GPU's time per frame, for the perf log ([`gpu_timing::take`]).
pub mod gpu_timing;
pub mod layer_cache;
pub mod present;
pub mod render_thread;
pub mod segments;
pub mod shape_uploads;

mod bitmaps;
mod context3d;
mod globals;
mod pipelines;
mod pixel_bender;
pub mod target;

pub mod backend;
mod blend;
mod buffer_builder;
mod buffer_pool;
mod cache_batch;
#[cfg(feature = "clap")]
pub mod clap;
pub mod descriptors;
mod dynamic_transforms;
mod filters;
mod layouts;
mod mesh;
mod packing;
mod shaders;
mod surface;

impl BitmapHandleImpl for Texture {}

pub fn as_texture(handle: &BitmapHandle) -> &Texture {
    <dyn Any>::downcast_ref(&*handle.0).unwrap()
}

pub fn raw_texture_as_texture(handle: &dyn RawTexture) -> &wgpu::Texture {
    <dyn Any>::downcast_ref(handle).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Enum)]
pub enum MaskState {
    NoMask,
    DrawMaskStencil,
    DrawMaskedContent,
    ClearMaskStencil,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Transforms {
    world_matrix: [[f32; 4]; 4],
    mult_color: [f32; 4],
    add_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PosVertex {
    position: [f32; 2],
}

impl From<TessVertex> for PosVertex {
    fn from(vertex: TessVertex) -> Self {
        Self {
            position: [vertex.x, vertex.y],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PosUvVertex {
    position: [f32; 2],
    uv: [f32; 3],
}

impl PosUvVertex {
    pub fn new(x: f32, y: f32, u: f32, v: f32, t: f32) -> Self {
        let position = [x, y];
        let uv = [u, v, t];
        Self { position, uv }
    }

    pub fn from_tessellator(vertex: TessVertex, texture_matrix: &[[f32; 3]; 3]) -> Self {
        let position = [vertex.x, vertex.y];
        let mut uv = Self::transform_uv(texture_matrix, vertex.x, vertex.y);
        // AQW build: gradient and bitmap fills are white; their alpha is the coverage of a
        // Flash-style soft edge (1 everywhere else), passed in `uv.z`.
        uv[2] = f32::from(vertex.color.a) / 255.0;
        Self { position, uv }
    }

    fn transform_uv(matrix: &[[f32; 3]; 3], x: f32, y: f32) -> [f32; 3] {
        [
            matrix[0][0] * x + matrix[1][0] * y + matrix[2][0],
            matrix[0][1] * x + matrix[1][1] * y + matrix[2][1],
            1.0,
        ]
    }
}

/// AQW build: the color is 8-bit RGBA (`Unorm8x4`; the shader still reads 0..1 floats), as
/// SWF colors and Flash-style edge coverage are 8-bit anyway: 12 bytes a vertex instead of
/// 24, for most of AQW's shape geometry (solid fills).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PosColorVertex {
    position: [f32; 2],
    color: [u8; 4],
}

impl From<TessVertex> for PosColorVertex {
    fn from(vertex: TessVertex) -> Self {
        Self {
            position: [vertex.x, vertex.y],
            color: [
                vertex.color.r,
                vertex.color.g,
                vertex.color.b,
                vertex.color.a,
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GradientUniforms {
    focal_point: f32,
    interpolation: i32,
    shape: i32,
    repeat: i32,
}

impl From<TessGradient> for GradientUniforms {
    fn from(gradient: TessGradient) -> Self {
        Self {
            focal_point: gradient.focal_point.to_f32().clamp(-0.98, 0.98),
            interpolation: (gradient.interpolation == swf::GradientInterpolation::LinearRgb) as i32,
            shape: match gradient.gradient_type {
                GradientType::Linear => 1,
                GradientType::Radial => 2,
                GradientType::Focal => 3,
            },
            repeat: match gradient.repeat_mode {
                GradientSpread::Pad => 1,
                GradientSpread::Reflect => 2,
                GradientSpread::Repeat => 3,
            },
        }
    }
}

#[derive(Debug)]
pub enum QueueSyncHandle {
    AlreadyCopied {
        index: Option<wgpu::SubmissionIndex>,
        buffer: PoolEntry<wgpu::Buffer, BufferDimensions>,
        copy_dimensions: BufferDimensions,
        descriptors: Arc<Descriptors>,
    },
    NotCopied {
        handle: BitmapHandle,
        copy_area: PixelRegion,
        descriptors: Arc<Descriptors>,
        pool: Arc<BufferPool<wgpu::Buffer, BufferDimensions>>,
    },
}

impl SyncHandle for QueueSyncHandle {}

impl QueueSyncHandle {
    pub fn capture<R, F: FnOnce(&[u8], u32) -> R>(
        self,
        with_rgba: F,
        frame: &mut ActiveFrame,
    ) -> R {
        match self {
            QueueSyncHandle::AlreadyCopied {
                index,
                buffer,
                copy_dimensions,
                descriptors,
            } => capture_image(
                &descriptors.device,
                &buffer,
                &copy_dimensions,
                index,
                with_rgba,
            ),
            QueueSyncHandle::NotCopied {
                handle,
                copy_area,
                descriptors,
                pool,
            } => {
                let texture = as_texture(&handle);

                let buffer_dimensions = BufferDimensions::new(
                    copy_area.width() as usize,
                    copy_area.height() as usize,
                    texture.texture.format(),
                );

                let buffer = pool.take(&descriptors, buffer_dimensions.clone());
                frame.command_encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: copy_area.x_min,
                            y: copy_area.y_min,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(buffer_dimensions.padded_bytes_per_row),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: copy_area.width(),
                        height: copy_area.height(),
                        depth_or_array_layers: 1,
                    },
                );
                let index = frame.submit_direct(&descriptors);

                let image = capture_image(
                    &descriptors.device,
                    &buffer,
                    &buffer_dimensions,
                    Some(index),
                    with_rgba,
                );

                // After we've read pixels from a texture enough times, we'll store this buffer so that
                // future reads will be faster (it'll copy as part of the draw process instead)
                texture
                    .copy_count
                    .set(texture.copy_count.get().saturating_add(1));

                image
            }
        }
    }
}

/// AQW build: cacheAsBitmap textures freed in the last frames, for `create_empty_texture` to
/// reuse at the same size. A cached object that animates in size (glowing skill effects,
/// weapons, capes, with filters the size steps can't round) frees its texture and asks for a new
/// one whenever it changes size: 10-16 textures a frame in a crowded AQW room. Making a texture
/// costs ~1 ms each on Android's Vulkan (6-9 ms of a 50 ms frame on the emulator), next to nothing
/// on Metal; animations cycle through the same sizes, so most come back within a second. Each
/// renderer has its own (its device's textures).
#[derive(Debug, Default)]
pub(crate) struct TextureRecycler {
    inner: std::sync::Mutex<RecyclerInner>,
}

#[derive(Debug, Default)]
struct RecyclerInner {
    frame: u64,
    /// The frame each was freed in, and the texture.
    idle: Vec<(u64, wgpu::Texture)>,
}

impl TextureRecycler {
    fn put(&self, texture: wgpu::Texture) {
        if let Ok(mut inner) = self.inner.lock() {
            let frame = inner.frame;
            inner.idle.push((frame, texture));
        }
    }

    /// A freed texture of exactly this size, if there is one.
    pub(crate) fn take(&self, width: u32, height: u32) -> Option<wgpu::Texture> {
        let mut inner = self.inner.lock().ok()?;
        let i = inner
            .idle
            .iter()
            .rposition(|(_, t)| t.width() == width && t.height() == height)?;
        Some(inner.idle.swap_remove(i).1)
    }

    /// Frees the textures not reused within `max_idle_frames`, and the oldest beyond
    /// `max_bytes`.
    pub(crate) fn end_frame(&self, max_idle_frames: u64, max_bytes: u64) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let oldest = inner.frame.saturating_sub(max_idle_frames);
        inner.idle.retain(|(freed, _)| *freed >= oldest);
        let bytes = |t: &wgpu::Texture| u64::from(t.width()) * u64::from(t.height()) * 4;
        let mut total: u64 = inner.idle.iter().map(|(_, t)| bytes(t)).sum();
        if total > max_bytes {
            inner
                .idle
                .sort_by_key(|(freed, _)| std::cmp::Reverse(*freed));
            while total > max_bytes {
                let Some((_, t)) = inner.idle.pop() else {
                    break;
                };
                total -= bytes(&t);
            }
        }
        inner.frame += 1;
    }

    pub(crate) fn clear(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.idle.clear();
        }
    }
}

#[derive(Debug)]
pub struct Texture {
    /// AQW build: counted in the perf log until the bitmap is freed.
    _live: Option<perf_counters::LiveBitmap>,
    /// AQW build: where this texture goes when freed, for reuse (cacheAsBitmap textures only).
    recycle: Option<Arc<TextureRecycler>>,
    pub(crate) texture: wgpu::Texture,
    repeating_linear: OnceCell<BitmapBinds>,
    repeating_nearest: OnceCell<BitmapBinds>,
    clamped_linear: OnceCell<BitmapBinds>,
    clamped_nearest: OnceCell<BitmapBinds>,
    copy_count: Cell<u8>,
    /// AQW build: a process-wide id, never reused, and how many times the texture's contents
    /// were written in place (see `layer_cache`: together they say whether a picture drawn
    /// from this texture is still the same).
    pub(crate) id: u64,
    pub(crate) version: std::sync::atomic::AtomicU64,
}

impl Drop for Texture {
    fn drop(&mut self) {
        if let Some(recycler) = self.recycle.take() {
            recycler.put(self.texture.clone());
        }
    }
}

impl Texture {
    /// AQW build: the next texture id (see the `id` field).
    pub(crate) fn new_id() -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// AQW build: the texture's contents are about to change in place (an upload, a draw into
    /// it, a filter): pictures drawn from it are stale.
    pub(crate) fn written(&self) {
        self.version
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// AQW build: what identifies the texture's current contents.
    pub(crate) fn stamp(&self) -> (u64, u64) {
        (
            self.id,
            self.version.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    pub fn bind_group(
        &self,
        repeating: bool,
        smoothed: bool,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        handle: BitmapHandle,
        samplers: &BitmapSamplers,
    ) -> &BitmapBinds {
        let bind = match (repeating, smoothed) {
            (true, true) => &self.repeating_linear,
            (true, false) => &self.repeating_nearest,
            (false, true) => &self.clamped_linear,
            (false, false) => &self.clamped_nearest,
        };
        bind.get_or_init(|| {
            BitmapBinds::new(
                device,
                layout,
                samplers.get_sampler(repeating, smoothed),
                self.texture.create_view(&Default::default()),
                create_debug_label!("Bitmap {:?} bind group (smoothed: {})", handle.0, smoothed),
            )
        })
    }
}

/// AQW build: turns the shared layer atlas on or off at runtime (for A/B comparisons in the
/// same scene; `RUFFLE_NO_ATLAS` turns it off for good). See `surface::commands`.
pub fn set_atlas_enabled(enabled: bool) {
    ATLAS_ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// AQW build: turns batched cacheAsBitmap filters on or off at runtime (see `cache_batch`).
pub fn set_cache_batch_enabled(enabled: bool) {
    cache_batch::set_enabled(enabled);
}

pub fn cache_batch_enabled_now() -> bool {
    cache_batch::enabled()
}

pub fn atlas_enabled_now() -> bool {
    ATLAS_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) static ATLAS_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// AQW build: counts costly render operations so the desktop perf log can show what a
/// crowded scene spends its render passes on. Relaxed atomics; read and reset per log window.
pub mod perf_counters {
    use std::sync::atomic::{AtomicU32, Ordering};

    /// AQW build: running totals of time spent in a few expensive kinds of work (never reset),
    /// so the frontend can say what a slow frame spent its time on (`snapshot` before and
    /// after it). Times from several threads add up.
    pub mod timers {
        use std::sync::atomic::{AtomicU64, Ordering};

        pub const TEXTURE_CREATE: usize = 0;
        pub const UPLOAD: usize = 1;
        /// Finishing the frame's command buffers (waits for parallel encoding).
        pub const FINISH: usize = 2;
        pub const SUBMIT: usize = 3;
        pub const GPU_WAIT: usize = 4;
        /// Creating render pipelines (compiles shaders on DirectX 12).
        pub const PIPELINE: usize = 5;
        /// Tessellating and uploading new shapes (`register_shape*`), wherever it happens.
        pub const SHAPES: usize = 6;
        /// Recording the frame's cacheAsBitmap redraws and their filters.
        pub const CACHE_DRAWS: usize = 7;
        /// Recording the frame's main commands (the stage).
        pub const MAIN_DRAW: usize = 8;
        /// Parts of `SHAPES` in a batch (`register_shapes*`): tessellating on all cores, then
        /// uploading the meshes on this thread.
        pub const SHAPE_TESSELLATE: usize = 9;
        pub const SHAPE_UPLOAD: usize = 10;
        /// Waiting for the present thread to submit the previous frame (see `crate::present`).
        pub const PRESENT_WAIT: usize = 11;
        /// `FINISH`, `SUBMIT` and `GPU_WAIT` of the frames submitted from the present thread
        /// (see `crate::present`): that runs alongside this thread's work, so it's kept apart.
        pub const PRESENT_FINISH: usize = 12;
        pub const PRESENT_SUBMIT: usize = 13;
        pub const PRESENT_GPU_WAIT: usize = 14;
        /// Part of `MAIN_DRAW` and `CACHE_DRAWS`: the layer cache's keys and lookups (see
        /// `crate::layer_cache`). Added in nanoseconds (`add_nanos`): it's timed once per
        /// command list with blend layers, many of them small.
        pub const LAYER_KEYS: usize = 15;
        /// With the render thread (see `crate::render_thread`): the calling thread's waits
        /// for the picture being recorded, and the render thread's time for its pictures
        /// (without its own wait for the present thread), which runs alongside.
        pub const RENDER_WAIT: usize = 16;
        pub const RENDER_THREAD: usize = 17;
        /// The part of `PRESENT_WAIT` that was the render thread's (the rest is the calling
        /// thread's own).
        pub const RENDER_PRESENT_WAIT: usize = 18;
        pub const LEN: usize = 19;
        pub const NAMES: [&str; LEN] = [
            "texture_create",
            "upload",
            "finish_encoding",
            "submit",
            "gpu_wait",
            "pipeline_create",
            "shape_prepare",
            "cache_draws",
            "main_draw",
            "of which tessellate",
            "of which shape_upload",
            "present_wait",
            "present: finish_encoding",
            "present: submit",
            "present: gpu_wait",
            "of which layer_keys",
            "render_wait",
            "render thread: pictures",
            "render thread: present_wait",
        ];

        static MICROS: [AtomicU64; LEN] = [const { AtomicU64::new(0) }; LEN];
        /// What `add_nanos` adds (folded into microseconds by `snapshot`).
        static NANOS: [AtomicU64; LEN] = [const { AtomicU64::new(0) }; LEN];

        #[inline]
        pub fn time<R>(timer: usize, f: impl FnOnce() -> R) -> R {
            let start = std::time::Instant::now();
            let result = f();
            MICROS[timer].fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
            result
        }

        pub fn add_micros(timer: usize, micros: u64) {
            MICROS[timer].fetch_add(micros, Ordering::Relaxed);
        }

        /// For work timed in many short pieces: whole microseconds per piece would undercount.
        pub fn add_nanos(timer: usize, nanos: u64) {
            NANOS[timer].fetch_add(nanos, Ordering::Relaxed);
        }

        pub fn snapshot() -> [u64; LEN] {
            std::array::from_fn(|i| {
                MICROS[i].load(Ordering::Relaxed) + NANOS[i].load(Ordering::Relaxed) / 1000
            })
        }

        /// Adds the time until it's dropped.
        pub struct Scoped(usize, std::time::Instant);

        impl Scoped {
            pub fn new(timer: usize) -> Self {
                Self(timer, std::time::Instant::now())
            }
        }

        impl Drop for Scoped {
            fn drop(&mut self) {
                if UNTIMED.get() {
                    return;
                }
                MICROS[self.0].fetch_add(self.1.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }

        thread_local! {
            static UNTIMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        /// The calling thread's `Scoped` timers are not counted from here on: for work that
        /// no picture waits for (the DirectX 12 warm-up threads), so that a slow frame's line
        /// doesn't name pipelines being made in the background as what held it up.
        pub fn untimed_thread() {
            UNTIMED.set(true);
        }
    }

    pub const RENDER_PASS: usize = 0;
    pub const BLEND_LAYER: usize = 1;
    pub const BLEND_TRIVIAL: usize = 2;
    pub const FILTER_GLOW: usize = 3;
    pub const FILTER_BLUR: usize = 4;
    pub const FILTER_SHADOW: usize = 5;
    pub const FILTER_OTHER: usize = 6;
    pub const OFFSCREEN: usize = 7;
    pub const MULTIPLY_FAST: usize = 8;
    pub const ALPHA_ERASE_SKIPPED: usize = 9;
    pub const PASS_MERGED: usize = 10;
    /// Followed by one counter per `ComplexBlend`, in declaration order.
    pub const COMPLEX_BASE: usize = 11;
    pub const SEGMENTS: usize = 20;
    /// Milliseconds spent waiting for the GPU to catch up (see `ActiveFrame::submit_for_target`).
    pub const GPU_WAIT_MS: usize = 21;
    /// Multisample resolves (see `CommandTarget::set_lazy_resolve`).
    pub const RESOLVES: usize = 22;
    /// Blend layers sized to their content (see `surface::commands::layer_rect_and_exact_size`).
    pub const BOUNDED_LAYERS: usize = 23;
    /// Shapes tessellated in parallel batches / one at a time (incl. re-tessellation at a new
    /// scale), and the main thread's time spent registering shapes, in microseconds.
    pub const SHAPES_BATCHED: usize = 24;
    pub const SHAPES_SINGLE: usize = 25;
    pub const SHAPE_REGISTER_US: usize = 26;
    /// Shapes re-tessellated for a new scale (`register_shape_with_scale`).
    pub const SHAPES_RESCALED: usize = 27;
    /// Measurements for a shared layer atlas (see `surface::commands::AtlasSim`): blend
    /// layers whose content has no blends, alpha masks or Stage3D inside (`atlas_leaf`, of
    /// which complex blends like Overlay: `atlas_leaf_complex`), bounded layers with such
    /// content inside (`atlas_nested`), full-size layers (`atlas_full`), leaf layers too big
    /// for a page (`atlas_too_big`); the leaves' exact area and today's rounded layer area in
    /// thousands of pixels; and how many 1024x2048 pages they would fill.
    pub const ATLAS_LEAF: usize = 28;
    pub const ATLAS_LEAF_COMPLEX: usize = 29;
    pub const ATLAS_NESTED: usize = 30;
    pub const ATLAS_FULL: usize = 31;
    pub const ATLAS_TOO_BIG: usize = 32;
    pub const ATLAS_KPX: usize = 33;
    pub const LAYER_KPX: usize = 34;
    pub const ATLAS_PAGES: usize = 35;
    /// Textures taken from the layer pool / of those, newly created (no idle one of that
    /// size); the same for the cacheAsBitmap pool.
    pub const LAYER_POOL_TAKE: usize = 36;
    pub const LAYER_POOL_NEW: usize = 37;
    pub const CACHE_POOL_TAKE: usize = 38;
    pub const CACHE_POOL_NEW: usize = 39;
    /// What the frame's glow/blur/shadow filters look like, to design batching them: glows
    /// (and shadows) by quality (blur passes), inner/knockout ones, blur sizes (largest of x/y
    /// in px: <=8, <=24, more), and the cacheAsBitmap redraws (count, thousands of pixels).
    pub const GLOW_Q1: usize = 40;
    pub const GLOW_Q2: usize = 41;
    pub const GLOW_Q3: usize = 42;
    pub const GLOW_INNER_KNOCKOUT: usize = 43;
    pub const BLUR_SMALL: usize = 44;
    pub const BLUR_MID: usize = 45;
    pub const BLUR_BIG: usize = 46;
    pub const CAB_ENTRIES: usize = 47;
    pub const CAB_KPX: usize = 48;
    /// cacheAsBitmap redraws done in batches, and the batch pages drawn (see `cache_batch`).
    pub const CAB_BATCHED: usize = 49;
    pub const CAB_PAGES: usize = 50;
    /// Area of the atlas pages drawn (blend layers and batched filters) and of the slots used in
    /// them, in thousands of pixels: how tightly they're packed (see `crate::packing`).
    pub const PAGE_KPX: usize = 51;
    pub const SLOT_KPX: usize = 52;
    /// Leaf layers found in the layer cache / rendered (see `layer_cache`), and pages
    /// compacted.
    pub const ATLAS_HIT: usize = 53;
    pub const ATLAS_MISS: usize = 54;
    pub const LAYER_CACHE_COMPACTED: usize = 55;
    /// Cached layers compared with a fresh render (`RUFFLE_LAYER_CACHE_CHECK`), and how many
    /// differed beyond anti-aliasing rounding.
    pub const LAYER_CACHE_CHECKED: usize = 56;
    pub const LAYER_CACHE_MISMATCH: usize = 57;
    /// Draws made by the command renderer, and those of them that draw the same geometry as
    /// the draw before with nothing set in between and the next instance: what upstream
    /// Ruffle's draw merging would make one instanced draw of (see `CommandRenderer::draw_at`).
    /// A measurement, to see what that merging would be worth here.
    pub const DRAWS: usize = 58;
    pub const DRAWS_REPEAT: usize = 59;
    /// Textures made for bitmaps (`register_bitmap`) and for cacheAsBitmap pictures
    /// (`create_empty_texture`, made again when the object changes size), and cacheAsBitmap
    /// textures reused instead (see `TextureRecycler`).
    pub const BITMAP_NEW: usize = 60;
    pub const CAB_TEXTURE_NEW: usize = 61;
    pub const CAB_TEXTURE_REUSED: usize = 62;
    /// Turu (docs/GL_RENDERER_PROPOSAL.md in Turu, step 3, a measurement): the command
    /// renderer's draws by kind (a shape's solid-colour, gradient and bitmap fills; quads:
    /// bitmaps, layers, masks, rectangles, lines), the draws with nothing set since the draw
    /// before in their pass (only their geometry and transform differ: what batching on the
    /// CPU would join to the draw before), of which solid-colour, and those solid-colour
    /// draws' indices (the vertices such batching would transform on the CPU).
    pub const DRAWS_COLOR: usize = 63;
    pub const DRAWS_GRADIENT: usize = 64;
    pub const DRAWS_BITMAP_FILL: usize = 65;
    pub const DRAWS_QUAD: usize = 66;
    pub const DRAWS_SAME_STATE: usize = 67;
    pub const DRAWS_SAME_STATE_COLOR: usize = 68;
    pub const SAME_STATE_COLOR_INDICES: usize = 69;
    const LEN: usize = 70;
    pub const NAMES: [&str; LEN] = [
        "passes",
        "layer",
        "add/screen",
        "glow",
        "blur",
        "shadow",
        "filter_other",
        "offscreen",
        "multiply_fast",
        "alpha/erase_skipped",
        "merged_passes",
        "multiply_slow",
        "lighten",
        "darken",
        "difference",
        "invert",
        "alpha",
        "erase",
        "overlay",
        "hardlight",
        "segments",
        "gpu_wait_ms",
        "resolves",
        "bounded_layers",
        "shapes_batched",
        "shapes_single",
        "shape_register_us",
        "shapes_rescaled",
        "atlas_leaf",
        "atlas_leaf_complex",
        "atlas_nested",
        "atlas_full",
        "atlas_too_big",
        "atlas_kpx",
        "layer_kpx",
        "atlas_pages",
        "layer_pool_take",
        "layer_pool_new",
        "cache_pool_take",
        "cache_pool_new",
        "glow_q1",
        "glow_q2",
        "glow_q3",
        "glow_inner_knockout",
        "blur_small",
        "blur_mid",
        "blur_big",
        "cab_entries",
        "cab_kpx",
        "cab_batched",
        "cab_pages",
        "page_kpx",
        "slot_kpx",
        "atlas_hit",
        "atlas_miss",
        "layer_cache_compacted",
        "layer_cache_checked",
        "layer_cache_mismatch",
        "draws",
        "draws_repeat",
        "bitmap_new",
        "cab_texture_new",
        "cab_texture_reused",
        "draws_color",
        "draws_gradient",
        "draws_bitmap_fill",
        "draws_quad",
        "draws_same_state",
        "draws_same_state_color",
        "same_state_color_indices",
    ];

    static COUNTS: [AtomicU32; LEN] = [const { AtomicU32::new(0) }; LEN];

    /// Render passes recorded since startup (never reset), for segment cutting.
    static PASSES_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    #[inline]
    pub fn add(counter: usize, amount: u32) {
        COUNTS[counter].fetch_add(amount, Ordering::Relaxed);
    }

    pub fn inc(counter: usize) {
        COUNTS[counter].fetch_add(1, Ordering::Relaxed);
        if counter == RENDER_PASS {
            PASSES_TOTAL.fetch_add(1, Ordering::Relaxed);
        }
    }

    static LIVE_MESHES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    static LIVE_MESH_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    static LIVE_BITMAPS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    static LIVE_BITMAP_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    // Turu: the cacheAsBitmap share of the live bitmaps (`create_empty_texture`).
    static LIVE_CABS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    static LIVE_CAB_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

    /// Counts a live shape mesh (and its vertex/index buffer bytes) until dropped.
    #[derive(Debug)]
    pub struct LiveMesh(i64);

    impl LiveMesh {
        pub fn new(bytes: u64) -> Self {
            let bytes = bytes as i64;
            LIVE_MESHES.fetch_add(1, Ordering::Relaxed);
            LIVE_MESH_BYTES.fetch_add(bytes, Ordering::Relaxed);
            Self(bytes)
        }
    }

    impl Drop for LiveMesh {
        fn drop(&mut self) {
            LIVE_MESHES.fetch_sub(1, Ordering::Relaxed);
            LIVE_MESH_BYTES.fetch_sub(self.0, Ordering::Relaxed);
        }
    }

    /// Counts a live bitmap texture (and its approximate bytes) until dropped.
    #[derive(Debug)]
    pub struct LiveBitmap(i64, bool);

    impl LiveBitmap {
        pub fn new(texture: &wgpu::Texture) -> Self {
            let bytes = texture.width() as i64 * texture.height() as i64 * 4;
            LIVE_BITMAPS.fetch_add(1, Ordering::Relaxed);
            LIVE_BITMAP_BYTES.fetch_add(bytes, Ordering::Relaxed);
            Self(bytes, false)
        }

        /// Turu: a cacheAsBitmap texture, also counted in `live_cab`.
        pub fn new_cab(texture: &wgpu::Texture) -> Self {
            let mut live = Self::new(texture);
            LIVE_CABS.fetch_add(1, Ordering::Relaxed);
            LIVE_CAB_BYTES.fetch_add(live.0, Ordering::Relaxed);
            live.1 = true;
            live
        }
    }

    impl Drop for LiveBitmap {
        fn drop(&mut self) {
            LIVE_BITMAPS.fetch_sub(1, Ordering::Relaxed);
            LIVE_BITMAP_BYTES.fetch_sub(self.0, Ordering::Relaxed);
            if self.1 {
                LIVE_CABS.fetch_sub(1, Ordering::Relaxed);
                LIVE_CAB_BYTES.fetch_sub(self.0, Ordering::Relaxed);
            }
        }
    }

    /// Turu: (live cacheAsBitmap textures, their bytes).
    pub fn live_cab() -> (i64, i64) {
        (
            LIVE_CABS.load(Ordering::Relaxed),
            LIVE_CAB_BYTES.load(Ordering::Relaxed),
        )
    }

    /// (live meshes, mesh bytes, live bitmaps, bitmap bytes)
    pub fn live() -> (i64, i64, i64, i64) {
        (
            LIVE_MESHES.load(Ordering::Relaxed),
            LIVE_MESH_BYTES.load(Ordering::Relaxed),
            LIVE_BITMAPS.load(Ordering::Relaxed),
            LIVE_BITMAP_BYTES.load(Ordering::Relaxed),
        )
    }

    /// Draw commands recorded into render passes since startup (never reset), so segment
    /// cutting can follow the work and not just the pass count (atlas pages hold many draws).
    static DRAWS_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    pub fn add_draws(draws: usize) {
        DRAWS_TOTAL.fetch_add(draws as u64, Ordering::Relaxed);
    }

    pub fn total_draws() -> u64 {
        DRAWS_TOTAL.load(Ordering::Relaxed)
    }

    pub fn total_passes() -> u64 {
        PASSES_TOTAL.load(Ordering::Relaxed)
    }

    /// Counts an atlas page of `page` pixels holding `slots` (width, height).
    pub fn count_page(page: (u32, u32), slots: impl Iterator<Item = (u32, u32)>) {
        let kpx = |w: u32, h: u32| ((w as u64 * h as u64).div_ceil(1000)) as u32;
        add(PAGE_KPX, kpx(page.0, page.1));
        add(SLOT_KPX, slots.map(|(w, h)| kpx(w, h)).sum());
    }

    pub fn take() -> [u32; LEN] {
        std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
    }
}

/// AQW build: whether the error scope caught an out-of-memory error (the scope must have been
/// pushed with `ErrorFilter::OutOfMemory`).
/// On native wgpu the popped scope's future is ready immediately, so it's polled once right
/// here (not with an executor's `block_on`, which panics when called from inside another
/// executor, e.g. while a loader task runs).
pub(crate) fn aqw_out_of_memory(scope: wgpu::ErrorScopeGuard) -> bool {
    let out_of_memory = pop_scope(scope).is_some();
    if out_of_memory {
        gpu_oom::note();
    }
    out_of_memory
}

pub(crate) fn pop_scope(scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
    let future = std::pin::pin!(scope.pop());
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::future::Future::poll(future, &mut context) {
        std::task::Poll::Ready(error) => error,
        std::task::Poll::Pending => None,
    }
}

/// AQW build: runs `f` (which creates GPU resources) and reports whether the GPU ran out of
/// memory. Also catches the validation errors `f` itself then causes by using what failed (e.g.
/// creating a view of a texture that couldn't be allocated); a validation error without an
/// out-of-memory error is a bug and stays fatal.
pub(crate) fn catch_out_of_memory<R>(device: &wgpu::Device, f: impl FnOnce() -> R) -> (R, bool) {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let result = f();
    let out_of_memory = aqw_out_of_memory(memory);
    if let Some(error) = pop_scope(validation)
        && !out_of_memory
    {
        panic!("wgpu error: {error}");
    }
    (result, out_of_memory)
}

/// AQW build: after dropping textures to make room, waits until the GPU is done with them so
/// their memory is really released (including resources only kept alive by finished command
/// buffers waiting on wgpu's background drop thread).
pub(crate) fn release_gpu_memory(descriptors: &descriptors::Descriptors) {
    let _ = descriptors.device.poll(wgpu::PollType::wait_indefinitely());
    // Turu: not while this thread holds the GL context (`with_gl_context_held`): the drop
    // thread waits for the hold to end, so this would wait its 2 s for nothing. The drops
    // finish right after the hold.
    #[cfg(not(target_family = "wasm"))]
    {
        if !GL_HELD.with(std::cell::Cell::get) {
            wgpu_core::aqw_flush_encoder_drops();
        }
        // Turu (R3): drop excess pooled command encoders (Vulkan VkCommandPool / D3D12
        // ID3D12CommandAllocator) on memory pressure / Free Memory Now. Safe even while `GL_HELD`
        // is true because `gles::CommandEncoder::drop` clears CPU-side buffers without locking the
        // GL context.
        wgpu_core::aqw_trim_command_encoders(16);
    }
}

thread_local! {
    /// Turu: whether this thread is inside `with_gl_context_held`.
    static GL_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Turu (docs/GL_RENDERER_PROPOSAL.md in Turu, "Step 1"): the GL errors seen since the last
/// call, by name, with how many of wgpu-hal's once-a-second checks found each. A failed GL call
/// only sets a flag, and the picture goes wrong with nothing in the log: the frontend logs these.
/// Empty without OpenGL.
pub fn take_gl_errors() -> Vec<(&'static str, u64)> {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        wgpu::hal::gles::aqw_take_errors()
            .into_iter()
            .map(|(code, count)| (wgpu::hal::gles::aqw_error_name(code), count))
            .collect()
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    Vec::new()
}

/// Turu (docs/GL_RENDERER_PROPOSAL.md in Turu, G5b): runs `f` with the GL context held on this
/// thread (`wgpu_hal::gles::AdapterContext::hold`): every lock of the context inside it, ~70
/// in a phone's frame, then neither makes the context current nor releases it (releasing may
/// flush). Other threads that lock the context (wgpu's encoder drop thread) wait until `f`
/// returns, so `f` must not wait on them: a frame's rendering and its submit, not a surface's
/// configure or present. Only `f` on other backends, on Windows
/// (WGL), Apple's systems (wgpu builds no OpenGL there) and the web, or without `current` in
/// `RUFFLE_GL_LEVERS` (the default).
pub fn with_gl_context_held<R>(device: &wgpu::Device, f: impl FnOnce() -> R) -> R {
    #[cfg(not(any(windows, target_vendor = "apple", target_family = "wasm")))]
    {
        // SAFETY: the hal device is only used to reach its context, which is only locked.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Gles>() };
        let _hold = hal.as_ref().and_then(|device| device.context().hold());
        let was_held = GL_HELD.with(|held| held.replace(_hold.is_some() || held.get()));
        let result = f();
        GL_HELD.with(|held| held.set(was_held));
        result
    }
    #[cfg(any(windows, target_vendor = "apple", target_family = "wasm"))]
    {
        let _ = device;
        f()
    }
}

/// AQW build: running out of GPU memory is not fatal.
///
/// wgpu reports errors to a handler that, by default, panics on any error. On small GPUs (2 GB
/// laptop cards in crowded AQW rooms) an allocation that doesn't fit gave "Out of Memory" and
/// crashed. The main allocations free idle textures and retry (`create_texture_making_room`,
/// `alloc_shape_buffers`, gradients, the texture pools); for everything else this handler logs
/// the error and asks the backend to free idle textures before the next frame. The failed
/// object is invalid, so for a few seconds after an out-of-memory error the validation errors of
/// work that used it are logged instead of fatal too: at worst a frame misses something. Any
/// other error is still fatal, as before.
pub(crate) mod gpu_oom {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    static PENDING: AtomicBool = AtomicBool::new(false);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    /// Why the device was lost, once it was.
    static LOST: Mutex<Option<String>> = Mutex::new(None);

    /// Why the GPU device was lost ("Unknown: ..."), or `None` while it works. Once lost, it
    /// stays lost: frames aren't drawn and GPU errors are tolerated.
    pub fn device_lost() -> Option<String> {
        LOST.lock().ok().and_then(|lost| lost.clone())
    }

    /// How long after an out-of-memory error its follow-up validation errors are tolerated.
    const TOLERANCE: Duration = Duration::from_secs(3);

    /// Minimum interval between `make_room` retries on shape-upload OOM: once idle textures have
    /// been freed in a burst, repeating the stall on every shape in the same frame frees nothing.
    const MAKE_ROOM_COOLDOWN: Duration = Duration::from_secs(1);

    /// Minimum interval between GPU-OOM skip warnings (matching `try_staging_write`): an OOM
    /// frame skips dozens of allocations, and on Android each warning is a Sentry breadcrumb.
    const OOM_WARN_EVERY: Duration = Duration::from_secs(5);

    /// Resource category for rate-limited GPU OOM skip warnings.
    #[derive(Clone, Copy)]
    pub enum OomResource {
        ShapeGradients = 0,
        ShapeBuffers = 1,
        Bitmap = 2,
    }

    impl OomResource {
        fn label(self) -> &'static str {
            match self {
                Self::ShapeGradients => "shape gradients",
                Self::ShapeBuffers => "shape buffers",
                Self::Bitmap => "bitmaps",
            }
        }
    }

    /// Whether a GPU allocation that hit OOM should free idle textures and retry once.
    ///
    /// Returns `false` when the device is already lost or `make_room` already ran recently.
    pub fn should_make_room() -> bool {
        if device_lost().is_some() {
            return false;
        }
        static LAST_MAKE_ROOM: Mutex<Option<Instant>> = Mutex::new(None);
        let Ok(mut last) = LAST_MAKE_ROOM.lock() else {
            return false;
        };
        if last.is_some_and(|t| t.elapsed() < MAKE_ROOM_COOLDOWN) {
            return false;
        }
        *last = Some(Instant::now());
        true
    }

    /// Rate-limited warning when a GPU allocation fails due to OOM and is skipped.
    pub fn warn_resource_skipped(kind: OomResource) {
        static SKIPPED: Mutex<[(Option<Instant>, u32); 3]> = Mutex::new([(None, 0); 3]);
        if let Ok(mut slots) = SKIPPED.lock() {
            let slot = &mut slots[kind as usize];
            slot.1 += 1;
            if slot.0.is_none_or(|last| last.elapsed() >= OOM_WARN_EVERY) {
                tracing::warn!(
                    target: "ruffle_aqw_perf",
                    "GPU out of memory for {}; {} skipped since the last report",
                    kind.label(),
                    slot.1
                );
                *slot = (Some(Instant::now()), 0);
            }
        }
    }

    pub fn install_error_handler(device: &wgpu::Device) {
        // AQW build: the GPU can drop the device (wgpu loses it when the driver runs out of
        // memory, on phones with 4 GB). Nothing drawn after that shows, but the game and its
        // scripts keep running: remember it, so the app stops drawing and tells the user, and
        // tolerate the errors of the work still sent to the dead device.
        device.set_device_lost_callback(|reason, message| {
            // Inside wgpu, possibly with its locks held: only remember it.
            if let Ok(mut lost) = LOST.lock()
                && lost.is_none()
            {
                *lost = Some(format!("{reason:?}: {message}"));
            }
        });
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| {
            if device_lost().is_some() {
                if LOGGED.fetch_add(1, Ordering::Relaxed) < 50 {
                    tracing::warn!(target: "ruffle_aqw_perf", "GPU error tolerated (device lost): {error}");
                }
                return;
            }
            let recent = LAST
                .lock()
                .ok()
                .and_then(|last| *last)
                .is_some_and(|last| last.elapsed() < TOLERANCE);
            match &error {
                wgpu::Error::OutOfMemory { .. } => {
                    PENDING.store(true, Ordering::Relaxed);
                    if let Ok(mut last) = LAST.lock() {
                        *last = Some(Instant::now());
                    }
                }
                wgpu::Error::Validation { .. } if recent => {}
                _ => panic!("wgpu error: {error}"),
            }
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 50 {
                tracing::warn!(target: "ruffle_aqw_perf", "GPU error tolerated (out of memory): {error}");
            }
        }));
    }

    /// An out-of-memory error was caught by an error scope: tolerate its follow-up errors too.
    pub fn note() {
        PENDING.store(true, Ordering::Relaxed);
        if let Ok(mut last) = LAST.lock() {
            *last = Some(Instant::now());
        }
    }

    /// Whether an out-of-memory error happened since the last call.
    pub fn take_pending() -> bool {
        PENDING.swap(false, Ordering::Relaxed)
    }
}

/// AQW build: why the GPU device was lost, or `None` while it works (see `gpu_oom`). After a
/// loss the renderer draws nothing, and the app should neither draw its own UI on that device
/// nor wait on it.
pub fn device_lost() -> Option<String> {
    gpu_oom::device_lost()
}

/// AQW build: while `true` (the GPU's memory is nearly full), the texture pools keep at most
/// 64 MB of spare textures instead of 512 MB.
/// AQW build: runs `f` once on every thread of the worker pool the renderer uses (rayon's
/// global one) and waits for all of them. For the allocator: a thread's freed memory can
/// only be given back by that thread.
pub fn on_every_worker(f: impl Fn() + Sync) {
    rayon::broadcast(|_| f());
}

/// AQW build: the same, without waiting: each worker runs `f` when it is next free.
pub fn on_every_worker_later(f: impl Fn() + Send + Sync + 'static) {
    rayon::spawn_broadcast(move |_| f());
}

/// Memory-tier classification of a `wgpu::Adapter` for pool, cache, and arena sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterTier {
    /// Dedicated GPU with its own VRAM.
    Discrete,
    /// Integrated GPU sharing system RAM.
    Integrated,
    /// CPU software rasterizer (e.g. Microsoft WARP, Mesa llvmpipe, Android SwiftShader).
    Software,
}

impl AdapterTier {
    #[must_use]
    pub const fn from_device_type(device_type: wgpu::DeviceType) -> Self {
        match device_type {
            wgpu::DeviceType::Cpu => Self::Software,
            wgpu::DeviceType::IntegratedGpu => Self::Integrated,
            _ => Self::Discrete,
        }
    }
}

/// Returns `true` when `device_type` is a CPU software rasterizer (`wgpu::DeviceType::Cpu`).
#[must_use]
pub const fn is_software_adapter(device_type: wgpu::DeviceType) -> bool {
    matches!(device_type, wgpu::DeviceType::Cpu)
}

/// Returns `true` when `device_type` allocates GPU resources directly out of system RAM
/// (`IntegratedGpu` or `Cpu`).
#[must_use]
pub const fn is_shared_memory_adapter(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
    )
}

pub fn set_memory_pressure(on: bool) {
    buffer_pool::MEMORY_PRESSURE.store(on, std::sync::atomic::Ordering::Relaxed);
}

static TEXTURE_KINDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// AQW build: turns `texture_kind` off (a `no-transient-memory` file next to the exe, at
/// startup), for A/B comparisons.
pub fn set_transient_textures_enabled(enabled: bool) {
    TEXTURE_KINDS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub fn transient_textures_enabled() -> bool {
    TEXTURE_KINDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// AQW build: GPU memory pool classification for textures created inside [`texture_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureKind {
    /// Textures that come and go all the time (pooled layers).
    Transient,
    /// Textures that live as long as some object (`cacheAsBitmap`).
    Cached,
}

/// AQW build: textures created inside `f` get GPU memory blocks of their own for their `kind`.
pub(crate) fn texture_kind<R>(kind: TextureKind, f: impl FnOnce() -> R) -> R {
    #[cfg(not(target_family = "wasm"))]
    if transient_textures_enabled() {
        let kind = match kind {
            TextureKind::Transient => wgpu_core::AqwTextureKind::Transient,
            TextureKind::Cached => wgpu_core::AqwTextureKind::Cached,
        };
        return wgpu_core::aqw_texture_kind(kind, f);
    }
    let _ = kind;
    f()
}
