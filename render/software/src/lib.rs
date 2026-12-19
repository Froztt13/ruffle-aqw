//! Multi-threaded 2D CPU software [`RenderBackend`] powered by `vello_cpu`.
//!
//! Designed for environments without a hardware GPU (Windows WARP / Microsoft Basic Render Driver,
//! Mesa `llvmpipe`, Android SwiftShader), rasterizing Flash vector/bitmap frames directly on the
//! CPU with SIMD sparse strips and uploading only the changed row band to the presentation target.

mod bitmap;
mod filters;
mod scene;
mod shape;
mod strip_cache;

pub use strip_cache::{DEFAULT_STRIP_CACHE_MB, StripCacheStats, default_strip_cache_bytes};

use bitmap::{
    SoftwareSyncHandle, SoftwareTexture, as_software_texture, clamp_dims, compute_dirty_rows,
};
use strip_cache::StripCache;
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, ShapeHandle, ViewportDimensions,
};
use ruffle_render::bitmap::{Bitmap, BitmapHandle, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle};
use ruffle_render::commands::CommandList;
use ruffle_render::error::Error;
use ruffle_render::filters::Filter;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::DistilledShape;
use scene::SceneExecutor;
use shape::{compile_shape, raw_color_to_alpha_color};
use std::any::Any;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::Arc;
use swf::Color;
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::kurbo::{Affine, Rect};
use vello_cpu::{
    Level, Pixmap, RasterizerSettings, RenderContext, RenderMode, RenderSettings, Resources,
    TargetInit,
};

/// Presentation target receiving premultiplied RGBA8 framebuffer updates from
/// [`SoftwareRenderBackend`].
pub trait SoftwareTarget: Any {
    /// Resizes the presentation surface/texture to `(width, height)` pixels.
    fn resize(&mut self, width: u32, height: u32);

    /// Uploads a contiguous horizontal band of premultiplied RGBA8 pixels starting at row
    /// `y_offset` (`rows_height` rows tall, tightly packed `width * 4` bytes per row).
    fn present_rgba(
        &mut self,
        width: u32,
        height: u32,
        y_offset: u32,
        rows_height: u32,
        rgba_rows: &[u8],
    );
}

/// Computes the worker thread count for `vello_cpu` rasterization: `(cpus - 1).clamp(1, 8)`,
/// overridable via `RUFFLE_SOFTWARE_THREADS` (0 = single-threaded).
pub fn default_raster_threads() -> u16 {
    if let Ok(val) = std::env::var("RUFFLE_SOFTWARE_THREADS")
        && let Ok(parsed) = val.trim().parse::<u16>()
    {
        return parsed.min(16);
    }
    let cpus = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(2);
    if cpus <= 1 {
        0
    } else {
        (cpus - 1).min(8) as u16
    }
}

pub struct SoftwareRenderBackend<T: SoftwareTarget> {
    target: T,
    viewport_dimensions: ViewportDimensions,
    quality: StageQuality,
    settings: RenderSettings,
    ctx: RenderContext,
    resources: Resources,
    /// Current rendered frame (premultiplied RGBA8).
    framebuffer: Pixmap,
    /// Previous uploaded frame for dirty-row diffing.
    prev_framebuffer: Option<Pixmap>,
    /// Reusable single-threaded offscreen context for `cacheAsBitmap` & `BitmapData.draw`.
    offscreen_ctx: Option<RenderContext>,
    /// Cross-frame sparse-strip cache for static and translating Flash vector shapes.
    strip_cache: StripCache,
}

impl<T: SoftwareTarget> SoftwareRenderBackend<T> {
    pub fn new(target: T, viewport_dimensions: ViewportDimensions) -> Self {
        Self::new_with_config(
            target,
            viewport_dimensions,
            default_raster_threads(),
            default_strip_cache_bytes(),
        )
    }

    pub fn new_with_config(
        mut target: T,
        viewport_dimensions: ViewportDimensions,
        num_threads: u16,
        strip_cache_bytes: usize,
    ) -> Self {
        let level = Level::try_detect().unwrap_or(Level::baseline());
        let settings = RenderSettings { level, num_threads };
        let (w, h) = safe_viewport_u16(viewport_dimensions.width, viewport_dimensions.height);
        target.resize(u32::from(w), u32::from(h));

        tracing::info!(
            "SoftwareRenderBackend (vello_cpu): {}x{}, {} raster threads, SIMD {:?}, strip_cache={} MB",
            w,
            h,
            if num_threads == 0 { 1 } else { num_threads },
            level,
            strip_cache_bytes / (1024 * 1024)
        );

        Self {
            target,
            viewport_dimensions: ViewportDimensions {
                width: u32::from(w),
                height: u32::from(h),
                scale_factor: viewport_dimensions.scale_factor,
            },
            quality: StageQuality::High,
            settings,
            ctx: RenderContext::new_with(w, h, settings),
            resources: Resources::new(),
            framebuffer: Pixmap::new(w, h),
            prev_framebuffer: None,
            offscreen_ctx: None,
            strip_cache: StripCache::new(level, strip_cache_bytes),
        }
    }

    pub fn strip_cache_stats(&self) -> StripCacheStats {
        self.strip_cache.stats()
    }

    pub fn target(&self) -> &T {
        &self.target
    }

    pub fn target_mut(&mut self) -> &mut T {
        &mut self.target
    }

    /// Releases reusable scratch buffers (offscreen context, previous-frame diff buffer, and
    /// cross-frame strip cache) when the host triggers a memory trim.
    pub fn trim_memory(&mut self) {
        self.offscreen_ctx = None;
        self.prev_framebuffer = None;
        self.strip_cache.clear();
    }

    fn render_commands_to_pixmap(
        &mut self,
        w: u16,
        h: u16,
        clear: Option<Color>,
        commands: CommandList,
        quality: StageQuality,
        target: &mut Pixmap,
    ) {
        let offscreen = self.offscreen_ctx.get_or_insert_with(|| {
            RenderContext::new_with(
                w,
                h,
                RenderSettings {
                    level: self.settings.level,
                    num_threads: 0,
                },
            )
        });
        if offscreen.width() != w || offscreen.height() != h {
            offscreen.reset_and_resize(w, h);
        } else {
            offscreen.reset();
        }
        let aliasing_threshold = aliasing_threshold_for_quality(quality);
        offscreen.set_aliasing_threshold(aliasing_threshold);

        if let Some(color) = clear
            && color.a > 0
        {
            offscreen.set_transform(Affine::IDENTITY);
            offscreen.set_paint(raw_color_to_alpha_color(color));
            offscreen.fill_rect(&Rect::new(0.0, 0.0, f64::from(w), f64::from(h)));
        }

        let mut exec = SceneExecutor::new(offscreen, &mut self.resources, None, aliasing_threshold);
        commands.execute(&mut exec);
        exec.finish();

        offscreen.flush();
        offscreen.render_with(
            target,
            &mut self.resources,
            RasterizerSettings {
                render_mode: RenderMode::OptimizeSpeed,
                target_init: if clear.is_some() {
                    TargetInit::Clear(AlphaColor::<Srgb>::TRANSPARENT)
                } else {
                    TargetInit::SrcOver
                },
                ..Default::default()
            },
        );
    }

    fn process_cache_entries(&mut self, cache_entries: Vec<BitmapCacheEntry>) {
        for entry in cache_entries {
            let Some(tex) = as_software_texture(&entry.handle) else {
                continue;
            };
            let existing = tex.pixmap();
            let w = existing.width();
            let h = existing.height();
            if w == 0 || h == 0 {
                continue;
            }
            let mut pixmap = Pixmap::new(w, h);
            self.render_commands_to_pixmap(
                w,
                h,
                Some(entry.clear),
                entry.commands,
                self.quality,
                &mut pixmap,
            );
            for filter in &entry.filters {
                if !filter.impotent() {
                    filters::apply_filter_in_place(&mut pixmap, filter);
                }
            }
            tex.replace_pixmap(pixmap);
        }
    }
}

impl<T: SoftwareTarget + 'static> RenderBackend for SoftwareRenderBackend<T> {
    fn viewport_dimensions(&self) -> ViewportDimensions {
        self.viewport_dimensions
    }

    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        let (w, h) = safe_viewport_u16(dimensions.width, dimensions.height);
        let resized = u32::from(w) != self.viewport_dimensions.width
            || u32::from(h) != self.viewport_dimensions.height;
        self.viewport_dimensions = ViewportDimensions {
            width: u32::from(w),
            height: u32::from(h),
            scale_factor: dimensions.scale_factor,
        };
        if resized {
            self.target.resize(u32::from(w), u32::from(h));
            self.ctx.reset_and_resize(w, h);
            self.framebuffer = Pixmap::new(w, h);
            self.prev_framebuffer = None;
        }
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        let compiled = compile_shape(&shape, bitmap_source, self);
        ShapeHandle(Arc::new(compiled))
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        let tex = as_software_texture(&handle)?;
        let existing = tex.pixmap();
        let w = existing.width();
        let h = existing.height();
        if w == 0 || h == 0 {
            return None;
        }
        // Preserve existing bitmap contents and draw new commands on top (`SrcOver`),
        // matching Flash's `BitmapData.draw()` semantics.
        let mut pixmap = (*existing).clone();
        self.render_commands_to_pixmap(w, h, None, commands, quality, &mut pixmap);
        tex.replace_pixmap(pixmap);
        Some(Box::new(SoftwareSyncHandle {
            pixmap: tex.pixmap(),
            region: bounds,
        }))
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        source_point: (u32, u32),
        source_size: (u32, u32),
        destination: BitmapHandle,
        dest_point: (i32, i32),
        filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        let src_tex = as_software_texture(&source)?;
        let dst_tex = as_software_texture(&destination)?;
        let src_pixmap = src_tex.pixmap();
        let filtered = filters::apply_filter_to_new_pixmap(&src_pixmap, source_point, source_size, &filter)?;

        let mut dst_pixmap = (*dst_tex.pixmap()).clone();
        filters::blit_pixmap_copy(&mut dst_pixmap, &filtered, dest_point);
        let dst_w = u32::from(dst_pixmap.width());
        let dst_h = u32::from(dst_pixmap.height());
        dst_tex.replace_pixmap(dst_pixmap);

        Some(Box::new(SoftwareSyncHandle {
            pixmap: dst_tex.pixmap(),
            region: PixelRegion::for_whole_size(dst_w, dst_h),
        }))
    }

    fn is_filter_supported(&self, filter: &Filter) -> bool {
        filters::is_supported(filter)
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        if !cache_entries.is_empty() {
            self.process_cache_entries(cache_entries);
        }

        let w = self.framebuffer.width();
        let h = self.framebuffer.height();
        if w == 0 || h == 0 {
            return;
        }

        let aliasing_threshold = aliasing_threshold_for_quality(self.quality);
        self.ctx.reset();
        self.ctx.set_aliasing_threshold(aliasing_threshold);
        self.strip_cache.begin_frame();

        if clear.a > 0 {
            self.ctx.set_transform(Affine::IDENTITY);
            self.ctx.set_paint(raw_color_to_alpha_color(clear));
            self.ctx
                .fill_rect(&Rect::new(0.0, 0.0, f64::from(w), f64::from(h)));
        }

        let mut exec = SceneExecutor::new(
            &mut self.ctx,
            &mut self.resources,
            Some(&mut self.strip_cache),
            aliasing_threshold,
        );
        commands.execute(&mut exec);
        exec.finish();

        self.ctx.flush();
        self.ctx.render_with(
            &mut self.framebuffer,
            &mut self.resources,
            RasterizerSettings {
                render_mode: RenderMode::OptimizeSpeed,
                target_init: TargetInit::Clear(AlphaColor::<Srgb>::TRANSPARENT),
                ..Default::default()
            },
        );
        self.strip_cache.end_frame();

        let dirty = match &self.prev_framebuffer {
            Some(prev) => compute_dirty_rows(prev, &self.framebuffer),
            None => Some((0, u32::from(h))),
        };

        if let Some((y_offset, rows_height)) = dirty {
            let row_bytes = usize::from(w) * 4;
            let start = (y_offset as usize) * row_bytes;
            let end = start + (rows_height as usize) * row_bytes;
            let slice = &self.framebuffer.data_as_u8_slice()[start..end];
            self.target.present_rgba(
                u32::from(w),
                u32::from(h),
                y_offset,
                rows_height,
                slice,
            );

            match &mut self.prev_framebuffer {
                Some(prev) if prev.width() == w && prev.height() == h => {
                    prev.data_as_u8_slice_mut()[start..end].copy_from_slice(slice);
                }
                slot => {
                    *slot = Some(self.framebuffer.clone());
                }
            }
        }
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        let tex = SoftwareTexture::empty(width.get(), height.get())?;
        Ok(BitmapHandle(Arc::new(tex)))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        let tex = SoftwareTexture::from_bitmap(bitmap)?;
        Ok(BitmapHandle(Arc::new(tex)))
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        region: PixelRegion,
    ) -> Result<(), Error> {
        let Some(tex) = as_software_texture(handle) else {
            return Err(Error::UnknownHandle(handle.clone()));
        };
        tex.update_region(bitmap, region)
    }

    fn create_context3d(&mut self, _profile: Context3DProfile) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("Stage3D is not supported on the CPU software renderer".into()))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        let threads = if self.settings.num_threads == 0 {
            1
        } else {
            self.settings.num_threads
        };
        let sc = self.strip_cache.stats();
        let total = sc.hits + sc.misses;
        let hit_pct = if total > 0 {
            (sc.hits as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        Cow::Owned(format!(
            "Renderer: vello_cpu software ({} threads, SIMD {:?})\nViewport: {}x{} (scale {:.2})\nStrip cache: {} hits / {} misses ({:.1}% hit), {} entries ({:.1} / {:.1} MB)",
            threads,
            self.settings.level,
            self.viewport_dimensions.width,
            self.viewport_dimensions.height,
            self.viewport_dimensions.scale_factor,
            sc.hits,
            sc.misses,
            hit_pct,
            sc.entries,
            sc.cached_bytes as f64 / (1024.0 * 1024.0),
            sc.max_bytes as f64 / (1024.0 * 1024.0),
        ))
    }

    fn name(&self) -> &'static str {
        "software"
    }

    fn set_quality(&mut self, quality: StageQuality) {
        self.quality = quality;
    }

    fn compile_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Err(Error::Unimplemented(
            "PixelBender shaders are not supported on the CPU software renderer".into(),
        ))
    }

    fn run_pixelbender_shader(
        &mut self,
        _handle: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument],
        _target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        Err(Error::Unimplemented(
            "PixelBender shaders are not supported on the CPU software renderer".into(),
        ))
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        let handle = Box::<dyn Any>::downcast::<SoftwareSyncHandle>(handle)
            .map_err(|_| Error::Unimplemented("Invalid software sync handle".into()))?;
        handle.read_into(with_rgba);
        Ok(())
    }
}

fn safe_viewport_u16(width: u32, height: u32) -> (u16, u16) {
    clamp_dims(width.max(1), height.max(1)).unwrap_or((u16::MAX, u16::MAX))
}

fn aliasing_threshold_for_quality(_quality: StageQuality) -> Option<u8> {
    // Keep `None` so `vello_cpu` can take its SIMD `fill_rect_fast` path and keep text crisp
    // (vello_cpu documents zero speed gain from setting an aliasing threshold).
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::bitmap::{BitmapFormat, PixelSnapping};
    use ruffle_render::commands::CommandHandler;
    use ruffle_render::matrix::Matrix;
    use ruffle_render::transform::Transform;
    use swf::Twips;

    #[derive(Default)]
    struct RecordingTarget {
        width: u32,
        height: u32,
        uploads: Vec<(u32, u32, Vec<u8>)>,
    }

    impl SoftwareTarget for RecordingTarget {
        fn resize(&mut self, width: u32, height: u32) {
            self.width = width;
            self.height = height;
        }

        fn present_rgba(
            &mut self,
            _width: u32,
            _height: u32,
            y_offset: u32,
            rows_height: u32,
            rgba_rows: &[u8],
        ) {
            self.uploads.push((y_offset, rows_height, rgba_rows.to_vec()));
        }
    }

    #[test]
    fn dirty_row_diff_skips_identical_frames_and_uploads_only_changed_band() {
        let dims = ViewportDimensions {
            width: 16,
            height: 16,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);

        // Frame 1: solid black clear -> uploads all 16 rows.
        backend.submit_frame(Color::BLACK, CommandList::new(), Vec::new());
        assert_eq!(backend.target().uploads.len(), 1);
        assert_eq!(backend.target().uploads[0].0, 0);
        assert_eq!(backend.target().uploads[0].1, 16);

        // Frame 2: identical scene -> 0 uploads!
        backend.submit_frame(Color::BLACK, CommandList::new(), Vec::new());
        assert_eq!(backend.target().uploads.len(), 1);

        // Frame 3: draw a red 4x3 rect at y=5..8 -> uploads only rows 5..8 (height 3).
        let mut cmds = CommandList::new();
        cmds.draw_rect(
            Color::RED,
            Matrix::create_box(4.0, 3.0, Twips::from_pixels(2.0), Twips::from_pixels(5.0)),
        );
        backend.submit_frame(Color::BLACK, cmds, Vec::new());
        assert_eq!(backend.target().uploads.len(), 2);
        let (y_off, rows_h, ref bytes) = backend.target().uploads[1];
        assert_eq!((y_off, rows_h), (5, 3));
        // Pixel (2, 5) is at local offset (2, 0) in uploaded band.
        let px = &bytes[2 * 4..2 * 4 + 4];
        assert_eq!(px, &[255, 0, 0, 255]);
    }

    #[test]
    fn offscreen_draw_and_color_matrix_filter_roundtrip() {
        let dims = ViewportDimensions {
            width: 8,
            height: 8,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);
        let handle = backend
            .create_empty_texture(NonZeroU32::new(8).unwrap(), NonZeroU32::new(8).unwrap())
            .unwrap();

        let mut cmds = CommandList::new();
        cmds.draw_rect(
            Color::RED,
            Matrix::create_box(8.0, 8.0, Twips::ZERO, Twips::ZERO),
        );
        let sync = backend
            .render_offscreen(
                handle.clone(),
                cmds,
                StageQuality::High,
                PixelRegion::for_whole_size(8, 8),
            )
            .expect("offscreen supported");

        let mut read_back = Vec::new();
        backend
            .resolve_sync_handle(
                sync,
                Box::new(|buf, stride| {
                    assert_eq!(stride, 32);
                    read_back.extend_from_slice(buf);
                }),
            )
            .unwrap();
        assert_eq!(&read_back[0..4], &[255, 0, 0, 255]);

        // Swap R -> B using ColorMatrixFilter.
        let mut matrix = [0.0f32; 20];
        matrix[10] = 1.0; // out.b = in.r
        matrix[18] = 1.0; // out.a = in.a
        let filter = Filter::ColorMatrixFilter(swf::ColorMatrixFilter { matrix });
        let sync2 = backend
            .apply_filter(
                handle.clone(),
                (0, 0),
                (8, 8),
                handle,
                (0, 0),
                filter,
            )
            .expect("filter supported");
        let mut filtered = Vec::new();
        backend
            .resolve_sync_handle(
                sync2,
                Box::new(|buf, _| filtered.extend_from_slice(buf)),
            )
            .unwrap();
        assert_eq!(&filtered[0..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn bitmap_register_and_render_with_additive_color_transform() {
        let dims = ViewportDimensions {
            width: 4,
            height: 4,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);
        // 2x2 opaque blue bitmap
        let bmp = Bitmap::new(
            2,
            2,
            BitmapFormat::Rgba,
            vec![0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255],
        );
        let handle = backend.register_bitmap(bmp).unwrap();

        let mut cmds = CommandList::new();
        cmds.render_bitmap(
            handle,
            Transform {
                matrix: Matrix::IDENTITY,
                color_transform: swf::ColorTransform {
                    r_add: 255,
                    ..Default::default()
                },
                perspective_projection: None,
                tz: 0.0,
            },
            false,
            PixelSnapping::Never,
            PixelRegion::for_whole_size(2, 2),
        );
        backend.submit_frame(Color::BLACK, cmds, Vec::new());
        let (_, _, ref bytes) = backend.target().uploads[0];
        // Blue (0,0,255) + r_add 255 = Magenta (255,0,255,255)
        assert_eq!(&bytes[0..4], &[255, 0, 255, 255]);
    }

    #[test]
    fn vector_mask_clips_drawn_content_and_restores_after_pop() {
        let dims = ViewportDimensions {
            width: 8,
            height: 8,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);

        let mut cmds = CommandList::new();
        cmds.push_mask();
        // Mask only covers x=2..6, y=2..6
        cmds.draw_rect(
            Color::WHITE,
            Matrix::create_box(4.0, 4.0, Twips::from_pixels(2.0), Twips::from_pixels(2.0)),
        );
        cmds.activate_mask();
        // Draw green across entire 8x8 viewport; should only appear inside mask!
        cmds.draw_rect(
            Color::GREEN,
            Matrix::create_box(8.0, 8.0, Twips::ZERO, Twips::ZERO),
        );
        cmds.deactivate_mask();
        cmds.draw_rect(
            Color::WHITE,
            Matrix::create_box(4.0, 4.0, Twips::from_pixels(2.0), Twips::from_pixels(2.0)),
        );
        cmds.pop_mask();

        backend.submit_frame(Color::BLACK, cmds, Vec::new());
        let (_, _, ref bytes) = backend.target().uploads[0];
        let pixel = |x: usize, y: usize| &bytes[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
        // Outside mask: black background
        assert_eq!(pixel(0, 0), &[0, 0, 0, 255]);
        assert_eq!(pixel(7, 7), &[0, 0, 0, 255]);
        // Inside mask: green
        assert_eq!(pixel(3, 3), &[0, 255, 0, 255]);
    }

    #[test]
    fn one_twip_scaled_down_stroke_clamps_to_crisp_one_pixel_outline() {
        use ruffle_render::bitmap::{BitmapSize, BitmapSource};
        use ruffle_render::shape_utils::{DrawCommand, DrawPath};

        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: u16) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: u16,
                _renderer: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }

        let dims = ViewportDimensions {
            width: 16,
            height: 16,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);

        // Flash exports hairline outlines as 1-twip (0.05 px) strokes with normal scaling.
        let line_style = swf::LineStyle::new()
            .with_width(Twips::new(1))
            .with_color(Color::BLACK);
        let shape = DistilledShape {
            paths: vec![DrawPath::Stroke {
                style: &line_style,
                is_closed: false,
                commands: vec![
                    // Scaled by 0.25x -> y = 8.5 (exact center of pixel row 8).
                    DrawCommand::MoveTo(swf::Point::from_pixels(8.0, 34.0)),
                    DrawCommand::LineTo(swf::Point::from_pixels(56.0, 34.0)),
                ],
            }],
            shape_bounds: swf::Rectangle::ZERO,
            edge_bounds: swf::Rectangle::ZERO,
            id: 1,
        };
        let handle = backend.register_shape(shape, &EmptyBitmapSource);

        // Scale down to 0.25x (matching AQW icons like btnRest at 0.238x).
        let mut cmds = CommandList::new();
        cmds.render_shape(
            handle,
            Transform {
                matrix: Matrix::scale(0.25, 0.25),
                ..Default::default()
            },
        );
        backend.submit_frame(Color::WHITE, cmds, Vec::new());

        let (_, _, ref bytes) = backend.target().uploads[0];
        let luma = |x: usize, y: usize| bytes[(y * 16 + x) * 4];
        // Without Flash's 1.0 px minimum clamp, a 0.05 * 0.25 = 0.0125 px stroke would leave
        // the white background nearly untouched (> 250). With clamping, row y=8 is crisp black.
        assert_eq!(luma(8, 8), 0, "expected crisp 1.0px black hairline on row 8");
        assert_eq!(luma(8, 7), 255);
        assert_eq!(luma(8, 9), 255);
        assert_eq!(luma(8, 2), 255);
    }

    #[test]
    fn fractional_blur_matches_flash_kernel_and_skips_unit_blur() {
        let dims = ViewportDimensions {
            width: 5,
            height: 1,
            scale_factor: 1.0,
        };
        let mut backend = SoftwareRenderBackend::new(RecordingTarget::default(), dims);
        // Single white impulse pixel at x=2 in a 5x1 pixmap.
        let src = backend
            .register_bitmap(Bitmap::new(
                5,
                1,
                ruffle_render::bitmap::BitmapFormat::Rgba,
                vec![
                    0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ))
            .unwrap();
        let dst = backend
            .create_empty_texture(NonZeroU32::new(5).unwrap(), NonZeroU32::new(1).unwrap())
            .unwrap();

        // blur_x = 1.0 must be a no-op in Flash.
        let unit_blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(1.0),
            blur_y: swf::Fixed16::from_f32(1.0),
            flags: swf::BlurFilterFlags::from_passes(1),
        });
        let sync1 = backend
            .apply_filter(src.clone(), (0, 0), (5, 1), dst.clone(), (0, 0), unit_blur)
            .unwrap();
        let mut out1 = Vec::new();
        backend
            .resolve_sync_handle(sync1, Box::new(|buf, _| out1.extend_from_slice(buf)))
            .unwrap();
        let alphas1: Vec<u8> = out1.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(alphas1, vec![0, 0, 255, 0, 0]);

        // blur_x = 2.0 produces exact Flash fractional kernel [0.25, 0.5, 0.25] -> [0, 64, 128, 64, 0].
        let blur2 = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(2.0),
            blur_y: swf::Fixed16::from_f32(1.0),
            flags: swf::BlurFilterFlags::from_passes(1),
        });
        let sync2 = backend
            .apply_filter(src, (0, 0), (5, 1), dst, (0, 0), blur2)
            .unwrap();
        let mut out2 = Vec::new();
        backend
            .resolve_sync_handle(sync2, Box::new(|buf, _| out2.extend_from_slice(buf)))
            .unwrap();
        let alphas2: Vec<u8> = out2.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(alphas2, vec![0, 64, 128, 64, 0]);
    }

    fn make_empty_bitmap_source() -> impl BitmapSource {
        use ruffle_render::bitmap::BitmapSize;
        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: u16) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: u16,
                _renderer: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }
        EmptyBitmapSource
    }

    fn register_rich_vector_shape<T: SoftwareTarget + 'static>(
        backend: &mut SoftwareRenderBackend<T>,
    ) -> ShapeHandle {
        use ruffle_render::shape_utils::{DrawCommand, DrawPath, FillRule};

        let gradient_fill = swf::FillStyle::LinearGradient(swf::Gradient {
            matrix: swf::Matrix {
                a: swf::Fixed16::from_f32(0.02),
                d: swf::Fixed16::from_f32(0.02),
                ..Default::default()
            },
            spread: swf::GradientSpread::Pad,
            interpolation: swf::GradientInterpolation::Rgb,
            records: vec![
                swf::GradientRecord {
                    ratio: 0,
                    color: Color::from_rgba(0xFF_33_88_FF),
                },
                swf::GradientRecord {
                    ratio: 255,
                    color: Color::from_rgba(0xFF_EE_AA_22),
                },
            ],
        });
        let hairline_style = swf::LineStyle::new()
            .with_width(Twips::new(1))
            .with_color(Color::from_rgba(0xFF_11_22_33));
        let thick_style = swf::LineStyle::new()
            .with_width(Twips::from_pixels(2.5))
            .with_color(Color::from_rgba(0xCC_22_DD_66));

        // Curved shield shape spanning negative and positive local coordinates.
        let shape = DistilledShape {
            paths: vec![
                DrawPath::Fill {
                    style: &gradient_fill,
                    winding_rule: FillRule::NonZero,
                    commands: vec![
                        DrawCommand::MoveTo(swf::Point::from_pixels(-10.0, -8.0)),
                        DrawCommand::QuadraticCurveTo {
                            control: swf::Point::from_pixels(0.0, -14.0),
                            anchor: swf::Point::from_pixels(10.0, -8.0),
                        },
                        DrawCommand::LineTo(swf::Point::from_pixels(8.0, 9.0)),
                        DrawCommand::QuadraticCurveTo {
                            control: swf::Point::from_pixels(0.0, 14.0),
                            anchor: swf::Point::from_pixels(-8.0, 9.0),
                        },
                        DrawCommand::LineTo(swf::Point::from_pixels(-10.0, -8.0)),
                    ],
                },
                DrawPath::Stroke {
                    style: &hairline_style,
                    is_closed: true,
                    commands: vec![
                        DrawCommand::MoveTo(swf::Point::from_pixels(-10.0, -8.0)),
                        DrawCommand::QuadraticCurveTo {
                            control: swf::Point::from_pixels(0.0, -14.0),
                            anchor: swf::Point::from_pixels(10.0, -8.0),
                        },
                        DrawCommand::LineTo(swf::Point::from_pixels(8.0, 9.0)),
                        DrawCommand::LineTo(swf::Point::from_pixels(-8.0, 9.0)),
                    ],
                },
                DrawPath::Stroke {
                    style: &thick_style,
                    is_closed: false,
                    commands: vec![
                        DrawCommand::MoveTo(swf::Point::from_pixels(-6.0, 0.0)),
                        DrawCommand::QuadraticCurveTo {
                            control: swf::Point::from_pixels(0.0, 5.0),
                            anchor: swf::Point::from_pixels(6.0, 0.0),
                        },
                    ],
                },
            ],
            shape_bounds: swf::Rectangle::ZERO,
            edge_bounds: swf::Rectangle::ZERO,
            id: 42,
        };
        let empty = make_empty_bitmap_source();
        backend.register_shape(shape, &empty)
    }

    #[test]
    fn strip_cache_pixel_parity_single_and_multithreaded() {
        let dims = ViewportDimensions {
            width: 64,
            height: 64,
            scale_factor: 1.0,
        };

        for num_threads in [0u16, 2u16] {
            let mut cached = SoftwareRenderBackend::new_with_config(
                RecordingTarget::default(),
                dims,
                num_threads,
                16 * 1024 * 1024,
            );
            let mut uncached = SoftwareRenderBackend::new_with_config(
                RecordingTarget::default(),
                dims,
                num_threads,
                0,
            );

            let shape_c = register_rich_vector_shape(&mut cached);
            let shape_u = register_rich_vector_shape(&mut uncached);

            let matrix = Matrix {
                a: 1.15,
                b: 0.12,
                c: -0.08,
                d: 1.05,
                tx: Twips::from_pixels(30.35),
                ty: Twips::from_pixels(31.75),
            };
            let ct1 = swf::ColorTransform {
                r_multiply: swf::Fixed8::from_f32(0.85),
                g_add: 20,
                ..Default::default()
            };

            let render_once = |backend: &mut SoftwareRenderBackend<RecordingTarget>,
                               shape: &ShapeHandle,
                               ct: swf::ColorTransform|
             -> Vec<u8> {
                let mut cmds = CommandList::new();
                cmds.render_shape(
                    shape.clone(),
                    Transform {
                        matrix,
                        color_transform: ct,
                        ..Default::default()
                    },
                );
                backend.submit_frame(Color::from_rgba(0xFF_18_1A_20), cmds, Vec::new());
                backend.framebuffer.data_as_u8_slice().to_vec()
            };

            // Frame 1: cache miss + replay must be pixel-identical to uncached.
            let px_c1 = render_once(&mut cached, &shape_c, ct1);
            let px_u1 = render_once(&mut uncached, &shape_u, ct1);
            assert_eq!(px_c1, px_u1, "frame 1 parity failed (threads={num_threads})");
            assert_eq!(cached.strip_cache_stats().misses, 3);
            assert_eq!(cached.strip_cache_stats().hits, 0);

            // Frame 2: cache hit + replay must be pixel-identical.
            let px_c2 = render_once(&mut cached, &shape_c, ct1);
            let px_u2 = render_once(&mut uncached, &shape_u, ct1);
            assert_eq!(px_c2, px_u2, "frame 2 parity failed (threads={num_threads})");
            assert_eq!(cached.strip_cache_stats().misses, 3);
            assert_eq!(cached.strip_cache_stats().hits, 3);

            // Frame 3: different ColorTransform reuses the exact same cached strips!
            let ct2 = swf::ColorTransform {
                r_multiply: swf::Fixed8::from_f32(0.5),
                b_add: 80,
                a_multiply: swf::Fixed8::from_f32(0.75),
                ..Default::default()
            };
            let px_c3 = render_once(&mut cached, &shape_c, ct2);
            let px_u3 = render_once(&mut uncached, &shape_u, ct2);
            assert_eq!(px_c3, px_u3, "frame 3 ColorTransform parity failed (threads={num_threads})");
            assert_eq!(cached.strip_cache_stats().misses, 3);
            assert_eq!(cached.strip_cache_stats().hits, 6);
        }
    }

    #[test]
    fn strip_cache_four_pixel_translation_hits_and_matches_uncached() {
        let dims = ViewportDimensions {
            width: 96,
            height: 96,
            scale_factor: 1.0,
        };

        for num_threads in [0u16, 2u16] {
            let mut cached = SoftwareRenderBackend::new_with_config(
                RecordingTarget::default(),
                dims,
                num_threads,
                16 * 1024 * 1024,
            );
            let mut uncached = SoftwareRenderBackend::new_with_config(
                RecordingTarget::default(),
                dims,
                num_threads,
                0,
            );

            let shape_c = register_rich_vector_shape(&mut cached);
            let shape_u = register_rich_vector_shape(&mut uncached);

            let m1 = Matrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                tx: Twips::from_pixels(24.25),
                ty: Twips::from_pixels(40.5),
            };
            // Shift by (+20 px, -12 px): both exact multiples of 4px tile size -> same twip phase!
            let m2 = Matrix {
                tx: Twips::from_pixels(44.25),
                ty: Twips::from_pixels(28.5),
                ..m1
            };

            let mut cmds1 = CommandList::new();
            cmds1.render_shape(shape_c.clone(), Transform { matrix: m1, ..Default::default() });
            cached.submit_frame(Color::BLACK, cmds1, Vec::new());
            assert_eq!(cached.strip_cache_stats().misses, 3);
            assert_eq!(cached.strip_cache_stats().hits, 0);

            let mut cmds2_c = CommandList::new();
            cmds2_c.render_shape(shape_c, Transform { matrix: m2, ..Default::default() });
            cached.submit_frame(Color::BLACK, cmds2_c, Vec::new());

            let mut cmds2_u = CommandList::new();
            cmds2_u.render_shape(shape_u, Transform { matrix: m2, ..Default::default() });
            uncached.submit_frame(Color::BLACK, cmds2_u, Vec::new());

            assert_eq!(
                cached.strip_cache_stats().hits,
                3,
                "4px-aligned translation must hit all 3 draws (threads={num_threads})"
            );
            assert_eq!(cached.strip_cache_stats().misses, 3);
            assert_eq!(
                cached.framebuffer.data_as_u8_slice(),
                uncached.framebuffer.data_as_u8_slice(),
                "shifted strip replay must be pixel-identical (threads={num_threads})"
            );
        }
    }

    #[test]
    fn strip_cache_viewport_straddling_and_offscreen_culling() {
        let dims = ViewportDimensions {
            width: 32,
            height: 32,
            scale_factor: 1.0,
        };
        let mut cached = SoftwareRenderBackend::new_with_config(
            RecordingTarget::default(),
            dims,
            0,
            16 * 1024 * 1024,
        );
        let mut uncached = SoftwareRenderBackend::new_with_config(
            RecordingTarget::default(),
            dims,
            0,
            0,
        );

        let shape_c = register_rich_vector_shape(&mut cached);
        let shape_u = register_rich_vector_shape(&mut uncached);

        // Straddles top-left edge (0, 0).
        let edge_matrix = Matrix::translate(Twips::from_pixels(2.0), Twips::from_pixels(1.5));
        for frame in 0..2 {
            let mut cmds_c = CommandList::new();
            cmds_c.render_shape(
                shape_c.clone(),
                Transform {
                    matrix: edge_matrix,
                    ..Default::default()
                },
            );
            cached.submit_frame(Color::BLACK, cmds_c, Vec::new());

            let mut cmds_u = CommandList::new();
            cmds_u.render_shape(
                shape_u.clone(),
                Transform {
                    matrix: edge_matrix,
                    ..Default::default()
                },
            );
            uncached.submit_frame(Color::BLACK, cmds_u, Vec::new());

            assert_eq!(
                cached.framebuffer.data_as_u8_slice(),
                uncached.framebuffer.data_as_u8_slice(),
                "viewport-straddling parity failed on frame {frame}"
            );
        }
        assert_eq!(cached.strip_cache_stats().misses, 3);
        assert_eq!(cached.strip_cache_stats().hits, 3);

        // Completely offscreen -> culled cleanly.
        let offscreen = Matrix::translate(Twips::from_pixels(120.0), Twips::from_pixels(120.0));
        let mut cmds_off = CommandList::new();
        cmds_off.render_shape(
            shape_c,
            Transform {
                matrix: offscreen,
                ..Default::default()
            },
        );
        cached.submit_frame(Color::BLACK, cmds_off, Vec::new());
        assert_eq!(cached.strip_cache_stats().culled, 3);
        assert!(
            cached
                .framebuffer
                .data_as_u8_slice()
                .chunks_exact(4)
                .all(|px| px == [0, 0, 0, 255])
        );
    }

    #[test]
    fn strip_cache_bypasses_under_vector_mask_without_corrupting_cache() {
        let dims = ViewportDimensions {
            width: 48,
            height: 48,
            scale_factor: 1.0,
        };
        let mut cached = SoftwareRenderBackend::new_with_config(
            RecordingTarget::default(),
            dims,
            0,
            16 * 1024 * 1024,
        );
        let mut uncached = SoftwareRenderBackend::new_with_config(
            RecordingTarget::default(),
            dims,
            0,
            0,
        );

        let shape_c = register_rich_vector_shape(&mut cached);
        let shape_u = register_rich_vector_shape(&mut uncached);
        let center = Matrix::translate(Twips::from_pixels(24.0), Twips::from_pixels(24.0));

        // Frame 1: unclipped (populates strip cache).
        let mut cmds1_c = CommandList::new();
        cmds1_c.render_shape(shape_c.clone(), Transform { matrix: center, ..Default::default() });
        cached.submit_frame(Color::BLACK, cmds1_c, Vec::new());
        assert_eq!(cached.strip_cache_stats().misses, 3);

        // Frame 2: clipped by vector mask (must bypass cache and clip identically to uncached).
        let build_masked = |shape: ShapeHandle| {
            let mut cmds = CommandList::new();
            cmds.push_mask();
            cmds.draw_rect(
                Color::WHITE,
                Matrix::create_box(12.0, 24.0, Twips::from_pixels(18.0), Twips::from_pixels(12.0)),
            );
            cmds.activate_mask();
            cmds.render_shape(shape, Transform { matrix: center, ..Default::default() });
            cmds.deactivate_mask();
            cmds.draw_rect(
                Color::WHITE,
                Matrix::create_box(12.0, 24.0, Twips::from_pixels(18.0), Twips::from_pixels(12.0)),
            );
            cmds.pop_mask();
            cmds
        };
        cached.submit_frame(Color::BLACK, build_masked(shape_c.clone()), Vec::new());
        uncached.submit_frame(Color::BLACK, build_masked(shape_u.clone()), Vec::new());
        assert_eq!(
            cached.framebuffer.data_as_u8_slice(),
            uncached.framebuffer.data_as_u8_slice(),
            "masked draw must match uncached output"
        );
        assert_eq!(cached.strip_cache_stats().hits, 0);

        // Frame 3: unclipped again -> still hits cache cleanly!
        let mut cmds3_c = CommandList::new();
        cmds3_c.render_shape(shape_c, Transform { matrix: center, ..Default::default() });
        cached.submit_frame(Color::BLACK, cmds3_c, Vec::new());

        let mut cmds3_u = CommandList::new();
        cmds3_u.render_shape(shape_u, Transform { matrix: center, ..Default::default() });
        uncached.submit_frame(Color::BLACK, cmds3_u, Vec::new());

        assert_eq!(cached.strip_cache_stats().hits, 3);
        assert_eq!(
            cached.framebuffer.data_as_u8_slice(),
            uncached.framebuffer.data_as_u8_slice()
        );
    }

    #[test]
    fn strip_cache_enforces_memory_budget_and_clears_on_trim_memory() {
        let dims = ViewportDimensions {
            width: 64,
            height: 64,
            scale_factor: 1.0,
        };
        // Tiny 8 KB cache so inserting several distinct scales triggers LRU eviction.
        let budget = 8 * 1024;
        let mut backend = SoftwareRenderBackend::new_with_config(
            RecordingTarget::default(),
            dims,
            0,
            budget,
        );
        let shape = register_rich_vector_shape(&mut backend);

        for i in 0..12 {
            let scale = 0.5 + (i as f32) * 0.1;
            let mut cmds = CommandList::new();
            cmds.render_shape(
                shape.clone(),
                Transform {
                    matrix: Matrix {
                        a: scale,
                        d: scale,
                        tx: Twips::from_pixels(32.0),
                        ty: Twips::from_pixels(32.0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            backend.submit_frame(Color::BLACK, cmds, Vec::new());
        }

        let stats = backend.strip_cache_stats();
        assert!(stats.evictions > 0, "expected LRU evictions under tight budget");
        assert!(
            stats.cached_bytes <= budget,
            "cached_bytes ({}) must not exceed budget ({})",
            stats.cached_bytes,
            budget
        );
        assert!(stats.entries > 0);

        backend.trim_memory();
        let after_trim = backend.strip_cache_stats();
        assert_eq!(after_trim.entries, 0);
        assert_eq!(after_trim.cached_bytes, 0);
    }
}
