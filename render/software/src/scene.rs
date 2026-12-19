use crate::bitmap::{as_software_texture, transform_pixmap_region};
use crate::dirty::{
    DirtyRect, screen_bounds_for_bitmap, screen_bounds_for_shape, screen_bounds_for_unit_rect,
};
use crate::shape::{
    SoftwareDraw, SoftwareFillStyle, as_software_shape, build_gradient, color_to_alpha_color,
    compute_stroke_width, make_stroke, matrix_to_affine, raw_color_to_alpha_color,
};
use crate::strip_cache::{StripCache, StripLookup};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion, PixelSnapping};
use ruffle_render::commands::{CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::lines::{emulate_line, emulate_line_rect};
use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use std::sync::Arc;
use swf::{BlendMode as SwfBlendMode, Color, ColorTransform, Fixed8};
use vello_common::paint::{Tint, TintMode};
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::kurbo::{Affine, BezPath, Rect, Shape as _};
use vello_cpu::peniko::{
    BlendMode, Compose, Extend, Fill, ImageQuality, ImageSampler, Mix,
};
use vello_cpu::{Image, ImageSource, Mask, Pixmap, RenderContext, RenderSettings, Resources};

enum MaskEntry {
    /// Collecting mask geometry in device space between `PushMask` and `ActivateMask`.
    Building(BezPath),
    /// Clip layer is active on the `RenderContext`.
    Active,
    /// Skipping mask-clear geometry between `DeactivateMask` and `PopMask`.
    Clearing,
}

/// Executes a Ruffle [`CommandList`] into a [`vello_cpu::RenderContext`].
pub struct SceneExecutor<'a> {
    ctx: &'a mut RenderContext,
    resources: &'a mut Resources,
    strip_cache: Option<&'a mut StripCache>,
    aliasing_threshold: Option<u8>,
    mask_stack: Vec<MaskEntry>,
    open_layers: usize,
    /// Number of active vector clip layers (`push_clip_layer`). When `> 0`, the strip cache
    /// is bypassed so `vello_cpu` can clip path strips directly against the active clip stack.
    active_clips: usize,
    /// Nested masks encountered while already building/clearing a mask are skipped cleanly.
    nested_mask_skips: u32,
    /// Optional tile-aligned dirty rect; non-mask draws outside this rect are culled.
    dirty_clip: Option<DirtyRect>,
    /// Number of top-level/nested draw commands skipped due to `dirty_clip`.
    culled_draws: u64,
}

impl<'a> SceneExecutor<'a> {
    pub fn new(
        ctx: &'a mut RenderContext,
        resources: &'a mut Resources,
        strip_cache: Option<&'a mut StripCache>,
        aliasing_threshold: Option<u8>,
        dirty_clip: Option<DirtyRect>,
    ) -> Self {
        Self {
            ctx,
            resources,
            strip_cache,
            aliasing_threshold,
            mask_stack: Vec::new(),
            open_layers: 0,
            active_clips: 0,
            nested_mask_skips: 0,
            dirty_clip,
            culled_draws: 0,
        }
    }

    /// Ensures any unclosed clip/blend layers are popped before rasterization and returns the
    /// number of draws culled against `dirty_clip`.
    pub fn finish(mut self) -> u64 {
        while self.open_layers > 0 {
            self.ctx.pop_layer();
            self.open_layers -= 1;
        }
        self.culled_draws
    }

    #[inline]
    fn is_building_mask(&self) -> bool {
        matches!(self.mask_stack.last(), Some(MaskEntry::Building(_)))
    }

    #[inline]
    fn is_clearing_mask(&self) -> bool {
        matches!(self.mask_stack.last(), Some(MaskEntry::Clearing))
    }

    fn append_mask_path(&mut self, path: &BezPath, affine: Affine) {
        if let Some(MaskEntry::Building(mask_path)) = self.mask_stack.last_mut() {
            for el in path.elements() {
                mask_path.push(affine * *el);
            }
        }
    }

    fn set_bitmap_paint(
        &mut self,
        pixmap: Arc<Pixmap>,
        region: Option<PixelRegion>,
        smoothed: bool,
        repeating: bool,
        paint_transform: Affine,
        ct: &ColorTransform,
    ) -> bool {
        let quality = if smoothed {
            ImageQuality::Medium
        } else {
            ImageQuality::Low
        };
        let extend = if repeating {
            Extend::Repeat
        } else {
            Extend::Pad
        };

        let no_adds = ct.r_add == 0 && ct.g_add == 0 && ct.b_add == 0 && ct.a_add == 0;
        let rm = ct.r_multiply.to_f32();
        let gm = ct.g_multiply.to_f32();
        let bm = ct.b_multiply.to_f32();
        let am = ct.a_multiply.to_f32();

        if ct == &ColorTransform::IDENTITY {
            self.ctx.reset_tint();
            self.ctx.set_paint_transform(paint_transform);
            let sampler = ImageSampler::new().with_extend(extend).with_quality(quality);
            self.ctx.set_paint(Image {
                image: ImageSource::Pixmap(pixmap),
                sampler,
            });
        } else if no_adds
            && ct.r_multiply == Fixed8::ONE
            && ct.g_multiply == Fixed8::ONE
            && ct.b_multiply == Fixed8::ONE
            && (0.0..=1.0).contains(&am)
        {
            if am <= 0.0 {
                return false;
            }
            self.ctx.reset_tint();
            self.ctx.set_paint_transform(paint_transform);
            let sampler = ImageSampler::new()
                .with_extend(extend)
                .with_quality(quality)
                .with_alpha(am);
            self.ctx.set_paint(Image {
                image: ImageSource::Pixmap(pixmap),
                sampler,
            });
        } else if no_adds
            && (0.0..=1.0).contains(&rm)
            && (0.0..=1.0).contains(&gm)
            && (0.0..=1.0).contains(&bm)
            && (0.0..=1.0).contains(&am)
        {
            if am <= 0.0 {
                return false;
            }
            self.ctx.set_tint(Some(Tint {
                color: AlphaColor::<Srgb>::new([rm, gm, bm, am]),
                mode: TintMode::Multiply,
            }));
            self.ctx.set_paint_transform(paint_transform);
            let sampler = ImageSampler::new().with_extend(extend).with_quality(quality);
            self.ctx.set_paint(Image {
                image: ImageSource::Pixmap(pixmap),
                sampler,
            });
        } else {
            // General ColorTransform (additive offsets, overbright mults, or negative tint).
            let full = PixelRegion::for_whole_size(
                u32::from(pixmap.width()),
                u32::from(pixmap.height()),
            );
            let effective_region = region.unwrap_or(full);
            let Some(transformed) = transform_pixmap_region(&pixmap, effective_region, ct) else {
                return false;
            };
            self.ctx.reset_tint();
            // When `region` was cropped, the transformed pixmap already starts at (0, 0).
            let effective_paint = if region.is_some() {
                Affine::IDENTITY
            } else {
                paint_transform
            };
            self.ctx.set_paint_transform(effective_paint);
            let sampler = ImageSampler::new().with_extend(extend).with_quality(quality);
            self.ctx.set_paint(Image {
                image: ImageSource::Pixmap(Arc::new(transformed)),
                sampler,
            });
        }
        true
    }

    fn apply_fill_style(
        &mut self,
        style: &SoftwareFillStyle,
        base_paint_transform: Affine,
        ct: &ColorTransform,
    ) -> bool {
        match style {
            SoftwareFillStyle::Color(color) => {
                let c = color_to_alpha_color(*color, ct);
                if c.components[3] <= 0.0 {
                    return false;
                }
                self.ctx.reset_tint();
                self.ctx.reset_paint_transform();
                self.ctx.set_paint(c);
                true
            }
            SoftwareFillStyle::Gradient {
                kind,
                matrix,
                spread,
                linear_rgb,
                stops,
            } => {
                self.ctx.reset_tint();
                self.ctx.set_paint_transform(base_paint_transform * *matrix);
                let grad = build_gradient(*kind, *spread, *linear_rgb, stops, ct);
                self.ctx.set_paint(grad);
                true
            }
            SoftwareFillStyle::Bitmap {
                handle,
                matrix,
                smoothed,
                repeating,
            } => {
                let Some(tex) = as_software_texture(handle) else {
                    return false;
                };
                let pixmap = tex.pixmap();
                self.set_bitmap_paint(
                    pixmap,
                    None,
                    *smoothed,
                    *repeating,
                    base_paint_transform * *matrix,
                    ct,
                )
            }
        }
    }
}

impl CommandHandler for SceneExecutor<'_> {
    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        mut transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        if self.is_clearing_mask() {
            return;
        }
        pixel_snapping.apply(&mut transform.matrix);
        let affine = matrix_to_affine(&transform.matrix);
        let w = f64::from(region.width());
        let h = f64::from(region.height());
        if w <= 0.0 || h <= 0.0 {
            return;
        }

        if self.is_building_mask() {
            let rect_path = Rect::new(0.0, 0.0, w, h).to_path(0.1);
            self.append_mask_path(&rect_path, affine);
            return;
        }

        if let Some(dirty) = self.dirty_clip {
            let bounds = screen_bounds_for_bitmap(
                &transform.matrix,
                region,
                self.ctx.width(),
                self.ctx.height(),
            );
            if bounds.is_none_or(|b| !b.intersects(dirty)) {
                self.culled_draws += 1;
                return;
            }
        }

        let Some(tex) = as_software_texture(&bitmap) else {
            return;
        };
        let pixmap = tex.pixmap();
        let paint_tx = if region.x_min == 0 && region.y_min == 0 {
            Affine::IDENTITY
        } else {
            Affine::translate((-f64::from(region.x_min), -f64::from(region.y_min)))
        };

        if !self.set_bitmap_paint(
            pixmap,
            Some(region),
            smoothing,
            false,
            paint_tx,
            &transform.color_transform,
        ) {
            return;
        }

        self.ctx.set_transform(affine);
        self.ctx.set_fill_rule(Fill::NonZero);
        self.ctx.fill_rect(&Rect::new(0.0, 0.0, w, h));
        self.ctx.reset_tint();
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, transform: Transform) {
        let Some(tex) = as_software_texture(&bitmap) else {
            return;
        };
        let pixmap = tex.pixmap();
        let region = PixelRegion::for_whole_size(
            u32::from(pixmap.width()),
            u32::from(pixmap.height()),
        );
        self.render_bitmap(bitmap, transform, true, PixelSnapping::Never, region);
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        if self.is_clearing_mask() {
            return;
        }
        let Some(shape) = as_software_shape(&shape) else {
            return;
        };
        let affine = matrix_to_affine(&transform.matrix);

        if self.is_building_mask() {
            // Flash masks use filled shape outlines only; strokes are ignored.
            for draw in &shape.draws {
                if let SoftwareDraw::Fill { path, .. } = draw {
                    self.append_mask_path(path, affine);
                }
            }
            return;
        }

        let scene_w = self.ctx.width();
        let scene_h = self.ctx.height();
        if let Some(dirty) = self.dirty_clip {
            let bounds = screen_bounds_for_shape(shape, &transform.matrix, scene_w, scene_h);
            if bounds.is_none_or(|b| !b.intersects(dirty)) {
                self.culled_draws += 1;
                return;
            }
        }

        let ct = &transform.color_transform;
        for (draw_index, draw) in shape.draws.iter().enumerate() {
            match draw {
                SoftwareDraw::Fill {
                    path,
                    bbox,
                    fill_rule,
                    style,
                } => {
                    if !self.apply_fill_style(style, Affine::IDENTITY, ct) {
                        continue;
                    }
                    if self.active_clips == 0
                        && let Some(cache) = self.strip_cache.as_deref_mut()
                    {
                        match cache.get_or_generate_fill(
                            shape.id,
                            draw_index as u32,
                            path,
                            *bbox,
                            *fill_rule,
                            &transform.matrix,
                            affine,
                            scene_w,
                            scene_h,
                            self.aliasing_threshold,
                        ) {
                            StripLookup::Culled => continue,
                            StripLookup::Replay {
                                strips,
                                alphas,
                                shift,
                            } => {
                                self.ctx.set_transform(affine);
                                self.ctx.fill_cached_strips(strips, alphas, shift);
                                continue;
                            }
                            StripLookup::Bypass => {}
                        }
                    }
                    self.ctx.set_transform(affine);
                    self.ctx.set_fill_rule(*fill_rule);
                    self.ctx.fill_path(path);
                }
                SoftwareDraw::Stroke {
                    path,
                    bbox,
                    width_px,
                    start_cap,
                    end_cap,
                    join,
                    miter_limit,
                    scale_x,
                    scale_y,
                    style,
                } => {
                    let (eff_width, in_device_space) =
                        compute_stroke_width(&transform.matrix, *width_px, *scale_x, *scale_y);
                    let base_paint_tx = if in_device_space {
                        affine
                    } else {
                        Affine::IDENTITY
                    };
                    if !self.apply_fill_style(style, base_paint_tx, ct) {
                        continue;
                    }
                    let stroke = make_stroke(eff_width, *start_cap, *end_cap, *join, *miter_limit);

                    if self.active_clips == 0
                        && let Some(cache) = self.strip_cache.as_deref_mut()
                    {
                        match cache.get_or_generate_stroke(
                            shape.id,
                            draw_index as u32,
                            path,
                            *bbox,
                            &stroke,
                            in_device_space,
                            &transform.matrix,
                            affine,
                            scene_w,
                            scene_h,
                            self.aliasing_threshold,
                        ) {
                            StripLookup::Culled => continue,
                            StripLookup::Replay {
                                strips,
                                alphas,
                                shift,
                            } => {
                                self.ctx.set_transform(if in_device_space {
                                    Affine::IDENTITY
                                } else {
                                    affine
                                });
                                self.ctx.fill_cached_strips(strips, alphas, shift);
                                continue;
                            }
                            StripLookup::Bypass => {}
                        }
                    }

                    self.ctx.set_stroke(stroke);
                    if in_device_space {
                        let mut device_path = path.clone();
                        device_path.apply_affine(affine);
                        self.ctx.set_transform(Affine::IDENTITY);
                        self.ctx.stroke_path(&device_path);
                    } else {
                        self.ctx.set_transform(affine);
                        self.ctx.stroke_path(path);
                    }
                }
            }
        }
        self.ctx.reset_tint();
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        if self.is_clearing_mask() || self.is_building_mask() {
            return;
        }
        let w = self.ctx.width();
        let h = self.ctx.height();
        if w == 0 || h == 0 {
            return;
        }

        // Rasterize the mask into a single-threaded scratch pixmap (fast for localized UI masks).
        let mut mask_ctx = RenderContext::new_with(
            w,
            h,
            RenderSettings {
                level: self.ctx.render_settings().level,
                num_threads: 0,
            },
        );
        let mut mask_exec = SceneExecutor::new(
            &mut mask_ctx,
            self.resources,
            None,
            self.aliasing_threshold,
            None,
        );
        mask_commands.execute(&mut mask_exec);
        mask_exec.finish();
        mask_ctx.flush();

        let mut mask_pixmap = Pixmap::new(w, h);
        mask_ctx.render(&mut mask_pixmap, self.resources);
        let mask = Mask::new_alpha(&mask_pixmap);

        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.push_mask_layer(mask);
        self.open_layers += 1;
        maskee_commands.execute(self);
        self.ctx.pop_layer();
        self.open_layers -= 1;
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        if self.is_clearing_mask() {
            return;
        }
        let affine = matrix_to_affine(&matrix);
        if self.is_building_mask() {
            let rect_path = Rect::new(0.0, 0.0, 1.0, 1.0).to_path(0.1);
            self.append_mask_path(&rect_path, affine);
            return;
        }
        if color.a == 0 {
            return;
        }
        if let Some(dirty) = self.dirty_clip {
            let bounds =
                screen_bounds_for_unit_rect(&matrix, self.ctx.width(), self.ctx.height());
            if bounds.is_none_or(|b| !b.intersects(dirty)) {
                self.culled_draws += 1;
                return;
            }
        }
        self.ctx.reset_tint();
        self.ctx.reset_paint_transform();
        self.ctx.set_transform(affine);
        self.ctx.set_fill_rule(Fill::NonZero);
        self.ctx.set_paint(raw_color_to_alpha_color(color));
        self.ctx.fill_rect(&Rect::new(0.0, 0.0, 1.0, 1.0));
    }

    fn draw_line(&mut self, color: Color, matrix: Matrix) {
        emulate_line(self, color, matrix);
    }

    fn draw_line_rect(&mut self, color: Color, matrix: Matrix) {
        emulate_line_rect(self, color, matrix);
    }

    fn push_mask(&mut self) {
        if self.is_building_mask() || self.is_clearing_mask() {
            self.nested_mask_skips += 1;
            return;
        }
        self.mask_stack.push(MaskEntry::Building(BezPath::new()));
    }

    fn activate_mask(&mut self) {
        if self.nested_mask_skips > 0 {
            self.nested_mask_skips -= 1;
            return;
        }
        if let Some(MaskEntry::Building(mask_path)) = self.mask_stack.pop() {
            self.ctx.set_transform(Affine::IDENTITY);
            self.ctx.set_fill_rule(Fill::NonZero);
            self.ctx.push_clip_layer(&mask_path);
            self.open_layers += 1;
            self.active_clips += 1;
            self.mask_stack.push(MaskEntry::Active);
        }
    }

    fn deactivate_mask(&mut self) {
        if self.is_building_mask() || self.is_clearing_mask() {
            self.nested_mask_skips += 1;
            return;
        }
        if matches!(self.mask_stack.last(), Some(MaskEntry::Active)) {
            self.mask_stack.pop();
            if self.open_layers > 0 {
                self.ctx.pop_layer();
                self.open_layers -= 1;
            }
            self.active_clips = self.active_clips.saturating_sub(1);
            self.mask_stack.push(MaskEntry::Clearing);
        }
    }

    fn pop_mask(&mut self) {
        if self.nested_mask_skips > 0 {
            self.nested_mask_skips -= 1;
            return;
        }
        match self.mask_stack.pop() {
            Some(MaskEntry::Clearing) => {}
            Some(MaskEntry::Active) => {
                if self.open_layers > 0 {
                    self.ctx.pop_layer();
                    self.open_layers -= 1;
                }
                self.active_clips = self.active_clips.saturating_sub(1);
            }
            Some(MaskEntry::Building(_)) | None => {}
        }
    }

    fn blend(&mut self, commands: CommandList, blend_mode: RenderBlendMode) {
        if self.is_clearing_mask() {
            return;
        }
        if self.is_building_mask() {
            commands.execute(self);
            return;
        }

        let vello_blend = match blend_mode {
            RenderBlendMode::Builtin(mode) => map_swf_blend_mode(mode),
            RenderBlendMode::Shader(_) => None,
        };

        if let Some(blend) = vello_blend {
            self.ctx.set_transform(Affine::IDENTITY);
            self.ctx.push_blend_layer(blend);
            self.open_layers += 1;
            commands.execute(self);
            self.ctx.pop_layer();
            self.open_layers -= 1;
        } else {
            commands.execute(self);
        }
    }
}

fn map_swf_blend_mode(mode: SwfBlendMode) -> Option<BlendMode> {
    match mode {
        SwfBlendMode::Normal => None,
        SwfBlendMode::Layer => Some(BlendMode::new(Mix::Normal, Compose::SrcOver)),
        SwfBlendMode::Multiply => Some(BlendMode::new(Mix::Multiply, Compose::SrcOver)),
        SwfBlendMode::Screen => Some(BlendMode::new(Mix::Screen, Compose::SrcOver)),
        SwfBlendMode::Lighten => Some(BlendMode::new(Mix::Lighten, Compose::SrcOver)),
        SwfBlendMode::Darken => Some(BlendMode::new(Mix::Darken, Compose::SrcOver)),
        SwfBlendMode::Difference | SwfBlendMode::Subtract => {
            Some(BlendMode::new(Mix::Difference, Compose::SrcOver))
        }
        SwfBlendMode::Add => Some(BlendMode::new(Mix::Normal, Compose::Plus)),
        SwfBlendMode::Invert => Some(BlendMode::new(Mix::Exclusion, Compose::SrcOver)),
        SwfBlendMode::Alpha => Some(BlendMode::new(Mix::Normal, Compose::DestIn)),
        SwfBlendMode::Erase => Some(BlendMode::new(Mix::Normal, Compose::DestOut)),
        SwfBlendMode::Overlay => Some(BlendMode::new(Mix::Overlay, Compose::SrcOver)),
        SwfBlendMode::HardLight => Some(BlendMode::new(Mix::HardLight, Compose::SrcOver)),
    }
}
