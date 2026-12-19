//! Cross-frame dirty-rectangle tracker for [`crate::SoftwareRenderBackend`].
//!
//! Compares top-level Ruffle [`CommandList`] entries between frames using lossless draw
//! fingerprints (shape ID, live bitmap texture generation, exact transform & `ColorTransform`),
//! enabling:
//! - **Zero-work identical frames** (`DirtyPlan::Clean`) when nothing visible changed.
//! - **Tile-aligned partial redraw** (`DirtyPlan::Partial(DirtyRect)`) that culls unaffected
//!   draws and rasterizes only the changed region via `vello_cpu`'s `RasterizerSettings::offset`.

use crate::bitmap::as_software_texture;
use crate::shape::{SoftwareShape, as_software_shape};
use ruffle_render::bitmap::{BitmapHandle, PixelRegion};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::Transform;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash as _, Hasher as _};
use swf::{BlendMode as SwfBlendMode, Color, ColorTransform};
use vello_cpu::kurbo::{Point, Rect};

/// Tile alignment size matching `vello_common::tile::Tile::{WIDTH, HEIGHT}`.
const TILE_SIZE: u16 = 4;

/// Conservative pixel expansion around changed bounds for analytic AA, subpixel rounding, and caps.
const DIRTY_PAD_PX: f64 = 4.0;

/// If the dirty rect covers at least this percentage of the viewport, do a normal full render.
const FULL_REDRAW_AREA_PCT: u64 = 75;

/// Tile-aligned screen-space dirty rectangle (`0 <= x0 < x1 <= scene_w`, `0 <= y0 < y1 <= scene_h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRect {
    pub x0: u16,
    pub y0: u16,
    pub x1: u16,
    pub y1: u16,
}

impl DirtyRect {
    pub fn from_screen_bounds(
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        scene_w: u16,
        scene_h: u16,
    ) -> Option<Self> {
        if scene_w == 0 || scene_h == 0 {
            return None;
        }
        if !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
        {
            return Some(Self {
                x0: 0,
                y0: 0,
                x1: scene_w,
                y1: scene_h,
            });
        }
        let fx0 = (min_x - DIRTY_PAD_PX).floor();
        let fy0 = (min_y - DIRTY_PAD_PX).floor();
        let fx1 = (max_x + DIRTY_PAD_PX).ceil();
        let fy1 = (max_y + DIRTY_PAD_PX).ceil();
        if fx1 <= 0.0 || fy1 <= 0.0 || fx0 >= f64::from(scene_w) || fy0 >= f64::from(scene_h) {
            return None;
        }
        let raw_x0 = (fx0.max(0.0) as u16).min(scene_w);
        let raw_y0 = (fy0.max(0.0) as u16).min(scene_h);
        let raw_x1 = (fx1.min(f64::from(scene_w)) as u16).min(scene_w);
        let raw_y1 = (fy1.min(f64::from(scene_h)) as u16).min(scene_h);
        let x0 = (raw_x0 / TILE_SIZE) * TILE_SIZE;
        let y0 = (raw_y0 / TILE_SIZE) * TILE_SIZE;
        let x1 = raw_x1.div_ceil(TILE_SIZE).saturating_mul(TILE_SIZE).min(scene_w);
        let y1 = raw_y1.div_ceil(TILE_SIZE).saturating_mul(TILE_SIZE).min(scene_h);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some(Self { x0, y0, x1, y1 })
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }

    #[inline]
    pub fn width(self) -> u16 {
        self.x1 - self.x0
    }

    #[inline]
    pub fn height(self) -> u16 {
        self.y1 - self.y0
    }

    #[inline]
    pub fn area(self) -> u64 {
        u64::from(self.width()) * u64::from(self.height())
    }
}

/// Decision for how to rasterize the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirtyPlan {
    /// Identical visible scene to previous frame — skip rasterization and upload entirely.
    Clean,
    /// Only the tile-aligned sub-rect changed — cull unaffected draws and rasterize only this rect.
    Partial(DirtyRect),
    /// Full-viewport rasterization required (first frame, resize, clear change, or >= 75% dirty).
    Full,
}

/// Cumulative statistics for partial redraw diagnostics and tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartialRedrawStats {
    pub clean_frames: u64,
    pub partial_frames: u64,
    pub full_frames: u64,
    pub culled_draws: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TrackedItem {
    fingerprint: u64,
    bounds: Option<DirtyRect>,
}

/// Resolves whether dirty-rect partial redraw is enabled (`RUFFLE_PARTIAL_REDRAW=0` disables).
pub fn default_partial_redraw_enabled() -> bool {
    std::env::var("RUFFLE_PARTIAL_REDRAW").map_or(true, |v| v.trim() != "0")
}

pub struct DirtyTracker {
    enabled: bool,
    valid: bool,
    prev_size: (u16, u16),
    prev_clear: Color,
    prev_quality: StageQuality,
    prev_items: Vec<TrackedItem>,
    scratch_items: Vec<TrackedItem>,
    stats: PartialRedrawStats,
}

impl DirtyTracker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            valid: false,
            prev_size: (0, 0),
            prev_clear: Color::TRANSPARENT,
            prev_quality: StageQuality::High,
            prev_items: Vec::new(),
            scratch_items: Vec::new(),
            stats: PartialRedrawStats::default(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.invalidate();
        }
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
        self.prev_items.clear();
    }

    pub fn record_culled_draws(&mut self, count: u64) {
        self.stats.culled_draws += count;
    }

    pub fn stats(&self) -> PartialRedrawStats {
        self.stats
    }

    /// Computes whether the incoming frame is clean, partially dirty, or requires a full redraw,
    /// and updates the stored frame snapshot for the next frame.
    pub fn plan_frame(
        &mut self,
        w: u16,
        h: u16,
        clear: Color,
        quality: StageQuality,
        commands: &CommandList,
        has_prev_framebuffer: bool,
    ) -> DirtyPlan {
        if !self.enabled || w == 0 || h == 0 {
            self.valid = false;
            self.stats.full_frames += 1;
            return DirtyPlan::Full;
        }

        self.scratch_items.clear();
        collect_tracked_items(&commands.commands, w, h, &mut self.scratch_items);

        let can_diff = self.valid
            && has_prev_framebuffer
            && self.prev_size == (w, h)
            && self.prev_clear == clear
            && self.prev_quality == quality;

        let plan = if !can_diff {
            DirtyPlan::Full
        } else {
            diff_items(&self.prev_items, &self.scratch_items, w, h)
        };

        std::mem::swap(&mut self.prev_items, &mut self.scratch_items);
        self.prev_size = (w, h);
        self.prev_clear = clear;
        self.prev_quality = quality;
        self.valid = true;

        match plan {
            DirtyPlan::Clean => self.stats.clean_frames += 1,
            DirtyPlan::Partial(_) => self.stats.partial_frames += 1,
            DirtyPlan::Full => self.stats.full_frames += 1,
        }
        plan
    }
}

fn diff_items(prev: &[TrackedItem], curr: &[TrackedItem], w: u16, h: u16) -> DirtyPlan {
    let mut prefix = 0usize;
    let min_len = prev.len().min(curr.len());
    while prefix < min_len && prev[prefix] == curr[prefix] {
        prefix += 1;
    }
    if prefix == prev.len() && prefix == curr.len() {
        return DirtyPlan::Clean;
    }

    let mut prev_end = prev.len();
    let mut curr_end = curr.len();
    while prev_end > prefix && curr_end > prefix && prev[prev_end - 1] == curr[curr_end - 1] {
        prev_end -= 1;
        curr_end -= 1;
    }

    let mut dirty: Option<DirtyRect> = None;
    let union_opt = |acc: &mut Option<DirtyRect>, b: Option<DirtyRect>| {
        if let Some(r) = b {
            *acc = Some(match *acc {
                Some(existing) => existing.union(r),
                None => r,
            });
        }
    };

    if prev_end - prefix == curr_end - prefix {
        for i in prefix..prev_end {
            if prev[i] != curr[i] {
                union_opt(&mut dirty, prev[i].bounds);
                union_opt(&mut dirty, curr[i].bounds);
            }
        }
    } else {
        for item in &prev[prefix..prev_end] {
            union_opt(&mut dirty, item.bounds);
        }
        for item in &curr[prefix..curr_end] {
            union_opt(&mut dirty, item.bounds);
        }
    }

    let Some(rect) = dirty else {
        return DirtyPlan::Clean;
    };

    let full_area = u64::from(w) * u64::from(h);
    if full_area == 0 || rect.area().saturating_mul(100) >= full_area * FULL_REDRAW_AREA_PCT {
        DirtyPlan::Full
    } else {
        DirtyPlan::Partial(rect)
    }
}

fn collect_tracked_items(commands: &[Command], w: u16, h: u16, out: &mut Vec<TrackedItem>) {
    let mut i = 0usize;
    while i < commands.len() {
        match &commands[i] {
            Command::PushMask => {
                // Group the entire top-level PushMask..PopMask block as one tracked item so
                // any change to either the mask or its clipped content dirties the block bounds.
                let mut depth = 1u32;
                let mut hasher = DefaultHasher::new();
                0xA1u8.hash(&mut hasher);
                let mut bounds: Option<DirtyRect> = None;
                i += 1;
                while i < commands.len() && depth > 0 {
                    match &commands[i] {
                        Command::PushMask => {
                            depth += 1;
                            0xA1u8.hash(&mut hasher);
                        }
                        Command::PopMask => {
                            depth -= 1;
                            0xA4u8.hash(&mut hasher);
                        }
                        other => {
                            let b = hash_command(other, w, h, &mut hasher);
                            if let Some(r) = b {
                                bounds = Some(bounds.map_or(r, |acc| acc.union(r)));
                            }
                        }
                    }
                    i += 1;
                }
                out.push(TrackedItem {
                    fingerprint: hasher.finish(),
                    bounds,
                });
            }
            cmd => {
                let mut hasher = DefaultHasher::new();
                let bounds = hash_command(cmd, w, h, &mut hasher);
                out.push(TrackedItem {
                    fingerprint: hasher.finish(),
                    bounds,
                });
                i += 1;
            }
        }
    }
}

fn hash_command(
    cmd: &Command,
    w: u16,
    h: u16,
    hasher: &mut DefaultHasher,
) -> Option<DirtyRect> {
    match cmd {
        Command::RenderShape { shape, transform } => {
            1u8.hash(hasher);
            hash_transform(transform, hasher);
            if let Some(s) = as_software_shape(shape) {
                s.id.hash(hasher);
                for bmp in &s.bitmap_handles {
                    hash_bitmap_handle(bmp, hasher);
                }
                screen_bounds_for_shape(s, &transform.matrix, w, h)
            } else {
                0u64.hash(hasher);
                None
            }
        }
        Command::RenderBitmap {
            bitmap,
            transform,
            smoothing,
            pixel_snapping,
            region,
        } => {
            2u8.hash(hasher);
            hash_bitmap_handle(bitmap, hasher);
            let mut matrix = transform.matrix;
            pixel_snapping.apply(&mut matrix);
            hash_matrix(&matrix, hasher);
            hash_color_transform(&transform.color_transform, hasher);
            smoothing.hash(hasher);
            (*pixel_snapping as u8).hash(hasher);
            region.x_min.hash(hasher);
            region.y_min.hash(hasher);
            region.x_max.hash(hasher);
            region.y_max.hash(hasher);
            screen_bounds_for_bitmap(&matrix, *region, w, h)
        }
        Command::RenderStage3D { bitmap, transform } => {
            3u8.hash(hasher);
            hash_bitmap_handle(bitmap, hasher);
            hash_transform(transform, hasher);
            if let Some(tex) = as_software_texture(bitmap) {
                let px = tex.pixmap();
                let region = PixelRegion::for_whole_size(u32::from(px.width()), u32::from(px.height()));
                screen_bounds_for_bitmap(&transform.matrix, region, w, h)
            } else {
                None
            }
        }
        Command::DrawRect { color, matrix } => {
            4u8.hash(hasher);
            hash_color(*color, hasher);
            hash_matrix(matrix, hasher);
            screen_bounds_for_unit_rect(matrix, w, h)
        }
        Command::DrawLine { color, matrix } => {
            5u8.hash(hasher);
            hash_color(*color, hasher);
            hash_matrix(matrix, hasher);
            screen_bounds_for_rect(Rect::new(0.0, -1.0, 1.0, 1.0), matrix, 2.0, w, h)
        }
        Command::DrawLineRect { color, matrix } => {
            6u8.hash(hasher);
            hash_color(*color, hasher);
            hash_matrix(matrix, hasher);
            screen_bounds_for_rect(Rect::new(0.0, 0.0, 1.0, 1.0), matrix, 2.0, w, h)
        }
        Command::Blend(commands, blend_mode) => {
            7u8.hash(hasher);
            match blend_mode {
                RenderBlendMode::Builtin(mode) => {
                    0u8.hash(hasher);
                    blend_mode_tag(*mode).hash(hasher);
                }
                RenderBlendMode::Shader(_) => {
                    1u8.hash(hasher);
                }
            }
            let mut bounds: Option<DirtyRect> = None;
            for child in &commands.commands {
                if let Some(r) = hash_command(child, w, h, hasher) {
                    bounds = Some(bounds.map_or(r, |acc| acc.union(r)));
                }
            }
            bounds
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => {
            8u8.hash(hasher);
            let mut bounds: Option<DirtyRect> = None;
            for child in &maskee_commands.commands {
                if let Some(r) = hash_command(child, w, h, hasher) {
                    bounds = Some(bounds.map_or(r, |acc| acc.union(r)));
                }
            }
            0xFFu8.hash(hasher);
            for child in &mask_commands.commands {
                let _ = hash_command(child, w, h, hasher);
            }
            bounds
        }
        Command::PushMask => {
            0xA1u8.hash(hasher);
            None
        }
        Command::ActivateMask => {
            0xA2u8.hash(hasher);
            None
        }
        Command::DeactivateMask => {
            0xA3u8.hash(hasher);
            None
        }
        Command::PopMask => {
            0xA4u8.hash(hasher);
            None
        }
    }
}

pub fn screen_bounds_for_shape(
    shape: &SoftwareShape,
    matrix: &Matrix,
    scene_w: u16,
    scene_h: u16,
) -> Option<DirtyRect> {
    let bbox = shape.overall_bbox?;
    let local = Rect::new(
        bbox.x0 - shape.max_local_stroke_pad,
        bbox.y0 - shape.max_local_stroke_pad,
        bbox.x1 + shape.max_local_stroke_pad,
        bbox.y1 + shape.max_local_stroke_pad,
    );
    screen_bounds_for_rect(local, matrix, shape.max_device_stroke_pad, scene_w, scene_h)
}

pub fn screen_bounds_for_bitmap(
    matrix: &Matrix,
    region: PixelRegion,
    scene_w: u16,
    scene_h: u16,
) -> Option<DirtyRect> {
    let w = f64::from(region.width());
    let h = f64::from(region.height());
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    screen_bounds_for_rect(Rect::new(0.0, 0.0, w, h), matrix, 1.0, scene_w, scene_h)
}

pub fn screen_bounds_for_unit_rect(
    matrix: &Matrix,
    scene_w: u16,
    scene_h: u16,
) -> Option<DirtyRect> {
    screen_bounds_for_rect(Rect::new(0.0, 0.0, 1.0, 1.0), matrix, 1.0, scene_w, scene_h)
}

fn screen_bounds_for_rect(
    local: Rect,
    matrix: &Matrix,
    device_pad: f64,
    scene_w: u16,
    scene_h: u16,
) -> Option<DirtyRect> {
    let a = f64::from(matrix.a);
    let b = f64::from(matrix.b);
    let c = f64::from(matrix.c);
    let d = f64::from(matrix.d);
    let tx = matrix.tx.to_pixels();
    let ty = matrix.ty.to_pixels();
    let corners = [
        Point::new(local.x0, local.y0),
        Point::new(local.x1, local.y0),
        Point::new(local.x0, local.y1),
        Point::new(local.x1, local.y1),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in corners {
        let sx = a * p.x + c * p.y + tx;
        let sy = b * p.x + d * p.y + ty;
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
    }
    DirtyRect::from_screen_bounds(
        min_x - device_pad,
        min_y - device_pad,
        max_x + device_pad,
        max_y + device_pad,
        scene_w,
        scene_h,
    )
}

#[inline]
fn canonical_f32(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn hash_matrix(m: &Matrix, hasher: &mut DefaultHasher) {
    canonical_f32(m.a).hash(hasher);
    canonical_f32(m.b).hash(hasher);
    canonical_f32(m.c).hash(hasher);
    canonical_f32(m.d).hash(hasher);
    m.tx.get().hash(hasher);
    m.ty.get().hash(hasher);
}

fn hash_color_transform(ct: &ColorTransform, hasher: &mut DefaultHasher) {
    ct.r_multiply.get().hash(hasher);
    ct.g_multiply.get().hash(hasher);
    ct.b_multiply.get().hash(hasher);
    ct.a_multiply.get().hash(hasher);
    ct.r_add.hash(hasher);
    ct.g_add.hash(hasher);
    ct.b_add.hash(hasher);
    ct.a_add.hash(hasher);
}

fn hash_transform(t: &Transform, hasher: &mut DefaultHasher) {
    hash_matrix(&t.matrix, hasher);
    hash_color_transform(&t.color_transform, hasher);
}

fn hash_color(c: Color, hasher: &mut DefaultHasher) {
    c.r.hash(hasher);
    c.g.hash(hasher);
    c.b.hash(hasher);
    c.a.hash(hasher);
}

fn hash_bitmap_handle(handle: &BitmapHandle, hasher: &mut DefaultHasher) {
    if let Some(tex) = as_software_texture(handle) {
        tex.id().hash(hasher);
        tex.generation().hash(hasher);
    } else {
        0u64.hash(hasher);
    }
}

fn blend_mode_tag(mode: SwfBlendMode) -> u8 {
    match mode {
        SwfBlendMode::Normal => 0,
        SwfBlendMode::Layer => 1,
        SwfBlendMode::Multiply => 2,
        SwfBlendMode::Screen => 3,
        SwfBlendMode::Lighten => 4,
        SwfBlendMode::Darken => 5,
        SwfBlendMode::Difference => 6,
        SwfBlendMode::Add => 7,
        SwfBlendMode::Subtract => 8,
        SwfBlendMode::Invert => 9,
        SwfBlendMode::Alpha => 10,
        SwfBlendMode::Erase => 11,
        SwfBlendMode::Overlay => 12,
        SwfBlendMode::HardLight => 13,
    }
}
