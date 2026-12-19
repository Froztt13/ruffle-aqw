//! Cross-frame sparse-strip cache for [`crate::SoftwareRenderBackend`].
//!
//! Static and translating Flash vector fills and strokes reuse their pre-flattened
//! `(Arc<[Strip]>, Arc<[u8]>)` analytic AA coverage across frames, skipping Bézier flattening,
//! stroke expansion, tile binning, and strip generation on cache hits.

use std::collections::HashMap;
use std::sync::Arc;
use vello_common::strip::Strip;
use vello_common::strip_generator::{GenerationMode, StripGenerator, StripStorage};
use vello_cpu::Level;
use vello_cpu::kurbo::{Affine, BezPath, Join, Point, Rect, Stroke};
use vello_cpu::peniko::Fill;

/// Default strip cache memory budget in megabytes (`RUFFLE_STRIP_CACHE_MB` overrides; `0` disables).
pub const DEFAULT_STRIP_CACHE_MB: usize = 64;

/// Hard upper bound on distinct cached entries to avoid hash-table bloat from tiny 1-strip shapes.
const MAX_STRIP_CACHE_ENTRIES: usize = 65_536;

/// Evict entries not drawn for more than this many frames (~12.5 s at 24 FPS).
const EVICT_UNUSED_FRAMES: u64 = 300;

/// Skip caching individual shapes whose transformed bounding box exceeds this pixel dimension.
const MAX_CACHED_SHAPE_DIM: u16 = 2048;

/// `vello_common::tile::Tile::WIDTH` and `Tile::HEIGHT` are both 4 pixels.
const TILE_SIZE: i32 = 4;

/// Flash twips per 4-pixel tile (`4 px * 20 twips/px = 80 twips`).
const TWIPS_PER_TILE: i32 = 80;

/// Safety margin (in pixels) added around path bounding boxes for analytic AA and rounding.
const AA_BBOX_MARGIN_PX: f64 = 2.0;

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
struct StripCacheKey {
    shape_id: u64,
    draw_index: u32,
    /// Lossless canonical `f32` bits of `(a, b, c, d)` linear transform components.
    a_bits: u32,
    b_bits: u32,
    c_bits: u32,
    d_bits: u32,
    /// When `viewport == (0, 0)`: `(tx_twips.rem_euclid(80), ty_twips.rem_euclid(80))` in `0..80`,
    /// allowing reuse at any 4-pixel tile shift inside the viewport.
    /// When `viewport != (0, 0)`: exact `(tx_twips, ty_twips)` for static shapes clipped to `viewport`.
    pos_x: i32,
    pos_y: i32,
    /// `(0, 0)` for tight-bbox translatable entries; `(scene_w, scene_h)` for viewport-clipped entries.
    viewport: (u16, u16),
    /// Stroke width quantized to 1/16 px (`0` for fills).
    stroke_width_q: u16,
    /// `true` for device-space strokes (hairlines / non-scaling strokes), `false` for fills and local strokes.
    device_stroke: bool,
    /// `Option<u8>` aliasing threshold packed as `0` for `None` or `1 + t` for `Some(t)`.
    aliasing_key: u16,
}

#[derive(Clone)]
struct CachedStripEntry {
    strips: Arc<[Strip]>,
    alphas: Arc<[u8]>,
    /// Tile-aligned local origin offset (multiples of `TILE_SIZE = 4`) subtracted during generation.
    origin_x: i32,
    origin_y: i32,
    bytes: usize,
    last_used_frame: u64,
}

/// Outcome of attempting to serve a draw from [`StripCache`].
pub enum StripLookup {
    /// Draw is completely outside the viewport and can be skipped cleanly.
    Culled,
    /// Draw can be replayed via `RenderContext::fill_cached_strips(strips, alphas, shift)`.
    Replay {
        strips: Arc<[Strip]>,
        alphas: Arc<[u8]>,
        shift: (i32, i32),
    },
    /// Cache disabled or draw ineligible (oversized / degenerate); caller should draw directly.
    Bypass,
}

/// Cumulative and current strip cache statistics for diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct StripCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bypassed: u64,
    pub culled: u64,
    pub evictions: u64,
    pub entries: usize,
    pub cached_bytes: usize,
    pub max_bytes: usize,
}

/// Resolves the strip cache byte budget from `RUFFLE_STRIP_CACHE_MB` (default 64 MB; `0` disables).
pub fn default_strip_cache_bytes() -> usize {
    if let Ok(val) = std::env::var("RUFFLE_STRIP_CACHE_MB")
        && let Ok(mb) = val.trim().parse::<usize>()
    {
        return mb.saturating_mul(1024 * 1024);
    }
    DEFAULT_STRIP_CACHE_MB * 1024 * 1024
}

/// Cross-frame LRU cache storing pre-rasterized sparse strips and alpha coverage arrays.
pub struct StripCache {
    level: Level,
    max_bytes: usize,
    max_entries: usize,
    entries: HashMap<StripCacheKey, CachedStripEntry>,
    cached_bytes: usize,
    frame_index: u64,
    /// Reusable scratch generator and storage for cache misses (avoids per-miss allocations).
    generator: StripGenerator,
    storage: StripStorage,
    hits: u64,
    misses: u64,
    bypassed: u64,
    culled: u64,
    evictions: u64,
}

impl StripCache {
    pub fn new(level: Level, max_bytes: usize) -> Self {
        Self::with_limits(level, max_bytes, MAX_STRIP_CACHE_ENTRIES)
    }

    pub fn with_limits(level: Level, max_bytes: usize, max_entries: usize) -> Self {
        Self {
            level,
            max_bytes,
            max_entries,
            entries: HashMap::new(),
            cached_bytes: 0,
            frame_index: 0,
            generator: StripGenerator::new(1, 1, level),
            storage: StripStorage::new(GenerationMode::Append),
            hits: 0,
            misses: 0,
            bypassed: 0,
            culled: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0 && self.max_entries > 0
    }

    /// Advances the frame counter at the start of `submit_frame`.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Enforces memory/entry caps and periodically sweeps stale entries at the end of `submit_frame`.
    pub fn end_frame(&mut self) {
        if !self.is_enabled() || self.entries.is_empty() {
            return;
        }
        // Periodic age sweep every 60 frames (~2.5 s at 24 FPS) to reclaim departed room/player art.
        if self.frame_index.is_multiple_of(60) {
            let cutoff = self.frame_index.saturating_sub(EVICT_UNUSED_FRAMES);
            let mut removed_bytes = 0usize;
            let mut removed_count = 0u64;
            self.entries.retain(|_, entry| {
                if entry.last_used_frame < cutoff {
                    removed_bytes += entry.bytes;
                    removed_count += 1;
                    false
                } else {
                    true
                }
            });
            self.cached_bytes = self.cached_bytes.saturating_sub(removed_bytes);
            self.evictions += removed_count;
        }

        if self.cached_bytes > self.max_bytes || self.entries.len() > self.max_entries {
            self.evict_lru_to_target();
        }
    }

    /// Releases all cached strips immediately (called on `trim_memory()`).
    pub fn clear(&mut self) {
        self.evictions += self.entries.len() as u64;
        self.entries.clear();
        self.cached_bytes = 0;
        self.storage.clear();
        self.storage.strips.shrink_to_fit();
        self.storage.alphas.shrink_to_fit();
    }

    pub fn stats(&self) -> StripCacheStats {
        StripCacheStats {
            hits: self.hits,
            misses: self.misses,
            bypassed: self.bypassed,
            culled: self.culled,
            evictions: self.evictions,
            entries: self.entries.len(),
            cached_bytes: self.cached_bytes,
            max_bytes: self.max_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_generate_fill(
        &mut self,
        shape_id: u64,
        draw_index: u32,
        path: &BezPath,
        local_bbox: Rect,
        fill_rule: Fill,
        matrix: &ruffle_render::matrix::Matrix,
        affine: Affine,
        scene_w: u16,
        scene_h: u16,
        aliasing_threshold: Option<u8>,
    ) -> StripLookup {
        if !self.is_enabled() || local_bbox.is_zero_area() {
            self.bypassed += 1;
            return StripLookup::Bypass;
        }

        let plan = match plan_placement(
            local_bbox,
            matrix,
            scene_w,
            scene_h,
            0.0,
            false,
            1.0,
        ) {
            PlacementPlan::Culled => {
                self.culled += 1;
                return StripLookup::Culled;
            }
            PlacementPlan::Bypass => {
                self.bypassed += 1;
                return StripLookup::Bypass;
            }
            PlacementPlan::Ready(plan) => plan,
        };

        let key = make_key(
            shape_id,
            draw_index,
            matrix,
            &plan,
            0,
            false,
            aliasing_threshold,
        );

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_frame = self.frame_index;
            self.hits += 1;
            let shift = if plan.viewport_clipped {
                (0, 0)
            } else {
                (plan.tile_shift_x + entry.origin_x, plan.tile_shift_y + entry.origin_y)
            };
            return StripLookup::Replay {
                strips: Arc::clone(&entry.strips),
                alphas: Arc::clone(&entry.alphas),
                shift,
            };
        }

        self.misses += 1;
        let (gen_w, gen_h, gen_affine) = if plan.viewport_clipped {
            (scene_w, scene_h, affine)
        } else {
            let local_tx = f64::from(plan.phase_twips_x) / 20.0 - f64::from(plan.origin_x);
            let local_ty = f64::from(plan.phase_twips_y) / 20.0 - f64::from(plan.origin_y);
            let local_affine = Affine::new([
                f64::from(matrix.a),
                f64::from(matrix.b),
                f64::from(matrix.c),
                f64::from(matrix.d),
                local_tx,
                local_ty,
            ]);
            (plan.gen_w, plan.gen_h, local_affine)
        };

        let (strips, alphas) = self.rasterize_fill(gen_w, gen_h, path, fill_rule, gen_affine, aliasing_threshold);
        let shift = if plan.viewport_clipped {
            (0, 0)
        } else {
            (plan.tile_shift_x + plan.origin_x, plan.tile_shift_y + plan.origin_y)
        };
        self.insert_entry(key, strips.clone(), alphas.clone(), plan.origin_x, plan.origin_y);
        StripLookup::Replay {
            strips,
            alphas,
            shift,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_generate_stroke(
        &mut self,
        shape_id: u64,
        draw_index: u32,
        path: &BezPath,
        local_bbox: Rect,
        stroke: &Stroke,
        in_device_space: bool,
        matrix: &ruffle_render::matrix::Matrix,
        affine: Affine,
        scene_w: u16,
        scene_h: u16,
        aliasing_threshold: Option<u8>,
    ) -> StripLookup {
        if !self.is_enabled() {
            self.bypassed += 1;
            return StripLookup::Bypass;
        }

        let miter_pad = if stroke.join == Join::Miter {
            stroke.miter_limit.clamp(1.5, 8.0)
        } else {
            1.5
        };

        let plan = match plan_placement(
            local_bbox,
            matrix,
            scene_w,
            scene_h,
            stroke.width,
            in_device_space,
            miter_pad,
        ) {
            PlacementPlan::Culled => {
                self.culled += 1;
                return StripLookup::Culled;
            }
            PlacementPlan::Bypass => {
                self.bypassed += 1;
                return StripLookup::Bypass;
            }
            PlacementPlan::Ready(plan) => plan,
        };

        let stroke_width_q = (stroke.width * 16.0).round().clamp(1.0, f64::from(u16::MAX)) as u16;
        let key = make_key(
            shape_id,
            draw_index,
            matrix,
            &plan,
            stroke_width_q,
            in_device_space,
            aliasing_threshold,
        );

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_frame = self.frame_index;
            self.hits += 1;
            let shift = if plan.viewport_clipped {
                (0, 0)
            } else {
                (plan.tile_shift_x + entry.origin_x, plan.tile_shift_y + entry.origin_y)
            };
            return StripLookup::Replay {
                strips: Arc::clone(&entry.strips),
                alphas: Arc::clone(&entry.alphas),
                shift,
            };
        }

        self.misses += 1;
        let (gen_w, gen_h, gen_affine) = if plan.viewport_clipped {
            (scene_w, scene_h, affine)
        } else {
            let local_tx = f64::from(plan.phase_twips_x) / 20.0 - f64::from(plan.origin_x);
            let local_ty = f64::from(plan.phase_twips_y) / 20.0 - f64::from(plan.origin_y);
            let local_affine = Affine::new([
                f64::from(matrix.a),
                f64::from(matrix.b),
                f64::from(matrix.c),
                f64::from(matrix.d),
                local_tx,
                local_ty,
            ]);
            (plan.gen_w, plan.gen_h, local_affine)
        };

        let (strips, alphas) = self.rasterize_stroke(
            gen_w,
            gen_h,
            path,
            stroke,
            in_device_space,
            gen_affine,
            aliasing_threshold,
        );
        let shift = if plan.viewport_clipped {
            (0, 0)
        } else {
            (plan.tile_shift_x + plan.origin_x, plan.tile_shift_y + plan.origin_y)
        };
        self.insert_entry(key, strips.clone(), alphas.clone(), plan.origin_x, plan.origin_y);
        StripLookup::Replay {
            strips,
            alphas,
            shift,
        }
    }

    fn rasterize_fill(
        &mut self,
        w: u16,
        h: u16,
        path: &BezPath,
        fill_rule: Fill,
        affine: Affine,
        aliasing_threshold: Option<u8>,
    ) -> (Arc<[Strip]>, Arc<[u8]>) {
        self.prepare_generator(w, h);
        self.generator.generate_filled_path(
            path.iter(),
            fill_rule,
            affine,
            aliasing_threshold,
            &mut self.storage,
            None,
        );
        let strips: Arc<[Strip]> = Arc::from(self.storage.strips.as_slice());
        let alphas: Arc<[u8]> = Arc::from(self.storage.alphas.as_slice());
        (strips, alphas)
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_stroke(
        &mut self,
        w: u16,
        h: u16,
        path: &BezPath,
        stroke: &Stroke,
        in_device_space: bool,
        affine: Affine,
        aliasing_threshold: Option<u8>,
    ) -> (Arc<[Strip]>, Arc<[u8]>) {
        self.prepare_generator(w, h);
        if in_device_space {
            let mut device_path = path.clone();
            device_path.apply_affine(affine);
            self.generator.generate_stroked_path(
                device_path.iter(),
                stroke,
                Affine::IDENTITY,
                aliasing_threshold,
                &mut self.storage,
                None,
            );
        } else {
            self.generator.generate_stroked_path(
                path.iter(),
                stroke,
                affine,
                aliasing_threshold,
                &mut self.storage,
                None,
            );
        }
        let strips: Arc<[Strip]> = Arc::from(self.storage.strips.as_slice());
        let alphas: Arc<[u8]> = Arc::from(self.storage.alphas.as_slice());
        (strips, alphas)
    }

    fn prepare_generator(&mut self, w: u16, h: u16) {
        if self.generator.width() != w || self.generator.height() != h {
            self.generator = StripGenerator::new(w, h, self.level);
        }
        self.storage.clear();
        self.storage.set_generation_mode(GenerationMode::Append);
    }

    fn insert_entry(
        &mut self,
        key: StripCacheKey,
        strips: Arc<[Strip]>,
        alphas: Arc<[u8]>,
        origin_x: i32,
        origin_y: i32,
    ) {
        let bytes = strips.len() * std::mem::size_of::<Strip>()
            + alphas.len()
            + std::mem::size_of::<StripCacheKey>()
            + std::mem::size_of::<CachedStripEntry>()
            + 32;
        if bytes > self.max_bytes / 4 {
            // Single entry exceeds 25% of total budget — skip storing so it doesn't evict the whole cache.
            return;
        }
        let entry = CachedStripEntry {
            strips,
            alphas,
            origin_x,
            origin_y,
            bytes,
            last_used_frame: self.frame_index,
        };
        if let Some(prev) = self.entries.insert(key, entry) {
            self.cached_bytes = self.cached_bytes.saturating_sub(prev.bytes);
        }
        self.cached_bytes += bytes;
    }

    fn evict_lru_to_target(&mut self) {
        let target_bytes = (self.max_bytes * 3) / 4;
        let target_entries = (self.max_entries * 3) / 4;

        let mut order: Vec<(u64, StripCacheKey)> = self
            .entries
            .iter()
            .map(|(k, v)| (v.last_used_frame, *k))
            .collect();
        order.sort_unstable_by_key(|(frame, _)| *frame);

        for (_, key) in order {
            if self.cached_bytes <= target_bytes && self.entries.len() <= target_entries {
                break;
            }
            if let Some(removed) = self.entries.remove(&key) {
                self.cached_bytes = self.cached_bytes.saturating_sub(removed.bytes);
                self.evictions += 1;
            }
        }
    }
}

struct ReadyPlan {
    viewport_clipped: bool,
    tile_shift_x: i32,
    tile_shift_y: i32,
    phase_twips_x: i32,
    phase_twips_y: i32,
    origin_x: i32,
    origin_y: i32,
    gen_w: u16,
    gen_h: u16,
}

enum PlacementPlan {
    Culled,
    Bypass,
    Ready(ReadyPlan),
}

fn plan_placement(
    local_bbox: Rect,
    matrix: &ruffle_render::matrix::Matrix,
    scene_w: u16,
    scene_h: u16,
    stroke_width: f64,
    in_device_space: bool,
    miter_pad: f64,
) -> PlacementPlan {
    let a = f64::from(matrix.a);
    let b = f64::from(matrix.b);
    let c = f64::from(matrix.c);
    let d = f64::from(matrix.d);
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return PlacementPlan::Bypass;
    }

    // Expand local bbox for local-space strokes before applying the linear matrix.
    let local_pad = if stroke_width > 0.0 && !in_device_space {
        stroke_width * 0.5 * miter_pad
    } else {
        0.0
    };
    let x0 = local_bbox.x0 - local_pad;
    let y0 = local_bbox.y0 - local_pad;
    let x1 = local_bbox.x1 + local_pad;
    let y1 = local_bbox.y1 + local_pad;

    let tx_twips = matrix.tx.get();
    let ty_twips = matrix.ty.get();
    let tile_shift_x = tx_twips.div_euclid(TWIPS_PER_TILE) * TILE_SIZE;
    let tile_shift_y = ty_twips.div_euclid(TWIPS_PER_TILE) * TILE_SIZE;
    let phase_twips_x = tx_twips.rem_euclid(TWIPS_PER_TILE);
    let phase_twips_y = ty_twips.rem_euclid(TWIPS_PER_TILE);
    let phase_px_x = f64::from(phase_twips_x) / 20.0;
    let phase_px_y = f64::from(phase_twips_y) / 20.0;

    let corners = [
        Point::new(x0, y0),
        Point::new(x1, y0),
        Point::new(x0, y1),
        Point::new(x1, y1),
    ];

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in corners {
        let px = a * p.x + c * p.y + phase_px_x;
        let py = b * p.x + d * p.y + phase_px_y;
        min_x = min_x.min(px);
        min_y = min_y.min(py);
        max_x = max_x.max(px);
        max_y = max_y.max(py);
    }

    let device_pad = if stroke_width > 0.0 && in_device_space {
        stroke_width * 0.5 * miter_pad + AA_BBOX_MARGIN_PX
    } else {
        AA_BBOX_MARGIN_PX
    };
    min_x -= device_pad;
    min_y -= device_pad;
    max_x += device_pad;
    max_y += device_pad;

    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return PlacementPlan::Bypass;
    }

    let origin_x = (min_x.floor() as i32).div_euclid(TILE_SIZE) * TILE_SIZE;
    let origin_y = (min_y.floor() as i32).div_euclid(TILE_SIZE) * TILE_SIZE;
    let end_x = ((max_x.ceil() as i32) + TILE_SIZE - 1).div_euclid(TILE_SIZE) * TILE_SIZE;
    let end_y = ((max_y.ceil() as i32) + TILE_SIZE - 1).div_euclid(TILE_SIZE) * TILE_SIZE;
    let gen_w = end_x - origin_x;
    let gen_h = end_y - origin_y;
    if gen_w <= 0 || gen_h <= 0 {
        return PlacementPlan::Culled;
    }

    let screen_x0 = tile_shift_x + origin_x;
    let screen_y0 = tile_shift_y + origin_y;
    let screen_x1 = screen_x0.saturating_add(gen_w);
    let screen_y1 = screen_y0.saturating_add(gen_h);

    // Completely outside viewport -> safe zero-cost cull!
    if screen_x1 <= 0
        || screen_y1 <= 0
        || screen_x0 >= i32::from(scene_w)
        || screen_y0 >= i32::from(scene_h)
    {
        return PlacementPlan::Culled;
    }

    // Fast translatable path: fits cleanly inside `[0..scene_w, 0..scene_h]` after shifting.
    if screen_x0 >= 0
        && screen_y0 >= 0
        && screen_x1 <= i32::from(scene_w)
        && screen_y1 <= i32::from(scene_h)
        && gen_w <= i32::from(MAX_CACHED_SHAPE_DIM)
        && gen_h <= i32::from(MAX_CACHED_SHAPE_DIM)
    {
        return PlacementPlan::Ready(ReadyPlan {
            viewport_clipped: false,
            tile_shift_x,
            tile_shift_y,
            phase_twips_x,
            phase_twips_y,
            origin_x,
            origin_y,
            gen_w: gen_w as u16,
            gen_h: gen_h as u16,
        });
    }

    // Straddles viewport edge (e.g. wide static map background): cache directly clipped to viewport.
    if scene_w <= MAX_CACHED_SHAPE_DIM && scene_h <= MAX_CACHED_SHAPE_DIM {
        return PlacementPlan::Ready(ReadyPlan {
            viewport_clipped: true,
            tile_shift_x: 0,
            tile_shift_y: 0,
            phase_twips_x,
            phase_twips_y,
            origin_x: 0,
            origin_y: 0,
            gen_w: scene_w,
            gen_h: scene_h,
        });
    }

    PlacementPlan::Bypass
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn make_key(
    shape_id: u64,
    draw_index: u32,
    matrix: &ruffle_render::matrix::Matrix,
    plan: &ReadyPlan,
    stroke_width_q: u16,
    device_stroke: bool,
    aliasing_threshold: Option<u8>,
) -> StripCacheKey {
    let (pos_x, pos_y, viewport) = if plan.viewport_clipped {
        (matrix.tx.get(), matrix.ty.get(), (plan.gen_w, plan.gen_h))
    } else {
        (plan.phase_twips_x, plan.phase_twips_y, (0, 0))
    };
    StripCacheKey {
        shape_id,
        draw_index,
        a_bits: canonical_f32_bits(matrix.a),
        b_bits: canonical_f32_bits(matrix.b),
        c_bits: canonical_f32_bits(matrix.c),
        d_bits: canonical_f32_bits(matrix.d),
        pos_x,
        pos_y,
        viewport,
        stroke_width_q,
        device_stroke,
        aliasing_key: aliasing_threshold.map_or(0, |t| u16::from(t) + 1),
    }
}
