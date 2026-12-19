// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(feature = "multithreading")]
pub(crate) mod multi_threaded;
pub(crate) mod single_threaded;

use crate::RasterizerSettings;
use crate::kurbo::{Affine, BezPath, Rect, Stroke};
use crate::peniko::{BlendMode, Fill};
use alloc::sync::Arc;
use core::fmt::Debug;
use vello_common::encode::EncodedPaint;
use vello_common::filter::FilterData;
use vello_common::mask::Mask;
use vello_common::paint::{ImageResolver, Paint};
use vello_common::pixmap::PixmapMut;
use vello_common::strip::Strip;
use vello_common::strip_generator::StripStorage;

/// Appends pre-rasterized `src_strips` and `src_alphas` into `dst`, offsetting strip coordinates
/// by tile-aligned `shift` and rebasing every strip's `alpha_idx` onto `dst.alphas`.
pub(crate) fn append_shifted_strips(
    src_strips: &[Strip],
    src_alphas: &[u8],
    shift: (i32, i32),
    dst: &mut StripStorage,
) {
    if src_strips.len() < 2 {
        return;
    }
    let alpha_base = dst.alphas.len() as u32;
    dst.alphas.extend_from_slice(src_alphas);
    dst.strips.reserve(src_strips.len());
    for &(mut strip) in src_strips {
        if strip.is_sentinel() {
            if strip.y != u16::MAX {
                strip.y = (i32::from(strip.y) + shift.1).clamp(0, i32::from(u16::MAX)) as u16;
            }
        } else {
            strip.x = (i32::from(strip.x) + shift.0).clamp(0, i32::from(u16::MAX)) as u16;
            strip.y = (i32::from(strip.y) + shift.1).clamp(0, i32::from(u16::MAX)) as u16;
        }
        strip.set_alpha_idx(strip.alpha_idx() + alpha_base);
        dst.strips.push(strip);
    }
}

pub(crate) trait Dispatcher: Debug + Send {
    fn has_layers(&self) -> bool;
    fn fill_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        paint: Paint,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
    );
    fn stroke_path(
        &mut self,
        path: &BezPath,
        stroke: &Stroke,
        transform: Affine,
        paint: Paint,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
    );
    /// Fill a pixel-aligned rectangle with the current paint.
    fn fill_rect_fast(
        &mut self,
        rect: &Rect,
        paint: Paint,
        blend_mode: BlendMode,
        mask: Option<Mask>,
    );
    /// Replay pre-rasterized strips and alpha coverage shifted by a tile-aligned `(dx, dy)`.
    fn fill_cached_strips(
        &mut self,
        strips: Arc<[Strip]>,
        alphas: Arc<[u8]>,
        shift: (i32, i32),
        paint: Paint,
        blend_mode: BlendMode,
        mask: Option<Mask>,
    );
    fn push_clip_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    );
    fn push_clip_rect(&mut self, rect: &Rect);
    fn pop_clip(&mut self);
    fn push_layer(
        &mut self,
        clip_path: Option<&BezPath>,
        fill_rule: Fill,
        clip_transform: Affine,
        blend_mode: BlendMode,
        opacity: f32,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
        filter_data: Option<FilterData>,
    );
    fn pop_layer(&mut self);
    fn reset(&mut self, width: u16, height: u16);
    fn flush(&mut self);
    fn rasterize(
        &self,
        target: PixmapMut<'_>,
        scene_width: u16,
        scene_height: u16,
        settings: RasterizerSettings,
        encoded_paints: &[EncodedPaint],
        image_resolver: &dyn ImageResolver,
    );
    fn is_multi_threaded(&self) -> bool;
}
