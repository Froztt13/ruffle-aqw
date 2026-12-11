//! AQW build: batched cacheAsBitmap redraws with filters.
//!
//! Every animated object with a glow/blur/drop shadow (glowing AQW gear, skill effects) is
//! redrawn into its cached texture every frame: drawing its content, then each filter step
//! (blur passes, glow) as separate render passes. Crowds and skill bursts redraw 60-130 such
//! objects per frame, each 5-9 passes. Here objects with the same kind of filter chain are
//! drawn side by side into an atlas page instead (`surface::draw_into_slots`), each filter step
//! runs once per page for all of them (`filters::batch`), and each object's slot is then copied
//! into its own cached texture. The texels are the same as the per-object path: a slot is
//! drawn like the object's own texture (moved by whole pixels, clipped to the slot), and the
//! filter passes clamp their samples to the slot as the sampler clamped them to the texture.
//!
//! Only for: a transparent background, contents without blends/alpha masks/Stage3D (leaf), and
//! filters that are all blurs, glows or drop shadows. Everything else, and objects referring to
//! a cached object still waiting in a batch, keeps the per-object path (a batch is drawn first
//! when something refers to one of its objects). `RUFFLE_NO_CACHE_BATCH` turns this off.

use crate::filters::batch::{MAX_SLOTS, Slot, SlotGlow};
use crate::surface::{LayerRect, can_batch_in_slot};
use ruffle_render::backend::BitmapCacheEntry;
use ruffle_render::commands::{Command, CommandList};
use ruffle_render::filters::Filter;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PAGE_WIDTH: u32 = crate::packing::MAX_WIDTH;
pub const PAGE_MAX_HEIGHT: u32 = crate::packing::MAX_HEIGHT;

/// Kinds of filter steps in a chain (pages hold objects with the same chain).
const BLUR: u8 = 0;
const GLOW: u8 = 1;
const SHADOW: u8 = 2;

static ENABLED: AtomicBool = AtomicBool::new(true);

/// AQW build: turns batching on or off at runtime (for A/B comparisons in the same scene).
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    static ENV_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ENABLED.load(Ordering::Relaxed)
        && !*ENV_OFF.get_or_init(|| std::env::var_os("RUFFLE_NO_CACHE_BATCH").is_some())
}

fn key(handle: &ruffle_render::bitmap::BitmapHandle) -> usize {
    Arc::as_ptr(&handle.0) as *const () as usize
}

/// The filter chain of `entry` if it can be batched (see the module docs).
pub fn signature(entry: &BitmapCacheEntry, width: u32, height: u32) -> Option<Vec<u8>> {
    if !enabled()
        || entry.filters.is_empty()
        || entry.clear.a != 0
        || width == 0
        || height == 0
        || width > PAGE_WIDTH
        || height > PAGE_MAX_HEIGHT
        // Turu: allow slot-batchable containers with inner blends (except Shader/Alpha/Erase).
        || !can_batch_in_slot(&entry.commands)
    {
        return None;
    }
    entry
        .filters
        .iter()
        .map(|filter| match filter {
            Filter::BlurFilter(_) => Some(BLUR),
            Filter::GlowFilter(_) => Some(GLOW),
            Filter::DropShadowFilter(_) => Some(SHADOW),
            _ => None,
        })
        .collect()
}

/// Cached objects waiting to be drawn, grouped by filter chain.
#[derive(Default)]
pub struct CacheBatch {
    groups: Vec<(Vec<u8>, Vec<(BitmapCacheEntry, (u32, u32))>)>,
    pending: HashSet<usize>,
    count: usize,
}

impl CacheBatch {
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn add(&mut self, signature: Vec<u8>, entry: BitmapCacheEntry, size: (u32, u32)) {
        self.pending.insert(key(&entry.handle));
        self.count += 1;
        if let Some((_, entries)) = self.groups.iter_mut().find(|(s, _)| *s == signature) {
            entries.push((entry, size));
        } else {
            self.groups.push((signature, vec![(entry, size)]));
        }
    }

    /// Whether `commands` draw a cached object that's still waiting here.
    pub fn references_pending(&self, commands: &CommandList) -> bool {
        fn refers(commands: &[Command], pending: &HashSet<usize>) -> bool {
            commands.iter().any(|command| match command {
                Command::RenderBitmap { bitmap, .. } | Command::RenderStage3D { bitmap, .. } => {
                    pending.contains(&key(bitmap))
                }
                Command::Blend(list, _) => refers(&list.commands, pending),
                Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => {
                    refers(&maskee_commands.commands, pending)
                        || refers(&mask_commands.commands, pending)
                }
                _ => false,
            })
        }
        !self.pending.is_empty() && refers(&commands.commands, &self.pending)
    }

    pub fn take(&mut self) -> Vec<(Vec<u8>, Vec<(BitmapCacheEntry, (u32, u32))>)> {
        self.pending.clear();
        self.count = 0;
        std::mem::take(&mut self.groups)
    }
}

/// Packs the next objects (from the start of `sizes`) into a page (see `crate::packing`).
/// Returns the page size and the slots (one per packed object, in order).
pub fn pack(sizes: &[(u32, u32)]) -> ((u32, u32), Vec<Slot>) {
    let (_, page, positions) = crate::packing::pack(sizes, MAX_SLOTS);
    let slots = positions
        .into_iter()
        .zip(sizes)
        .map(|((x, y), &(width, height))| Slot {
            x,
            y,
            width,
            height,
        })
        .collect();
    (page, slots)
}

pub fn layer_rect(slot: &Slot) -> LayerRect {
    LayerRect {
        x: slot.x,
        y: slot.y,
        width: slot.width,
        height: slot.height,
    }
}

/// The glow step arguments of filter `filter` (a glow or drop shadow) of one slot.
pub fn glow_step(filter: &Filter) -> (swf::GlowFilter, (f32, f32)) {
    match filter {
        Filter::GlowFilter(glow) => (glow.clone(), (0.0, 0.0)),
        Filter::DropShadowFilter(shadow) => {
            // As `DropShadowFilter::apply`.
            let distance = shadow.distance.to_f32();
            let angle = shadow.angle.to_f32();
            let x = angle.cos() * distance;
            let y = angle.sin() * distance;
            (shadow.inner_glow_filter(), (-x, -y))
        }
        _ => unreachable!("only glows and drop shadows have a glow step"),
    }
}

pub fn is_blur_step(kind: u8) -> bool {
    kind == BLUR
}

pub fn slot_glows<'a>(
    slots: &[Slot],
    glows: &'a [(swf::GlowFilter, (f32, f32))],
) -> Vec<SlotGlow<'a>> {
    slots
        .iter()
        .zip(glows)
        .map(|(slot, (filter, blur_offset))| SlotGlow {
            slot: *slot,
            filter,
            blur_offset: *blur_offset,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl};
    use ruffle_render::commands::RenderBlendMode;
    use ruffle_render::matrix::Matrix;
    use ruffle_render::transform::Transform;

    #[derive(Debug)]
    struct DummyBitmap;
    impl BitmapHandleImpl for DummyBitmap {}

    fn dummy_entry(commands: CommandList, filters: Vec<Filter>) -> BitmapCacheEntry {
        BitmapCacheEntry {
            handle: BitmapHandle(Arc::new(DummyBitmap)),
            commands,
            clear: swf::Color {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            },
            filters,
            fresh: true,
            ancestors: Vec::new(),
        }
    }

    fn glow_filter() -> Filter {
        Filter::GlowFilter(swf::GlowFilter {
            color: swf::Color::WHITE,
            blur_x: swf::Fixed16::from_f32(4.0),
            blur_y: swf::Fixed16::from_f32(4.0),
            strength: swf::Fixed8::from_f32(1.0),
            flags: swf::GlowFilterFlags::from_passes(1),
        })
    }

    fn blur_filter() -> Filter {
        Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(4.0),
            blur_y: swf::Fixed16::from_f32(4.0),
            flags: swf::BlurFilterFlags::from_passes(1),
        })
    }

    #[test]
    fn signature_accepts_filtered_containers_with_supported_inner_blends() {
        let mut layer_sub = CommandList::new();
        layer_sub.commands.push(Command::Blend(
            CommandList::new(),
            RenderBlendMode::Builtin(swf::BlendMode::Overlay),
        ));
        layer_sub.commands.push(Command::Blend(
            CommandList::new(),
            RenderBlendMode::Builtin(swf::BlendMode::Multiply),
        ));

        let mut cmds = CommandList::new();
        cmds.commands.push(Command::DrawRect {
            color: swf::Color::WHITE,
            matrix: Matrix::IDENTITY,
        });
        cmds.commands.push(Command::Blend(
            layer_sub,
            RenderBlendMode::Builtin(swf::BlendMode::Layer),
        ));

        let entry = dummy_entry(cmds, vec![glow_filter(), blur_filter()]);
        assert_eq!(signature(&entry, 64, 64), Some(vec![GLOW, BLUR]));
    }

    #[test]
    fn signature_rejects_unsafe_blends_alpha_mask_and_stage3d() {
        for mode in [swf::BlendMode::Erase, swf::BlendMode::Alpha] {
            let mut inner = CommandList::new();
            inner.commands.push(Command::Blend(
                CommandList::new(),
                RenderBlendMode::Builtin(mode),
            ));
            let mut cmds = CommandList::new();
            cmds.commands.push(Command::Blend(
                inner,
                RenderBlendMode::Builtin(swf::BlendMode::Layer),
            ));
            let entry = dummy_entry(cmds, vec![glow_filter()]);
            assert_eq!(signature(&entry, 64, 64), None);
        }

        let mut alpha_mask_cmds = CommandList::new();
        alpha_mask_cmds.commands.push(Command::RenderAlphaMask {
            maskee_commands: CommandList::new(),
            mask_commands: CommandList::new(),
        });
        assert_eq!(
            signature(&dummy_entry(alpha_mask_cmds, vec![blur_filter()]), 64, 64),
            None
        );

        let mut stage3d_cmds = CommandList::new();
        stage3d_cmds.commands.push(Command::RenderStage3D {
            bitmap: BitmapHandle(Arc::new(DummyBitmap)),
            transform: Transform::default(),
        });
        assert_eq!(
            signature(&dummy_entry(stage3d_cmds, vec![glow_filter()]), 64, 64),
            None
        );
    }
}
