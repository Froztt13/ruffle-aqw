use ruffle_render::bitmap::{Bitmap, BitmapHandle, BitmapHandleImpl, PixelRegion, SyncHandle};
use ruffle_render::error::Error;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use swf::ColorTransform;
use vello_common::pixmap::PixelMetadata;
use vello_cpu::Pixmap;
use vello_cpu::color::PremulRgba8;
use vello_cpu::peniko::ImageAlphaType;

/// Maximum texture dimension supported by `vello_cpu::Pixmap` (`u16::MAX`).
pub const MAX_PIXMAP_DIM: u32 = u16::MAX as u32;

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

/// CPU-backed premultiplied RGBA8 bitmap texture owned by a [`BitmapHandle`].
#[derive(Debug)]
pub struct SoftwareTexture {
    id: u64,
    generation: AtomicU64,
    pixmap: RwLock<Arc<Pixmap>>,
}

impl BitmapHandleImpl for SoftwareTexture {}

impl SoftwareTexture {
    pub fn new(pixmap: Pixmap) -> Self {
        Self {
            id: NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(1),
            pixmap: RwLock::new(Arc::new(pixmap)),
        }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn empty(width: u32, height: u32) -> Result<Self, Error> {
        let (w, h) = clamp_dims(width, height)?;
        Ok(Self::new(Pixmap::new(w, h)))
    }

    pub fn from_bitmap(bitmap: Bitmap<'_>) -> Result<Self, Error> {
        let pixmap = bitmap_to_pixmap(bitmap)?;
        Ok(Self::new(pixmap))
    }

    pub fn pixmap(&self) -> Arc<Pixmap> {
        self.pixmap
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn replace_pixmap(&self, pixmap: Pixmap) {
        let mut guard = self.pixmap.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(pixmap);
        self.generation.fetch_add(1, Ordering::Release);
    }

    pub fn update_region(&self, bitmap: Bitmap<'_>, region: PixelRegion) -> Result<(), Error> {
        let src = bitmap_to_pixmap(bitmap)?;
        let mut guard = self.pixmap.write().unwrap_or_else(|e| e.into_inner());
        let dst = Arc::make_mut(&mut *guard);
        let dst_w = usize::from(dst.width());
        let dst_h = usize::from(dst.height());
        let src_w = usize::from(src.width());
        let src_h = usize::from(src.height());

        let x_min = (region.x_min as usize).min(dst_w).min(src_w);
        let y_min = (region.y_min as usize).min(dst_h).min(src_h);
        let x_max = (region.x_max as usize).min(dst_w).min(src_w);
        let y_max = (region.y_max as usize).min(dst_h).min(src_h);

        if x_min >= x_max || y_min >= y_max {
            return Ok(());
        }

        let copy_w = x_max - x_min;
        let src_pixels = src.data();
        let dst_pixels = dst.data_mut();
        for y in y_min..y_max {
            let src_row = y * src_w + x_min;
            let dst_row = y * dst_w + x_min;
            dst_pixels[dst_row..dst_row + copy_w]
                .copy_from_slice(&src_pixels[src_row..src_row + copy_w]);
        }
        self.generation.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

pub fn as_software_texture(handle: &BitmapHandle) -> Option<&SoftwareTexture> {
    (handle.0.as_ref() as &dyn Any).downcast_ref::<SoftwareTexture>()
}

/// Immediate CPU sync handle returned by `render_offscreen` and `apply_filter`.
#[derive(Debug)]
pub struct SoftwareSyncHandle {
    pub pixmap: Arc<Pixmap>,
    pub region: PixelRegion,
}

impl SyncHandle for SoftwareSyncHandle {}

impl SoftwareSyncHandle {
    pub fn read_into(self, with_rgba: ruffle_render::bitmap::RgbaBufRead<'_>) {
        let full_w = u32::from(self.pixmap.width());
        let full_h = u32::from(self.pixmap.height());
        let x_min = self.region.x_min.min(full_w);
        let y_min = self.region.y_min.min(full_h);
        let x_max = self.region.x_max.min(full_w);
        let y_max = self.region.y_max.min(full_h);

        if x_min == 0 && y_min == 0 && x_max == full_w && y_max == full_h {
            with_rgba(self.pixmap.data_as_u8_slice(), full_w * 4);
            return;
        }

        let reg_w = x_max.saturating_sub(x_min) as usize;
        let reg_h = y_max.saturating_sub(y_min) as usize;
        let stride = reg_w * 4;
        let mut out = vec![0u8; stride * reg_h];
        let src = self.pixmap.data_as_u8_slice();
        let src_stride = (full_w as usize) * 4;
        for row in 0..reg_h {
            let src_off = ((y_min as usize) + row) * src_stride + (x_min as usize) * 4;
            let dst_off = row * stride;
            out[dst_off..dst_off + stride].copy_from_slice(&src[src_off..src_off + stride]);
        }
        with_rgba(&out, stride as u32);
    }
}

pub fn clamp_dims(width: u32, height: u32) -> Result<(u16, u16), Error> {
    if width == 0 || height == 0 {
        return Ok((width.max(1) as u16, height.max(1) as u16));
    }
    if width > MAX_PIXMAP_DIM || height > MAX_PIXMAP_DIM {
        return Err(Error::TooLarge);
    }
    Ok((width as u16, height as u16))
}

pub fn pixmap_from_premul(pixels: Vec<PremulRgba8>, width: u16, height: u16, may_have_transparency: bool) -> Pixmap {
    let mut bytes = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        bytes.extend_from_slice(&[px.r, px.g, px.b, px.a]);
    }
    Pixmap::from_parts(
        bytes,
        width,
        height,
        PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, may_have_transparency),
    )
}

/// Converts a Ruffle [`Bitmap`] (already premultiplied RGBA after `to_rgba()`) into a `Pixmap`.
pub fn bitmap_to_pixmap(bitmap: Bitmap<'_>) -> Result<Pixmap, Error> {
    let bitmap = bitmap.to_rgba();
    let (w, h) = clamp_dims(bitmap.width(), bitmap.height())?;
    let expected = usize::from(w) * usize::from(h);
    let mut bytes = Vec::with_capacity(expected * 4);
    let mut may_have_transparency = false;

    for chunk in bitmap.data().as_chunks::<4>().0.iter().take(expected) {
        let a = chunk[3];
        may_have_transparency |= a != 255;
        // Clamp RGB <= A to maintain strict premultiplied alpha invariants for SIMD blending.
        bytes.extend_from_slice(&[chunk[0].min(a), chunk[1].min(a), chunk[2].min(a), a]);
    }
    if bytes.len() < expected * 4 {
        may_have_transparency = true;
        bytes.resize(expected * 4, 0);
    }
    Ok(Pixmap::from_parts(
        bytes,
        w,
        h,
        PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, may_have_transparency),
    ))
}

/// Extracts a sub-region from `src` and applies a general Flash [`ColorTransform`].
pub fn transform_pixmap_region(
    src: &Pixmap,
    region: PixelRegion,
    ct: &ColorTransform,
) -> Option<Pixmap> {
    let src_w = u32::from(src.width());
    let src_h = u32::from(src.height());
    let x_min = region.x_min.min(src_w);
    let y_min = region.y_min.min(src_h);
    let x_max = region.x_max.min(src_w);
    let y_max = region.y_max.min(src_h);
    let w = x_max.saturating_sub(x_min) as u16;
    let h = y_max.saturating_sub(y_min) as u16;
    if w == 0 || h == 0 {
        return None;
    }

    let rm = ct.r_multiply.to_f32();
    let gm = ct.g_multiply.to_f32();
    let bm = ct.b_multiply.to_f32();
    let am = ct.a_multiply.to_f32();
    let ra = f32::from(ct.r_add);
    let ga = f32::from(ct.g_add);
    let ba = f32::from(ct.b_add);
    let aa = f32::from(ct.a_add);

    let src_pixels = src.data();
    let mut out = Vec::with_capacity(usize::from(w) * usize::from(h));
    let mut may_have_transparency = false;

    for y in y_min..y_max {
        let row_start = (y * src_w + x_min) as usize;
        for px in &src_pixels[row_start..row_start + usize::from(w)] {
            let (r, g, b, a) = unpremultiply_f32(*px);
            let nr = (r * rm + ra).clamp(0.0, 255.0);
            let ng = (g * gm + ga).clamp(0.0, 255.0);
            let nb = (b * bm + ba).clamp(0.0, 255.0);
            let na = (a * am + aa).clamp(0.0, 255.0);
            let out_px = premultiply_f32(nr, ng, nb, na);
            may_have_transparency |= out_px.a != 255;
            out.push(out_px);
        }
    }

    Some(pixmap_from_premul(out, w, h, may_have_transparency))
}

#[inline]
pub fn unpremultiply_f32(px: PremulRgba8) -> (f32, f32, f32, f32) {
    if px.a == 0 {
        (0.0, 0.0, 0.0, 0.0)
    } else if px.a == 255 {
        (f32::from(px.r), f32::from(px.g), f32::from(px.b), 255.0)
    } else {
        let inv = 255.0 / f32::from(px.a);
        (
            (f32::from(px.r) * inv).min(255.0),
            (f32::from(px.g) * inv).min(255.0),
            (f32::from(px.b) * inv).min(255.0),
            f32::from(px.a),
        )
    }
}

#[inline]
pub fn premultiply_f32(r: f32, g: f32, b: f32, a: f32) -> PremulRgba8 {
    let a_u8 = a.round().clamp(0.0, 255.0) as u8;
    if a_u8 == 0 {
        PremulRgba8::from_u32(0)
    } else if a_u8 == 255 {
        PremulRgba8 {
            r: r.round().clamp(0.0, 255.0) as u8,
            g: g.round().clamp(0.0, 255.0) as u8,
            b: b.round().clamp(0.0, 255.0) as u8,
            a: 255,
        }
    } else {
        let scale = f32::from(a_u8) / 255.0;
        PremulRgba8 {
            r: (r * scale).round().clamp(0.0, f32::from(a_u8)) as u8,
            g: (g * scale).round().clamp(0.0, f32::from(a_u8)) as u8,
            b: (b * scale).round().clamp(0.0, f32::from(a_u8)) as u8,
            a: a_u8,
        }
    }
}

/// Computes the vertical row band `(first_y, rows_height)` that changed between `prev` and `curr`.
/// Returns `None` when the two pixmaps are byte-identical (allowing upload to be skipped).
pub fn compute_dirty_rows(prev: &Pixmap, curr: &Pixmap) -> Option<(u32, u32)> {
    compute_dirty_rows_in_range(prev, curr, 0, usize::from(curr.height()))
}

/// Computes the changed vertical row band restricted to `y_start..y_end` (exclusive).
pub fn compute_dirty_rows_in_range(
    prev: &Pixmap,
    curr: &Pixmap,
    y_start: usize,
    y_end: usize,
) -> Option<(u32, u32)> {
    let w = usize::from(curr.width());
    let h = usize::from(curr.height());
    if w == 0 || h == 0 {
        return None;
    }
    if prev.width() != curr.width() || prev.height() != curr.height() {
        return Some((0, h as u32));
    }

    let y0 = y_start.min(h);
    let y1 = y_end.min(h);
    if y0 >= y1 {
        return None;
    }

    let row_bytes = w * 4;
    let prev_bytes = prev.data_as_u8_slice();
    let curr_bytes = curr.data_as_u8_slice();

    let first_y = (y0..y1).find(|&y| {
        let off = y * row_bytes;
        prev_bytes[off..off + row_bytes] != curr_bytes[off..off + row_bytes]
    })?;

    let last_y = (first_y..y1)
        .rev()
        .find(|&y| {
            let off = y * row_bytes;
            prev_bytes[off..off + row_bytes] != curr_bytes[off..off + row_bytes]
        })
        .unwrap_or(first_y);

    Some((first_y as u32, (last_y - first_y + 1) as u32))
}
