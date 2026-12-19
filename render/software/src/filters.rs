use crate::bitmap::{pixmap_from_premul, premultiply_f32, unpremultiply_f32};
use ruffle_render::filters::Filter;
use swf::Color;
use vello_cpu::Pixmap;
use vello_cpu::color::PremulRgba8;

/// Returns whether this CPU filter implementation supports `filter`.
pub fn is_supported(filter: &Filter) -> bool {
    matches!(
        filter,
        Filter::BlurFilter(_)
            | Filter::ColorMatrixFilter(_)
            | Filter::GlowFilter(_)
            | Filter::DropShadowFilter(_)
            | Filter::BevelFilter(_)
    )
}

/// Applies `filter` in-place onto a `Pixmap` (used for `BitmapCacheEntry` filters).
pub fn apply_filter_in_place(pixmap: &mut Pixmap, filter: &Filter) {
    let w = u32::from(pixmap.width());
    let h = u32::from(pixmap.height());
    if w == 0 || h == 0 {
        return;
    }
    if let Some(filtered) = apply_filter_to_new_pixmap(pixmap, (0, 0), (w, h), filter) {
        *pixmap = filtered;
    }
}

/// Applies `filter` from a region of `src` and returns a new premultiplied RGBA8 `Pixmap`.
pub fn apply_filter_to_new_pixmap(
    src: &Pixmap,
    src_point: (u32, u32),
    src_size: (u32, u32),
    filter: &Filter,
) -> Option<Pixmap> {
    let src_w = u32::from(src.width());
    let src_h = u32::from(src.height());
    let w = src_size.0.min(src_w.saturating_sub(src_point.0)) as usize;
    let h = src_size.1.min(src_h.saturating_sub(src_point.1)) as usize;
    if w == 0 || h == 0 || w > usize::from(u16::MAX) || h > usize::from(u16::MAX) {
        return None;
    }

    let mut region = Vec::with_capacity(w * h);
    let src_pixels = src.data();
    for y in 0..h {
        let off = ((src_point.1 as usize + y) * (src_w as usize)) + (src_point.0 as usize);
        region.extend_from_slice(&src_pixels[off..off + w]);
    }

    match filter {
        Filter::ColorMatrixFilter(f) => {
            apply_color_matrix(&mut region, &f.matrix);
        }
        Filter::BlurFilter(f) => {
            let rx = (f.blur_x.to_f32() * 0.5).max(0.0).round() as usize;
            let ry = (f.blur_y.to_f32() * 0.5).max(0.0).round() as usize;
            let passes = usize::from(f.num_passes().clamp(1, 3));
            if rx > 0 || ry > 0 {
                box_blur_rgba(&mut region, w, h, rx, ry, passes);
            }
        }
        Filter::GlowFilter(f) => {
            let rx = (f.blur_x.to_f32() * 0.5).max(0.0).round() as usize;
            let ry = (f.blur_y.to_f32() * 0.5).max(0.0).round() as usize;
            let passes = usize::from(f.num_passes().clamp(1, 3));
            apply_shadow_or_glow(
                &mut region,
                w,
                h,
                f.color,
                rx,
                ry,
                passes,
                f.strength.to_f32(),
                0,
                0,
                f.is_inner(),
                f.is_knockout(),
                false,
            );
        }
        Filter::DropShadowFilter(f) => {
            let rx = (f.blur_x.to_f32() * 0.5).max(0.0).round() as usize;
            let ry = (f.blur_y.to_f32() * 0.5).max(0.0).round() as usize;
            let passes = usize::from(f.num_passes().clamp(1, 3));
            let angle = f.angle.to_f64();
            let dist = f.distance.to_f64();
            let dx = (angle.cos() * dist).round() as isize;
            let dy = (angle.sin() * dist).round() as isize;
            apply_shadow_or_glow(
                &mut region,
                w,
                h,
                f.color,
                rx,
                ry,
                passes,
                f.strength.to_f32(),
                dx,
                dy,
                f.is_inner(),
                f.is_knockout(),
                f.hide_object(),
            );
        }
        Filter::BevelFilter(f) => {
            let rx = (f.blur_x.to_f32() * 0.5).max(0.0).round() as usize;
            let ry = (f.blur_y.to_f32() * 0.5).max(0.0).round() as usize;
            let passes = usize::from(f.num_passes().clamp(1, 3));
            let angle = f.angle.to_f64();
            let dist = f.distance.to_f64();
            let dx = (angle.cos() * dist).round() as isize;
            let dy = (angle.sin() * dist).round() as isize;
            apply_bevel(
                &mut region,
                w,
                h,
                f.highlight_color,
                f.shadow_color,
                rx,
                ry,
                passes,
                f.strength.to_f32(),
                dx,
                dy,
                f.is_knockout(),
            );
        }
        _ => return None,
    }

    let may_have_transparency = region.iter().any(|p| p.a != 255);
    Some(pixmap_from_premul(
        region,
        w as u16,
        h as u16,
        may_have_transparency,
    ))
}

/// Blits `filtered` onto `dst` at `dest_point` (copy-replacing destination pixels inside bounds).
pub fn blit_pixmap_copy(dst: &mut Pixmap, filtered: &Pixmap, dest_point: (i32, i32)) {
    let dst_w = i32::from(dst.width());
    let dst_h = i32::from(dst.height());
    let src_w = i32::from(filtered.width());
    let src_h = i32::from(filtered.height());

    let x0 = dest_point.0.max(0);
    let y0 = dest_point.1.max(0);
    let x1 = (dest_point.0 + src_w).min(dst_w);
    let y1 = (dest_point.1 + src_h).min(dst_h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let copy_w = (x1 - x0) as usize;
    let src_x0 = (x0 - dest_point.0) as usize;
    let src_pixels = filtered.data();
    let dst_pixels = dst.data_mut();
    for y in y0..y1 {
        let src_y = (y - dest_point.1) as usize;
        let src_off = src_y * (src_w as usize) + src_x0;
        let dst_off = (y as usize) * (dst_w as usize) + (x0 as usize);
        dst_pixels[dst_off..dst_off + copy_w]
            .copy_from_slice(&src_pixels[src_off..src_off + copy_w]);
    }
}

fn apply_color_matrix(pixels: &mut [PremulRgba8], m: &[f32; 20]) {
    for px in pixels {
        let (r, g, b, a) = unpremultiply_f32(*px);
        let nr = (m[0] * r + m[1] * g + m[2] * b + m[3] * a + m[4]).clamp(0.0, 255.0);
        let ng = (m[5] * r + m[6] * g + m[7] * b + m[8] * a + m[9]).clamp(0.0, 255.0);
        let nb = (m[10] * r + m[11] * g + m[12] * b + m[13] * a + m[14]).clamp(0.0, 255.0);
        let na = (m[15] * r + m[16] * g + m[17] * b + m[18] * a + m[19]).clamp(0.0, 255.0);
        *px = premultiply_f32(nr, ng, nb, na);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_shadow_or_glow(
    pixels: &mut [PremulRgba8],
    w: usize,
    h: usize,
    color: Color,
    rx: usize,
    ry: usize,
    passes: usize,
    strength: f32,
    dx: isize,
    dy: isize,
    inner: bool,
    knockout: bool,
    hide_object: bool,
) {
    let mut alpha = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = x as isize - dx;
            let sy = y as isize - dy;
            let a = if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                pixels[sy as usize * w + sx as usize].a
            } else {
                0
            };
            alpha[y * w + x] = if inner { 255 - a } else { a };
        }
    }

    if rx > 0 || ry > 0 {
        box_blur_alpha(&mut alpha, w, h, rx, ry, passes);
    }

    let eff_alpha = f32::from(color.a) / 255.0;
    let cr = f32::from(color.r);
    let cg = f32::from(color.g);
    let cb = f32::from(color.b);
    let strength = strength.max(0.0);

    for (px, &blur_a) in pixels.iter_mut().zip(alpha.iter()) {
        let orig = *px;
        let sa = ((f32::from(blur_a) / 255.0) * strength).clamp(0.0, 1.0) * eff_alpha;
        let effect_a = if inner {
            sa * (f32::from(orig.a) / 255.0)
        } else {
            sa
        };
        let eff_px = premultiply_f32(cr, cg, cb, effect_a * 255.0);

        *px = if knockout || hide_object {
            if inner {
                eff_px
            } else {
                // Knockout removes the original silhouette from the outer glow/shadow.
                let inv_orig = 1.0 - f32::from(orig.a) / 255.0;
                premultiply_f32(cr, cg, cb, effect_a * inv_orig * 255.0)
            }
        } else if inner {
            src_over(eff_px, orig)
        } else {
            src_over(orig, eff_px)
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_bevel(
    pixels: &mut [PremulRgba8],
    w: usize,
    h: usize,
    highlight: Color,
    shadow: Color,
    rx: usize,
    ry: usize,
    passes: usize,
    strength: f32,
    dx: isize,
    dy: isize,
    knockout: bool,
) {
    let mut alpha: Vec<u8> = pixels.iter().map(|p| p.a).collect();
    if rx > 0 || ry > 0 {
        box_blur_alpha(&mut alpha, w, h, rx, ry, passes);
    }

    let strength = strength.max(0.0);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let orig = pixels[idx];
            if orig.a == 0 {
                continue;
            }
            let sample = |sx: isize, sy: isize| -> f32 {
                if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                    f32::from(alpha[sy as usize * w + sx as usize]) / 255.0
                } else {
                    0.0
                }
            };
            let a_hi = sample(x as isize + dx, y as isize + dy);
            let a_lo = sample(x as isize - dx, y as isize - dy);
            let diff = (a_lo - a_hi) * strength;
            let mask_a = f32::from(orig.a) / 255.0;
            let bevel_px = if diff > 0.0 {
                let a = (diff.min(1.0)) * (f32::from(highlight.a) / 255.0) * mask_a;
                premultiply_f32(
                    f32::from(highlight.r),
                    f32::from(highlight.g),
                    f32::from(highlight.b),
                    a * 255.0,
                )
            } else {
                let a = ((-diff).min(1.0)) * (f32::from(shadow.a) / 255.0) * mask_a;
                premultiply_f32(
                    f32::from(shadow.r),
                    f32::from(shadow.g),
                    f32::from(shadow.b),
                    a * 255.0,
                )
            };
            pixels[idx] = if knockout {
                bevel_px
            } else {
                src_over(bevel_px, orig)
            };
        }
    }
}

#[inline]
fn src_over(src: PremulRgba8, dst: PremulRgba8) -> PremulRgba8 {
    let inv_a = 255u16 - u16::from(src.a);
    PremulRgba8 {
        r: (u16::from(src.r) + (u16::from(dst.r) * inv_a + 127) / 255).min(255) as u8,
        g: (u16::from(src.g) + (u16::from(dst.g) * inv_a + 127) / 255).min(255) as u8,
        b: (u16::from(src.b) + (u16::from(dst.b) * inv_a + 127) / 255).min(255) as u8,
        a: (u16::from(src.a) + (u16::from(dst.a) * inv_a + 127) / 255).min(255) as u8,
    }
}

/// O(W * H) separable running-sum box blur on premultiplied RGBA8 pixels.
fn box_blur_rgba(
    pixels: &mut [PremulRgba8],
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    passes: usize,
) {
    let mut tmp = vec![PremulRgba8::from_u32(0); w * h];
    for _ in 0..passes {
        if rx > 0 {
            let diam = (2 * rx + 1) as u32;
            for y in 0..h {
                let row = y * w;
                let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
                for k in -(rx as isize)..=(rx as isize) {
                    if k >= 0 && (k as usize) < w {
                        let p = pixels[row + k as usize];
                        sr += u32::from(p.r);
                        sg += u32::from(p.g);
                        sb += u32::from(p.b);
                        sa += u32::from(p.a);
                    }
                }
                for x in 0..w {
                    tmp[row + x] = PremulRgba8 {
                        r: (sr / diam) as u8,
                        g: (sg / diam) as u8,
                        b: (sb / diam) as u8,
                        a: (sa / diam) as u8,
                    };
                    let out_x = x as isize - rx as isize;
                    if out_x >= 0 {
                        let p = pixels[row + out_x as usize];
                        sr -= u32::from(p.r);
                        sg -= u32::from(p.g);
                        sb -= u32::from(p.b);
                        sa -= u32::from(p.a);
                    }
                    let in_x = x + rx + 1;
                    if in_x < w {
                        let p = pixels[row + in_x];
                        sr += u32::from(p.r);
                        sg += u32::from(p.g);
                        sb += u32::from(p.b);
                        sa += u32::from(p.a);
                    }
                }
            }
            pixels.copy_from_slice(&tmp);
        }
        if ry > 0 {
            let diam = (2 * ry + 1) as u32;
            for x in 0..w {
                let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
                for k in -(ry as isize)..=(ry as isize) {
                    if k >= 0 && (k as usize) < h {
                        let p = pixels[k as usize * w + x];
                        sr += u32::from(p.r);
                        sg += u32::from(p.g);
                        sb += u32::from(p.b);
                        sa += u32::from(p.a);
                    }
                }
                for y in 0..h {
                    tmp[y * w + x] = PremulRgba8 {
                        r: (sr / diam) as u8,
                        g: (sg / diam) as u8,
                        b: (sb / diam) as u8,
                        a: (sa / diam) as u8,
                    };
                    let out_y = y as isize - ry as isize;
                    if out_y >= 0 {
                        let p = pixels[out_y as usize * w + x];
                        sr -= u32::from(p.r);
                        sg -= u32::from(p.g);
                        sb -= u32::from(p.b);
                        sa -= u32::from(p.a);
                    }
                    let in_y = y + ry + 1;
                    if in_y < h {
                        let p = pixels[in_y * w + x];
                        sr += u32::from(p.r);
                        sg += u32::from(p.g);
                        sb += u32::from(p.b);
                        sa += u32::from(p.a);
                    }
                }
            }
            pixels.copy_from_slice(&tmp);
        }
    }
}

/// O(W * H) separable running-sum box blur on a single-channel alpha plane.
fn box_blur_alpha(
    alpha: &mut [u8],
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    passes: usize,
) {
    let mut tmp = vec![0u8; w * h];
    for _ in 0..passes {
        if rx > 0 {
            let diam = (2 * rx + 1) as u32;
            for y in 0..h {
                let row = y * w;
                let mut sum = 0u32;
                for k in -(rx as isize)..=(rx as isize) {
                    if k >= 0 && (k as usize) < w {
                        sum += u32::from(alpha[row + k as usize]);
                    }
                }
                for x in 0..w {
                    tmp[row + x] = (sum / diam) as u8;
                    let out_x = x as isize - rx as isize;
                    if out_x >= 0 {
                        sum -= u32::from(alpha[row + out_x as usize]);
                    }
                    let in_x = x + rx + 1;
                    if in_x < w {
                        sum += u32::from(alpha[row + in_x]);
                    }
                }
            }
            alpha.copy_from_slice(&tmp);
        }
        if ry > 0 {
            let diam = (2 * ry + 1) as u32;
            for x in 0..w {
                let mut sum = 0u32;
                for k in -(ry as isize)..=(ry as isize) {
                    if k >= 0 && (k as usize) < h {
                        sum += u32::from(alpha[k as usize * w + x]);
                    }
                }
                for y in 0..h {
                    tmp[y * w + x] = (sum / diam) as u8;
                    let out_y = y as isize - ry as isize;
                    if out_y >= 0 {
                        sum -= u32::from(alpha[out_y as usize * w + x]);
                    }
                    let in_y = y + ry + 1;
                    if in_y < h {
                        sum += u32::from(alpha[in_y * w + x]);
                    }
                }
            }
            alpha.copy_from_slice(&tmp);
        }
    }
}
