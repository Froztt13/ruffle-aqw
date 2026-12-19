use ruffle_render::backend::{RenderBackend, ShapeHandle, ShapeHandleImpl};
use ruffle_render::bitmap::{BitmapHandle, BitmapSource};
use ruffle_render::matrix::Matrix;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use swf::{
    Color, ColorTransform, FillStyle, GradientInterpolation, GradientSpread, LineCapStyle,
    LineJoinStyle,
};
use vello_cpu::color::{AlphaColor, ColorSpaceTag, DynamicColor, Srgb};
use vello_cpu::kurbo::{Affine, BezPath, Cap, Join, Point, Rect, Shape as _, Stroke};
use vello_cpu::peniko::{
    ColorStop, Extend, Fill, Gradient, GradientKind, LinearGradientPosition,
    RadialGradientPosition,
};

/// Flash's canonical gradient coordinate box spans `[-16384, +16384]` twips = `[-819.2, +819.2]` px.
const GRADIENT_EXTENT_PX: f64 = 16384.0 / 20.0;

static NEXT_SHAPE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct SoftwareShape {
    pub id: u64,
    pub draws: Vec<SoftwareDraw>,
    /// Conservative local-space union of all draw bounding boxes (for dirty-rect tracking).
    pub overall_bbox: Option<Rect>,
    /// Max local-space stroke half-width expansion (for scaling strokes).
    pub max_local_stroke_pad: f64,
    /// Max device-space stroke half-width expansion (for hairlines / non-scaling strokes).
    pub max_device_stroke_pad: f64,
    /// Referenced bitmap handles inside fill/stroke styles so in-place bitmap mutations
    /// invalidate dirty-rect fingerprints automatically.
    pub bitmap_handles: Vec<BitmapHandle>,
}

impl ShapeHandleImpl for SoftwareShape {}

#[derive(Debug)]
pub enum SoftwareDraw {
    Fill {
        path: BezPath,
        bbox: Rect,
        fill_rule: Fill,
        style: SoftwareFillStyle,
    },
    Stroke {
        path: BezPath,
        bbox: Rect,
        width_px: f64,
        start_cap: Cap,
        end_cap: Cap,
        join: Join,
        miter_limit: f64,
        scale_x: bool,
        scale_y: bool,
        style: SoftwareFillStyle,
    },
}

#[derive(Debug, Clone)]
pub enum SoftwareFillStyle {
    Color(Color),
    Gradient {
        kind: SoftwareGradientKind,
        matrix: Affine,
        spread: Extend,
        linear_rgb: bool,
        stops: Vec<(f32, Color)>,
    },
    Bitmap {
        handle: BitmapHandle,
        /// Already scaled from twips-per-texel (`* 0.05`) into shape pixel space.
        matrix: Affine,
        smoothed: bool,
        repeating: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum SoftwareGradientKind {
    Linear,
    Radial { focal_point: f64 },
}

pub fn as_software_shape(handle: &ShapeHandle) -> Option<&SoftwareShape> {
    (handle.0.as_ref() as &dyn Any).downcast_ref::<SoftwareShape>()
}

#[inline]
pub fn matrix_to_affine(m: &Matrix) -> Affine {
    Affine::new([
        f64::from(m.a),
        f64::from(m.b),
        f64::from(m.c),
        f64::from(m.d),
        m.tx.to_pixels(),
        m.ty.to_pixels(),
    ])
}

#[inline]
pub fn swf_matrix_to_affine(m: swf::Matrix) -> Affine {
    let m = Matrix::from(m);
    matrix_to_affine(&m)
}

#[inline]
pub fn color_to_alpha_color(color: Color, ct: &ColorTransform) -> AlphaColor<Srgb> {
    let c = ct * color;
    AlphaColor::from_rgba8(c.r, c.g, c.b, c.a)
}

#[inline]
pub fn raw_color_to_alpha_color(color: Color) -> AlphaColor<Srgb> {
    AlphaColor::from_rgba8(color.r, color.g, color.b, color.a)
}

pub fn build_gradient(
    kind: SoftwareGradientKind,
    spread: Extend,
    linear_rgb: bool,
    stops: &[(f32, Color)],
    ct: &ColorTransform,
) -> Gradient {
    let grad_kind = match kind {
        SoftwareGradientKind::Linear => GradientKind::Linear(LinearGradientPosition {
            start: Point::new(-GRADIENT_EXTENT_PX, 0.0),
            end: Point::new(GRADIENT_EXTENT_PX, 0.0),
        }),
        SoftwareGradientKind::Radial { focal_point } => {
            let fx = focal_point.clamp(-0.98, 0.98) * GRADIENT_EXTENT_PX;
            GradientKind::Radial(RadialGradientPosition::new_two_point(
                (fx, 0.0),
                0.0,
                (0.0, 0.0),
                GRADIENT_EXTENT_PX as f32,
            ))
        }
    };

    let mut color_stops = Vec::with_capacity(stops.len().max(2));
    for &(offset, color) in stops {
        let c = color_to_alpha_color(color, ct);
        color_stops.push(ColorStop {
            offset,
            color: DynamicColor::from_alpha_color(c),
        });
    }
    if color_stops.is_empty() {
        let black = DynamicColor::from_alpha_color(AlphaColor::<Srgb>::BLACK);
        color_stops.push(ColorStop {
            offset: 0.0,
            color: black,
        });
        color_stops.push(ColorStop {
            offset: 1.0,
            color: black,
        });
    } else if color_stops.len() == 1 {
        let only = color_stops[0];
        color_stops.push(ColorStop {
            offset: 1.0,
            color: only.color,
        });
    }

    let mut grad = Gradient {
        kind: grad_kind,
        extend: spread,
        interpolation_cs: if linear_rgb {
            ColorSpaceTag::LinearSrgb
        } else {
            ColorSpaceTag::Srgb
        },
        ..Default::default()
    };
    grad.stops = color_stops.as_slice().into();
    grad
}

pub fn compile_shape(
    shape: &DistilledShape<'_>,
    bitmap_source: &dyn BitmapSource,
    backend: &mut dyn RenderBackend,
) -> SoftwareShape {
    let mut draws = Vec::with_capacity(shape.paths.len());

    for draw_path in &shape.paths {
        match draw_path {
            DrawPath::Fill {
                style,
                commands,
                winding_rule,
            } => {
                let Some(fill_style) = convert_fill_style(style, bitmap_source, backend) else {
                    continue;
                };
                let path = commands_to_bezpath(commands, false);
                let bbox = path.bounding_box();
                let fill_rule = match winding_rule {
                    FillRule::EvenOdd => Fill::EvenOdd,
                    FillRule::NonZero => Fill::NonZero,
                };
                draws.push(SoftwareDraw::Fill {
                    path,
                    bbox,
                    fill_rule,
                    style: fill_style,
                });
            }
            DrawPath::Stroke {
                style,
                is_closed,
                commands,
            } => {
                let Some(stroke_style) =
                    convert_fill_style(style.fill_style(), bitmap_source, backend)
                else {
                    continue;
                };
                let path = commands_to_bezpath(commands, *is_closed);
                let bbox = path.bounding_box();
                let convert_cap = |c: LineCapStyle| match c {
                    LineCapStyle::Round => Cap::Round,
                    LineCapStyle::Square => Cap::Square,
                    LineCapStyle::None => Cap::Butt,
                };
                let start_cap = convert_cap(style.start_cap());
                let end_cap = convert_cap(style.end_cap());
                let (join, miter_limit) = match style.join_style() {
                    LineJoinStyle::Round => (Join::Round, 4.0),
                    LineJoinStyle::Bevel => (Join::Bevel, 4.0),
                    LineJoinStyle::Miter(ml) => (Join::Miter, f64::from(ml.to_f32()).max(1.0)),
                };
                draws.push(SoftwareDraw::Stroke {
                    path,
                    bbox,
                    width_px: style.width().to_pixels(),
                    start_cap,
                    end_cap,
                    join,
                    miter_limit,
                    scale_x: style.allow_scale_x(),
                    scale_y: style.allow_scale_y(),
                    style: stroke_style,
                });
            }
        }
    }

    let mut overall_bbox: Option<Rect> = None;
    let mut max_local_stroke_pad = 0.0f64;
    let mut max_device_stroke_pad = 0.0f64;
    let mut bitmap_handles: Vec<BitmapHandle> = Vec::new();
    for draw in &draws {
        let (bbox, style) = match draw {
            SoftwareDraw::Fill { bbox, style, .. } => (*bbox, style),
            SoftwareDraw::Stroke {
                bbox,
                width_px,
                join,
                miter_limit,
                scale_x,
                scale_y,
                style,
                ..
            } => {
                let miter = if *join == Join::Miter {
                    miter_limit.clamp(1.5, 8.0)
                } else {
                    1.5
                };
                let half = width_px.max(MIN_SCREEN_STROKE_PX) * 0.5 * miter;
                if *scale_x && *scale_y && *width_px > 0.0 {
                    max_local_stroke_pad = max_local_stroke_pad.max(width_px * 0.5 * miter);
                }
                max_device_stroke_pad = max_device_stroke_pad.max(half);
                (*bbox, style)
            }
        };
        overall_bbox = Some(match overall_bbox {
            Some(acc) => acc.union(bbox),
            None => bbox,
        });
        if let SoftwareFillStyle::Bitmap { handle, .. } = style
            && !bitmap_handles.iter().any(|h| Arc::ptr_eq(&h.0, &handle.0))
        {
            bitmap_handles.push(handle.clone());
        }
    }

    let id = NEXT_SHAPE_ID.fetch_add(1, Ordering::Relaxed);
    SoftwareShape {
        id,
        draws,
        overall_bbox,
        max_local_stroke_pad,
        max_device_stroke_pad,
        bitmap_handles,
    }
}

fn convert_fill_style(
    style: &FillStyle,
    bitmap_source: &dyn BitmapSource,
    backend: &mut dyn RenderBackend,
) -> Option<SoftwareFillStyle> {
    match style {
        FillStyle::Color(color) => Some(SoftwareFillStyle::Color(*color)),
        FillStyle::LinearGradient(gradient) => Some(convert_gradient(
            gradient,
            SoftwareGradientKind::Linear,
        )),
        FillStyle::RadialGradient(gradient) => Some(convert_gradient(
            gradient,
            SoftwareGradientKind::Radial { focal_point: 0.0 },
        )),
        FillStyle::FocalGradient {
            gradient,
            focal_point,
        } => Some(convert_gradient(
            gradient,
            SoftwareGradientKind::Radial {
                focal_point: focal_point.to_f64(),
            },
        )),
        FillStyle::Bitmap {
            id,
            matrix,
            is_smoothed,
            is_repeating,
        } => {
            let handle = bitmap_source.bitmap_handle(*id, backend)?;
            // Flash bitmap fill matrices map texel coordinates in twips (1/20 px).
            let affine = swf_matrix_to_affine(*matrix) * Affine::scale(0.05);
            Some(SoftwareFillStyle::Bitmap {
                handle,
                matrix: affine,
                smoothed: *is_smoothed,
                repeating: *is_repeating,
            })
        }
    }
}

fn convert_gradient(
    gradient: &swf::Gradient,
    kind: SoftwareGradientKind,
) -> SoftwareFillStyle {
    let spread = match gradient.spread {
        GradientSpread::Pad => Extend::Pad,
        GradientSpread::Reflect => Extend::Reflect,
        GradientSpread::Repeat => Extend::Repeat,
    };
    let linear_rgb = matches!(gradient.interpolation, GradientInterpolation::LinearRgb);
    let mut stops: Vec<(f32, Color)> = gradient
        .records
        .iter()
        .map(|r| (f32::from(r.ratio) / 255.0, r.color))
        .collect();
    // Ensure monotonic stop offsets (Flash allows equal ratios, peniko expects non-decreasing).
    let mut prev = 0.0f32;
    for (offset, _) in &mut stops {
        if *offset < prev {
            *offset = prev;
        }
        prev = *offset;
    }

    SoftwareFillStyle::Gradient {
        kind,
        matrix: swf_matrix_to_affine(gradient.matrix),
        spread,
        linear_rgb,
        stops,
    }
}

fn commands_to_bezpath(commands: &[DrawCommand], is_closed: bool) -> BezPath {
    let mut path = BezPath::with_capacity(commands.len() + usize::from(is_closed));
    for cmd in commands {
        match cmd {
            DrawCommand::MoveTo(p) => path.move_to(Point::new(p.x.to_pixels(), p.y.to_pixels())),
            DrawCommand::LineTo(p) => path.line_to(Point::new(p.x.to_pixels(), p.y.to_pixels())),
            DrawCommand::QuadraticCurveTo { control, anchor } => path.quad_to(
                Point::new(control.x.to_pixels(), control.y.to_pixels()),
                Point::new(anchor.x.to_pixels(), anchor.y.to_pixels()),
            ),
            DrawCommand::CubicCurveTo {
                control_a,
                control_b,
                anchor,
            } => path.curve_to(
                Point::new(control_a.x.to_pixels(), control_a.y.to_pixels()),
                Point::new(control_b.x.to_pixels(), control_b.y.to_pixels()),
                Point::new(anchor.x.to_pixels(), anchor.y.to_pixels()),
            ),
        }
    }
    if is_closed {
        path.close_path();
    }
    path
}

/// Minimum rendered stroke thickness in screen pixels, matching Flash Player's hairline rule
/// (Flash exports hairline strokes with `width = 0` or `width = 1 twip = 0.05 px` and clamps
/// every rendered stroke to at least 1 screen pixel).
const MIN_SCREEN_STROKE_PX: f64 = 1.0;

/// Computes `(effective_width, in_device_space)` for Flash's `LineScaleMode` flags while
/// enforcing Flash's 1.0 px minimum screen stroke width.
///
/// When `in_device_space` is `true`, the caller must transform the path by the draw matrix
/// before stroking with `Affine::IDENTITY` so the clamped 1.0 px hairline is never shrunk
/// below 1 pixel or distorted by non-uniform scaling.
pub fn compute_stroke_width(
    matrix: &Matrix,
    width_px: f64,
    scale_x: bool,
    scale_y: bool,
) -> (f64, bool) {
    if width_px <= 0.0 {
        return (MIN_SCREEN_STROKE_PX, true);
    }

    let sx = f64::from(matrix.a).hypot(f64::from(matrix.b));
    let sy = f64::from(matrix.c).hypot(f64::from(matrix.d));

    if scale_x && scale_y {
        let avg_scale = ((sx * sx + sy * sy) * 0.5).sqrt();
        let min_scale = sx.min(sy);
        let screen_width = width_px * avg_scale;
        if screen_width <= MIN_SCREEN_STROKE_PX || width_px * min_scale < MIN_SCREEN_STROKE_PX {
            // Hairline / sub-pixel stroke (e.g. Flash 1-twip = 0.05 px outlines): stroke directly
            // in device space at >= 1.0 px so ink outlines stay crisp instead of vanishing.
            return (screen_width.max(MIN_SCREEN_STROKE_PX), true);
        }
        return (width_px, false);
    }

    let scale = match (scale_x, scale_y) {
        (false, false) => 1.0,
        (true, false) => sx,
        (false, true) => sy,
        (true, true) => unreachable!(),
    };
    ((width_px * scale).max(MIN_SCREEN_STROKE_PX), true)
}

pub fn make_stroke(
    width: f64,
    start_cap: Cap,
    end_cap: Cap,
    join: Join,
    miter_limit: f64,
) -> Stroke {
    Stroke::new(width)
        .with_start_cap(start_cap)
        .with_end_cap(end_cap)
        .with_join(join)
        .with_miter_limit(miter_limit)
}
