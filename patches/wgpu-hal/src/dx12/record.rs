//! AQW build: recorded command lists.
//!
//! wgpu-core encodes every render pass into its own command buffer (plus one for the barriers
//! before it), and Ruffle draws thousands of passes per frame in crowded AQW scenes. On D3D12
//! each of those used to be a real `ID3D12GraphicsCommandList`: a `Reset` and a `Close` in the
//! driver per pass (~60% of render pass encoding), and with a few frames in flight ~20k live
//! lists (creating them caused >1 s stutters, and they held gigabytes of driver memory).
//!
//! Instead, the encoder records the calls it would make into a [`Recorder`] (cheap, no driver
//! work), and `CommandEncoder::merge_command_buffers` replays a run of recorded buffers, in
//! order, into one real command list. The GPU gets the same calls in the same order; redundant
//! inter-pass state binds (descriptor heaps, root signatures, pipeline state, topology, stencil
//! ref, single viewport/scissor) are skipped via [`ReplayState`].
//!
//! The method names and argument shapes mirror `ID3D12GraphicsCommandList`, so the encoder's
//! code calls a `Recorder` exactly as it called the list. Resources referenced by raw pointer
//! (barriers, texture copy locations) are kept alive by wgpu-core until the submission is done,
//! as they were for the real list; other objects are cloned (AddRef).
#![allow(non_snake_case)]

use alloc::{boxed::Box, vec::Vec};
use core::{ffi, mem::ManuallyDrop, ptr};

use windows::core::Interface as _;
use windows::Win32::{
    Foundation,
    Graphics::{Direct3D, Direct3D12, Dxgi},
};

pub(super) struct CopyBufferRegionOp {
    dst: Direct3D12::ID3D12Resource,
    dst_offset: u64,
    src: Direct3D12::ID3D12Resource,
    src_offset: u64,
    size: u64,
}

pub(super) struct CopyTextureRegionOp {
    dst: ManuallyDrop<Direct3D12::D3D12_TEXTURE_COPY_LOCATION>,
    x: u32,
    y: u32,
    z: u32,
    src: ManuallyDrop<Direct3D12::D3D12_TEXTURE_COPY_LOCATION>,
    src_box: Option<Direct3D12::D3D12_BOX>,
}

pub(super) struct ResolveQueryDataOp {
    heap: Direct3D12::ID3D12QueryHeap,
    ty: Direct3D12::D3D12_QUERY_TYPE,
    start: u32,
    count: u32,
    dst: Direct3D12::ID3D12Resource,
    offset: u64,
}

pub(super) struct RenderTargetsOp {
    count: u32,
    rtvs: Box<[Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE]>,
    single_range: bool,
    dsv: Option<Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE>,
}

pub(super) struct ClearRtvRectsOp {
    rtv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
    color: [f32; 4],
    rects: Box<[Foundation::RECT]>,
}

pub(super) struct ClearDsvRectsOp {
    dsv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
    flags: Direct3D12::D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    rects: Box<[Foundation::RECT]>,
}

pub(super) struct ResolveSubresourceOp {
    dst: Direct3D12::ID3D12Resource,
    dst_sub: u32,
    src: Direct3D12::ID3D12Resource,
    src_sub: u32,
    format: Dxgi::Common::DXGI_FORMAT,
}

pub(super) struct ExecuteIndirectOp {
    signature: Direct3D12::ID3D12CommandSignature,
    max_count: u32,
    args: Direct3D12::ID3D12Resource,
    args_offset: u64,
    count: Option<Direct3D12::ID3D12Resource>,
    count_offset: u64,
}

pub(super) enum Op {
    BeginEvent(Box<[u8]>),
    EndEvent,
    SetMarker(Box<[u8]>),
    /// Turu (R4): D3D12 allows at most 2 descriptor heaps; stored inline with zero heap alloc.
    SetDescriptorHeaps([Option<Direct3D12::ID3D12DescriptorHeap>; 2]),
    /// Single vertex buffer bind (the hot path) stored inline; multi-bind falls back to boxed slice.
    VertexBuffer(u32, Direct3D12::D3D12_VERTEX_BUFFER_VIEW),
    VertexBuffers(u32, Box<[Direct3D12::D3D12_VERTEX_BUFFER_VIEW]>),
    GraphicsConstant(u32, u32, u32),
    ComputeConstant(u32, u32, u32),
    GraphicsTable(u32, Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE),
    ComputeTable(u32, Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE),
    GraphicsCbv(u32, u64),
    ComputeCbv(u32, u64),
    /// `(start, len)` into [`RecordedOps::barriers`].
    Barriers(u32, u32),
    CopyBufferRegion(Box<CopyBufferRegionOp>),
    /// Bitwise copies of the locations: they don't own their resource references.
    CopyTextureRegion(Box<CopyTextureRegionOp>),
    BeginQuery(
        Direct3D12::ID3D12QueryHeap,
        Direct3D12::D3D12_QUERY_TYPE,
        u32,
    ),
    EndQuery(
        Direct3D12::ID3D12QueryHeap,
        Direct3D12::D3D12_QUERY_TYPE,
        u32,
    ),
    ResolveQueryData(Box<ResolveQueryDataOp>),
    /// Inline fast path for `count <= 1` render targets.
    RenderTarget {
        rtv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        dsv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        has_rtv: bool,
        has_dsv: bool,
    },
    RenderTargets(Box<RenderTargetsOp>),
    ClearRtv(Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE, [f32; 4]),
    ClearRtvRects(Box<ClearRtvRectsOp>),
    ClearDsv {
        dsv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: Direct3D12::D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
    },
    ClearDsvRects(Box<ClearDsvRectsOp>),
    Viewport(Direct3D12::D3D12_VIEWPORT),
    Viewports(Box<[Direct3D12::D3D12_VIEWPORT]>),
    Scissor(Foundation::RECT),
    Scissors(Box<[Foundation::RECT]>),
    ResolveSubresource(Box<ResolveSubresourceOp>),
    GraphicsRootSignature(Option<Direct3D12::ID3D12RootSignature>),
    ComputeRootSignature(Option<Direct3D12::ID3D12RootSignature>),
    PipelineState(Direct3D12::ID3D12PipelineState),
    Topology(Direct3D::D3D_PRIMITIVE_TOPOLOGY),
    IndexBuffer(Option<Direct3D12::D3D12_INDEX_BUFFER_VIEW>),
    StencilRef(u32),
    BlendFactor(Option<[f32; 4]>),
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    Dispatch(u32, u32, u32),
    ExecuteIndirect(Box<ExecuteIndirectOp>),
}

// Turu (R4): guard against silently re-bloating `Op` (was ~160 bytes before boxing rare variants).
const _: () = assert!(size_of::<Op>() <= 32);

/// Turu (R4): recorded ops paired with their recycled barrier side buffer.
#[derive(Default)]
pub(super) struct RecordedOps {
    ops: Vec<Op>,
    /// Bitwise copies: they don't own their resource references.
    barriers: Vec<ManuallyDrop<Direct3D12::D3D12_RESOURCE_BARRIER>>,
}

impl RecordedOps {
    pub(super) fn len(&self) -> usize {
        self.ops.len()
    }

    pub(super) fn ops_capacity(&self) -> usize {
        self.ops.capacity()
    }

    pub(super) fn barriers_capacity(&self) -> usize {
        self.barriers.capacity()
    }

    pub(super) fn clear(&mut self) {
        self.ops.clear();
        self.barriers.clear();
    }
}

/// Records the calls the encoder makes, in order (see the module docs).
///
/// # Safety
///
/// Methods on `Recorder` mirror `ID3D12GraphicsCommandList`: any raw pointer arguments must be
/// valid for reads of the specified length, and resources referenced via raw pointers in
/// `ResourceBarrier` / `CopyTextureRegion` must stay alive until GPU execution completes.
pub(super) struct Recorder {
    recorded: RecordedOps,
}

// SAFETY: the COM objects `Op` holds are free-threaded; `Recorder` and `RecordedOps` only
// mutate through `&mut self`.
unsafe impl Send for Op {}
unsafe impl Sync for Op {}
unsafe impl Send for RecordedOps {}
unsafe impl Sync for RecordedOps {}

fn marker_bytes(data: Option<*const ffi::c_void>, size: u32) -> Box<[u8]> {
    match data {
        // SAFETY: the caller passes `size` readable bytes, as for the real call.
        Some(data) if size > 0 => unsafe {
            core::slice::from_raw_parts(data.cast::<u8>(), size as usize)
                .to_vec()
                .into_boxed_slice()
        },
        _ => Box::new([]),
    }
}

impl Recorder {
    pub(super) fn new(recorded: RecordedOps) -> Self {
        Self { recorded }
    }

    pub(super) fn into_ops(self) -> RecordedOps {
        self.recorded
    }

    #[inline]
    fn push(&mut self, op: Op) {
        self.recorded.ops.push(op);
    }

    pub(super) unsafe fn BeginEvent(
        &mut self,
        _metadata: u32,
        data: Option<*const ffi::c_void>,
        size: u32,
    ) {
        self.push(Op::BeginEvent(marker_bytes(data, size)));
    }
    pub(super) unsafe fn EndEvent(&mut self) {
        self.push(Op::EndEvent);
    }
    pub(super) unsafe fn SetMarker(
        &mut self,
        _metadata: u32,
        data: Option<*const ffi::c_void>,
        size: u32,
    ) {
        self.push(Op::SetMarker(marker_bytes(data, size)));
    }
    pub(super) unsafe fn SetDescriptorHeaps(
        &mut self,
        heaps: &[Option<Direct3D12::ID3D12DescriptorHeap>],
    ) {
        // Turu (R4): skip empty `SetDescriptorHeaps(&[])` (emitted by `end_pass` and ignored by
        // `replay`) and store the up-to-2 heaps inline with zero heap allocation.
        if heaps.is_empty() {
            return;
        }
        debug_assert!(
            heaps.len() <= 2,
            "D3D12 supports at most 2 descriptor heaps, got {}",
            heaps.len()
        );
        let pair = [
            heaps.first().and_then(Clone::clone),
            heaps.get(1).and_then(Clone::clone),
        ];
        self.push(Op::SetDescriptorHeaps(pair));
    }
    pub(super) unsafe fn IASetVertexBuffers(
        &mut self,
        start: u32,
        views: Option<&[Direct3D12::D3D12_VERTEX_BUFFER_VIEW]>,
    ) {
        let views = views.unwrap_or_default();
        if let [view] = views {
            self.push(Op::VertexBuffer(start, *view));
        } else {
            self.push(Op::VertexBuffers(start, views.to_vec().into_boxed_slice()));
        }
    }
    pub(super) unsafe fn SetGraphicsRoot32BitConstant(
        &mut self,
        index: u32,
        value: u32,
        offset: u32,
    ) {
        self.push(Op::GraphicsConstant(index, value, offset));
    }
    pub(super) unsafe fn SetComputeRoot32BitConstant(
        &mut self,
        index: u32,
        value: u32,
        offset: u32,
    ) {
        self.push(Op::ComputeConstant(index, value, offset));
    }
    pub(super) unsafe fn SetGraphicsRootDescriptorTable(
        &mut self,
        index: u32,
        table: Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.push(Op::GraphicsTable(index, table));
    }
    pub(super) unsafe fn SetComputeRootDescriptorTable(
        &mut self,
        index: u32,
        table: Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.push(Op::ComputeTable(index, table));
    }
    pub(super) unsafe fn SetGraphicsRootConstantBufferView(&mut self, index: u32, address: u64) {
        self.push(Op::GraphicsCbv(index, address));
    }
    pub(super) unsafe fn SetComputeRootConstantBufferView(&mut self, index: u32, address: u64) {
        self.push(Op::ComputeCbv(index, address));
    }
    pub(super) unsafe fn ResourceBarrier(
        &mut self,
        barriers: &[Direct3D12::D3D12_RESOURCE_BARRIER],
    ) {
        if barriers.is_empty() {
            return;
        }
        let start = u32::try_from(self.recorded.barriers.len())
            .expect("recorded D3D12 barrier offset overflow");
        let len =
            u32::try_from(barriers.len()).expect("recorded D3D12 barrier slice length overflow");
        start
            .checked_add(len)
            .expect("recorded D3D12 barrier range overflow");
        // SAFETY: bitwise copies, never dropped (no reference counts change), see `RecordedOps`.
        self.recorded.barriers.extend(
            barriers
                .iter()
                .map(|barrier| ManuallyDrop::new(unsafe { ptr::read(barrier) })),
        );
        self.push(Op::Barriers(start, len));
    }
    pub(super) unsafe fn CopyBufferRegion(
        &mut self,
        dst: &Direct3D12::ID3D12Resource,
        dst_offset: u64,
        src: &Direct3D12::ID3D12Resource,
        src_offset: u64,
        size: u64,
    ) {
        self.push(Op::CopyBufferRegion(Box::new(CopyBufferRegionOp {
            dst: dst.clone(),
            dst_offset,
            src: src.clone(),
            src_offset,
            size,
        })));
    }
    pub(super) unsafe fn CopyTextureRegion(
        &mut self,
        dst: *const Direct3D12::D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        src: *const Direct3D12::D3D12_TEXTURE_COPY_LOCATION,
        src_box: Option<*const Direct3D12::D3D12_BOX>,
    ) {
        // SAFETY: valid pointers from the caller; bitwise copies, see `Op::CopyTextureRegion`.
        unsafe {
            self.push(Op::CopyTextureRegion(Box::new(CopyTextureRegionOp {
                dst: ManuallyDrop::new(ptr::read(dst)),
                x,
                y,
                z,
                src: ManuallyDrop::new(ptr::read(src)),
                src_box: src_box.map(|b| *b),
            })));
        }
    }
    pub(super) unsafe fn BeginQuery(
        &mut self,
        heap: &Direct3D12::ID3D12QueryHeap,
        ty: Direct3D12::D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.push(Op::BeginQuery(heap.clone(), ty, index));
    }
    pub(super) unsafe fn EndQuery(
        &mut self,
        heap: &Direct3D12::ID3D12QueryHeap,
        ty: Direct3D12::D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.push(Op::EndQuery(heap.clone(), ty, index));
    }
    pub(super) unsafe fn ResolveQueryData(
        &mut self,
        heap: &Direct3D12::ID3D12QueryHeap,
        ty: Direct3D12::D3D12_QUERY_TYPE,
        start: u32,
        count: u32,
        dst: &Direct3D12::ID3D12Resource,
        offset: u64,
    ) {
        self.push(Op::ResolveQueryData(Box::new(ResolveQueryDataOp {
            heap: heap.clone(),
            ty,
            start,
            count,
            dst: dst.clone(),
            offset,
        })));
    }
    pub(super) unsafe fn OMSetRenderTargets(
        &mut self,
        count: u32,
        rtvs: Option<*const Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE>,
        single_range: bool,
        dsv: Option<*const Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) {
        let dsv = dsv.map(|dsv| unsafe { *dsv });
        if count <= 1 {
            let rtv = match rtvs {
                Some(rtvs) if count == 1 => Some(unsafe { *rtvs }),
                _ => None,
            };
            self.push(Op::RenderTarget {
                rtv: rtv.unwrap_or_default(),
                dsv: dsv.unwrap_or_default(),
                has_rtv: rtv.is_some(),
                has_dsv: dsv.is_some(),
            });
            return;
        }
        // A single-handle range passes one handle; otherwise `count` handles.
        let len = if single_range { 1 } else { count as usize };
        // SAFETY: the caller passes `len` readable handles and a valid DSV pointer.
        let rtvs = match rtvs {
            Some(rtvs) => unsafe {
                core::slice::from_raw_parts(rtvs, len)
                    .to_vec()
                    .into_boxed_slice()
            },
            None => Box::new([]),
        };
        self.push(Op::RenderTargets(Box::new(RenderTargetsOp {
            count,
            rtvs,
            single_range,
            dsv,
        })));
    }
    pub(super) unsafe fn ClearRenderTargetView(
        &mut self,
        rtv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        color: &[f32; 4],
        rects: Option<&[Foundation::RECT]>,
    ) {
        match rects {
            None => self.push(Op::ClearRtv(rtv, *color)),
            Some(rects) => self.push(Op::ClearRtvRects(Box::new(ClearRtvRectsOp {
                rtv,
                color: *color,
                rects: rects.to_vec().into_boxed_slice(),
            }))),
        }
    }
    pub(super) unsafe fn ClearDepthStencilView(
        &mut self,
        dsv: Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: Direct3D12::D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        rects: Option<&[Foundation::RECT]>,
    ) {
        match rects {
            None => self.push(Op::ClearDsv {
                dsv,
                flags,
                depth,
                stencil,
            }),
            Some(rects) => self.push(Op::ClearDsvRects(Box::new(ClearDsvRectsOp {
                dsv,
                flags,
                depth,
                stencil,
                rects: rects.to_vec().into_boxed_slice(),
            }))),
        }
    }
    pub(super) unsafe fn RSSetViewports(&mut self, viewports: &[Direct3D12::D3D12_VIEWPORT]) {
        if let [vp] = viewports {
            self.push(Op::Viewport(*vp));
        } else {
            self.push(Op::Viewports(viewports.to_vec().into_boxed_slice()));
        }
    }
    pub(super) unsafe fn RSSetScissorRects(&mut self, rects: &[Foundation::RECT]) {
        if let [rect] = rects {
            self.push(Op::Scissor(*rect));
        } else {
            self.push(Op::Scissors(rects.to_vec().into_boxed_slice()));
        }
    }
    pub(super) unsafe fn ResolveSubresource(
        &mut self,
        dst: &Direct3D12::ID3D12Resource,
        dst_sub: u32,
        src: &Direct3D12::ID3D12Resource,
        src_sub: u32,
        format: Dxgi::Common::DXGI_FORMAT,
    ) {
        self.push(Op::ResolveSubresource(Box::new(ResolveSubresourceOp {
            dst: dst.clone(),
            dst_sub,
            src: src.clone(),
            src_sub,
            format,
        })));
    }
    pub(super) unsafe fn SetGraphicsRootSignature(
        &mut self,
        signature: Option<&Direct3D12::ID3D12RootSignature>,
    ) {
        self.push(Op::GraphicsRootSignature(signature.cloned()));
    }
    pub(super) unsafe fn SetComputeRootSignature(
        &mut self,
        signature: Option<&Direct3D12::ID3D12RootSignature>,
    ) {
        self.push(Op::ComputeRootSignature(signature.cloned()));
    }
    pub(super) unsafe fn SetPipelineState(&mut self, pipeline: &Direct3D12::ID3D12PipelineState) {
        self.push(Op::PipelineState(pipeline.clone()));
    }
    pub(super) unsafe fn IASetPrimitiveTopology(
        &mut self,
        topology: Direct3D::D3D_PRIMITIVE_TOPOLOGY,
    ) {
        self.push(Op::Topology(topology));
    }
    pub(super) unsafe fn IASetIndexBuffer(
        &mut self,
        view: Option<*const Direct3D12::D3D12_INDEX_BUFFER_VIEW>,
    ) {
        // SAFETY: a valid pointer from the caller.
        self.push(Op::IndexBuffer(view.map(|view| unsafe { *view })));
    }
    pub(super) unsafe fn OMSetStencilRef(&mut self, value: u32) {
        self.push(Op::StencilRef(value));
    }
    pub(super) unsafe fn OMSetBlendFactor(&mut self, color: Option<&[f32; 4]>) {
        self.push(Op::BlendFactor(color.copied()));
    }
    pub(super) unsafe fn DrawInstanced(
        &mut self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.push(Op::Draw(vertices, instances, first_vertex, first_instance));
    }
    pub(super) unsafe fn DrawIndexedInstanced(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        self.push(Op::DrawIndexed(
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        ));
    }
    pub(super) unsafe fn Dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.push(Op::Dispatch(x, y, z));
    }
    pub(super) unsafe fn ExecuteIndirect<'a>(
        &mut self,
        signature: &Direct3D12::ID3D12CommandSignature,
        max_count: u32,
        args: &Direct3D12::ID3D12Resource,
        args_offset: u64,
        count: impl Into<Option<&'a Direct3D12::ID3D12Resource>>,
        count_offset: u64,
    ) {
        let count = count.into();
        self.push(Op::ExecuteIndirect(Box::new(ExecuteIndirectOp {
            signature: signature.clone(),
            max_count,
            args: args.clone(),
            args_offset,
            count: count.cloned(),
            count_offset,
        })));
    }
}

/// What the list being replayed into currently has bound (see `replay`).
///
/// Raw COM pointer addresses (`heaps`, `graphics_root_sig`, `compute_root_sig`, `pipeline`) are
/// valid for deduplication across a merged run because `wgpu-core`'s command buffer `Tracker`
/// (and `DeviceShared` for descriptor heaps) keeps those objects alive until GPU execution
/// completes, preventing COM address reuse within a single `merge_command_buffers` pass.
#[derive(Default)]
pub(super) struct ReplayState {
    heaps: [usize; 2],
    graphics_root_sig: Option<usize>,
    compute_root_sig: Option<usize>,
    pipeline: Option<usize>,
    topology: Option<Direct3D::D3D_PRIMITIVE_TOPOLOGY>,
    stencil_ref: Option<u32>,
    viewport: Option<[u32; 6]>,
    scissor: Option<[i32; 4]>,
}

#[inline]
fn viewport_bits(vp: &Direct3D12::D3D12_VIEWPORT) -> [u32; 6] {
    [
        vp.TopLeftX.to_bits(),
        vp.TopLeftY.to_bits(),
        vp.Width.to_bits(),
        vp.Height.to_bits(),
        vp.MinDepth.to_bits(),
        vp.MaxDepth.to_bits(),
    ]
}

#[inline]
fn scissor_key(r: &Foundation::RECT) -> [i32; 4] {
    [r.left, r.top, r.right, r.bottom]
}

/// Plays `recorded` into `list`, in order. Consecutive passes in one list skip redundant
/// state binds (descriptor heaps, root signatures, pipeline state, topology, stencil ref,
/// single viewport/scissor) tracked in `state`.
///
/// # Safety
///
/// `list` must be an open `ID3D12GraphicsCommandList`, every resource referenced by raw pointer
/// in `recorded` (barriers and texture copy locations) must remain alive until GPU execution of
/// `list` completes, and every descriptor heap, root signature, and pipeline state deduplicated
/// by raw pointer in `state` must remain alive across the entire merged run.
pub(super) unsafe fn replay(
    recorded: &mut RecordedOps,
    list: &Direct3D12::ID3D12GraphicsCommandList,
    state: &mut ReplayState,
) {
    let barriers = &recorded.barriers;
    for op in recorded.ops.drain(..) {
        // SAFETY: the same calls with the same arguments the encoder would have made directly.
        unsafe {
            match op {
                Op::BeginEvent(bytes) => list.BeginEvent(
                    0,
                    (!bytes.is_empty()).then(|| bytes.as_ptr().cast()),
                    bytes.len() as u32,
                ),
                Op::EndEvent => list.EndEvent(),
                Op::SetMarker(bytes) => list.SetMarker(
                    0,
                    (!bytes.is_empty()).then(|| bytes.as_ptr().cast()),
                    bytes.len() as u32,
                ),
                Op::SetDescriptorHeaps(heaps) => {
                    let raw = [
                        heaps[0].as_ref().map_or(0, |h| h.as_raw() as usize),
                        heaps[1].as_ref().map_or(0, |h| h.as_raw() as usize),
                    ];
                    if raw != state.heaps {
                        let slice = if heaps[1].is_some() {
                            &heaps[..]
                        } else {
                            &heaps[..1]
                        };
                        list.SetDescriptorHeaps(slice);
                        state.heaps = raw;
                    }
                }
                Op::VertexBuffer(start, view) => {
                    list.IASetVertexBuffers(start, Some(core::slice::from_ref(&view)))
                }
                Op::VertexBuffers(start, views) => list.IASetVertexBuffers(start, Some(&views)),
                Op::GraphicsConstant(i, v, o) => list.SetGraphicsRoot32BitConstant(i, v, o),
                Op::ComputeConstant(i, v, o) => list.SetComputeRoot32BitConstant(i, v, o),
                Op::GraphicsTable(i, t) => list.SetGraphicsRootDescriptorTable(i, t),
                Op::ComputeTable(i, t) => list.SetComputeRootDescriptorTable(i, t),
                Op::GraphicsCbv(i, a) => list.SetGraphicsRootConstantBufferView(i, a),
                Op::ComputeCbv(i, a) => list.SetComputeRootConstantBufferView(i, a),
                Op::Barriers(start, len) => {
                    let start = start as usize;
                    let slice = &barriers[start..start + len as usize];
                    // `ManuallyDrop<T>` has the same layout as `T`.
                    let raw: &[Direct3D12::D3D12_RESOURCE_BARRIER] =
                        core::slice::from_raw_parts(slice.as_ptr().cast(), slice.len());
                    list.ResourceBarrier(raw);
                }
                Op::CopyBufferRegion(op) => {
                    list.CopyBufferRegion(&op.dst, op.dst_offset, &op.src, op.src_offset, op.size)
                }
                Op::CopyTextureRegion(op) => list.CopyTextureRegion(
                    &*op.dst,
                    op.x,
                    op.y,
                    op.z,
                    &*op.src,
                    op.src_box.as_ref().map(ptr::from_ref),
                ),
                Op::BeginQuery(heap, ty, index) => list.BeginQuery(&heap, ty, index),
                Op::EndQuery(heap, ty, index) => list.EndQuery(&heap, ty, index),
                Op::ResolveQueryData(op) => {
                    list.ResolveQueryData(&op.heap, op.ty, op.start, op.count, &op.dst, op.offset)
                }
                Op::RenderTarget {
                    rtv,
                    dsv,
                    has_rtv,
                    has_dsv,
                } => list.OMSetRenderTargets(
                    u32::from(has_rtv),
                    has_rtv.then(|| ptr::from_ref(&rtv)),
                    false,
                    has_dsv.then(|| ptr::from_ref(&dsv)),
                ),
                Op::RenderTargets(op) => list.OMSetRenderTargets(
                    op.count,
                    (!op.rtvs.is_empty()).then(|| op.rtvs.as_ptr()),
                    op.single_range,
                    op.dsv.as_ref().map(ptr::from_ref),
                ),
                Op::ClearRtv(rtv, color) => list.ClearRenderTargetView(rtv, &color, None),
                Op::ClearRtvRects(op) => {
                    list.ClearRenderTargetView(op.rtv, &op.color, Some(&op.rects))
                }
                Op::ClearDsv {
                    dsv,
                    flags,
                    depth,
                    stencil,
                } => list.ClearDepthStencilView(dsv, flags, depth, stencil, None),
                Op::ClearDsvRects(op) => list.ClearDepthStencilView(
                    op.dsv,
                    op.flags,
                    op.depth,
                    op.stencil,
                    Some(&op.rects),
                ),
                Op::Viewport(vp) => {
                    let key = viewport_bits(&vp);
                    if state.viewport != Some(key) {
                        list.RSSetViewports(core::slice::from_ref(&vp));
                        state.viewport = Some(key);
                    }
                }
                Op::Viewports(viewports) => {
                    state.viewport = None;
                    list.RSSetViewports(&viewports);
                }
                Op::Scissor(rect) => {
                    let key = scissor_key(&rect);
                    if state.scissor != Some(key) {
                        list.RSSetScissorRects(core::slice::from_ref(&rect));
                        state.scissor = Some(key);
                    }
                }
                Op::Scissors(rects) => {
                    state.scissor = None;
                    list.RSSetScissorRects(&rects);
                }
                Op::ResolveSubresource(op) => {
                    list.ResolveSubresource(&op.dst, op.dst_sub, &op.src, op.src_sub, op.format)
                }
                Op::GraphicsRootSignature(signature) => {
                    let raw = signature.as_ref().map_or(0, |s| s.as_raw() as usize);
                    if state.graphics_root_sig != Some(raw) {
                        list.SetGraphicsRootSignature(signature.as_ref());
                        state.graphics_root_sig = Some(raw);
                    }
                }
                Op::ComputeRootSignature(signature) => {
                    let raw = signature.as_ref().map_or(0, |s| s.as_raw() as usize);
                    if state.compute_root_sig != Some(raw) {
                        list.SetComputeRootSignature(signature.as_ref());
                        state.compute_root_sig = Some(raw);
                    }
                }
                Op::PipelineState(pipeline) => {
                    let raw = pipeline.as_raw() as usize;
                    if state.pipeline != Some(raw) {
                        list.SetPipelineState(&pipeline);
                        state.pipeline = Some(raw);
                    }
                }
                Op::Topology(topology) => {
                    if state.topology != Some(topology) {
                        list.IASetPrimitiveTopology(topology);
                        state.topology = Some(topology);
                    }
                }
                Op::IndexBuffer(view) => list.IASetIndexBuffer(view.as_ref().map(ptr::from_ref)),
                Op::StencilRef(value) => {
                    if state.stencil_ref != Some(value) {
                        list.OMSetStencilRef(value);
                        state.stencil_ref = Some(value);
                    }
                }
                Op::BlendFactor(color) => list.OMSetBlendFactor(color.as_ref()),
                Op::Draw(a, b, c, d) => list.DrawInstanced(a, b, c, d),
                Op::DrawIndexed(a, b, c, d, e) => list.DrawIndexedInstanced(a, b, c, d, e),
                Op::Dispatch(x, y, z) => list.Dispatch(x, y, z),
                Op::ExecuteIndirect(op) => list.ExecuteIndirect(
                    &op.signature,
                    op.max_count,
                    &op.args,
                    op.args_offset,
                    op.count.as_ref(),
                    op.count_offset,
                ),
            }
        }
    }
    recorded.barriers.clear();
}
