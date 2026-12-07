use bytemuck::{AnyBitPattern, NoUninit};
use std::ops::Range;
use wgpu::BufferAddress;

pub struct BufferBuilder {
    inner: Vec<u8>,
    align_mask: usize,
    limit: u64,
}

#[derive(Debug, Copy, Clone)]
pub struct BufferFull;

impl BufferBuilder {
    pub fn new(limits: &wgpu::Limits, alignment: u32) -> Self {
        Self {
            inner: Vec::new(),
            align_mask: if alignment > 0 {
                assert!(alignment.is_power_of_two());
                (alignment - 1) as usize
            } else {
                0
            },
            limit: limits.max_buffer_size,
        }
    }

    pub fn set_buffer_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    pub fn add<T: NoUninit + AnyBitPattern>(
        &mut self,
        value: &[T],
    ) -> Result<Range<wgpu::BufferAddress>, BufferFull> {
        let start_pos = if !self.inner.is_empty() {
            if self.align_mask > 0 {
                // Pad the internal buffer to match alignment requirements
                // Pad on creation so that we don't wastefully pad the end of the buffer
                (self.inner.len() + self.align_mask) & !self.align_mask
            } else {
                self.inner.len()
            }
        } else {
            0
        };

        let slice = bytemuck::cast_slice(value);
        if (start_pos + slice.len()) as u64 > self.limit {
            return Err(BufferFull);
        }

        if start_pos > 0 && self.align_mask > 0 {
            self.inner.resize(start_pos, 0);
        }

        self.inner.extend_from_slice(slice);
        Ok((start_pos as wgpu::BufferAddress)..(self.inner.len() as wgpu::BufferAddress))
    }

    /// AQW build: `add`, starting at a multiple of the element size (vertices: see
    /// `CommandRenderer::render_shape`).
    pub fn add_strided<T: NoUninit + AnyBitPattern>(
        &mut self,
        value: &[T],
    ) -> Result<Range<wgpu::BufferAddress>, BufferFull> {
        let start = self
            .inner
            .len()
            .next_multiple_of(std::mem::size_of::<T>().max(1));
        if (start + std::mem::size_of_val(value)) as u64 > self.limit {
            return Err(BufferFull);
        }
        self.inner.resize(start, 0);
        self.inner.extend_from_slice(bytemuck::cast_slice(value));
        Ok((start as wgpu::BufferAddress)..(self.inner.len() as wgpu::BufferAddress))
    }

    /// Turu (R6): like [`Self::add_strided`], streaming converted elements directly into the
    /// backing byte buffer without collecting an intermediate `Vec`.
    pub fn add_strided_iter<T: NoUninit>(
        &mut self,
        iter: impl ExactSizeIterator<Item = T>,
    ) -> Result<Range<wgpu::BufferAddress>, BufferFull> {
        let elem_size = std::mem::size_of::<T>();
        let start = self.inner.len().next_multiple_of(elem_size.max(1));
        let Some(byte_len) = iter.len().checked_mul(elem_size) else {
            return Err(BufferFull);
        };
        let Some(end) = start.checked_add(byte_len) else {
            return Err(BufferFull);
        };
        if end as u64 > self.limit {
            return Err(BufferFull);
        }
        self.inner.reserve(end - self.inner.len());
        self.inner.resize(start, 0);
        for item in iter {
            self.inner.extend_from_slice(bytemuck::bytes_of(&item));
        }
        Ok((start as wgpu::BufferAddress)..(self.inner.len() as wgpu::BufferAddress))
    }

    /// AQW build: the bytes added so far (see `crate::arena`).
    pub fn bytes(&self) -> &[u8] {
        &self.inner
    }

    pub fn copy_to(
        self,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
    ) {
        if let Some(length) = wgpu::BufferSize::new(self.inner.len() as u64) {
            let mut view = crate::utils::staging_write(
                &mut *staging_belt,
                encoder,
                buffer,
                BufferAddress::default(),
                length,
            );
            view.copy_from_slice(&self.inner);
        }
    }
}
