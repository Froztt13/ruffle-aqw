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
        let expected = iter.len();
        let Some(byte_len) = expected.checked_mul(elem_size) else {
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
        for item in iter.take(expected) {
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

#[cfg(test)]
mod tests {
    use super::*;

    struct LyingExactIter {
        reported: usize,
        remaining: usize,
    }

    impl Iterator for LyingExactIter {
        type Item = u32;

        fn next(&mut self) -> Option<u32> {
            if self.remaining == 0 {
                return None;
            }
            self.remaining -= 1;
            Some(0x1122_3344)
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (self.reported, Some(self.reported))
        }
    }

    impl ExactSizeIterator for LyingExactIter {}

    #[test]
    fn add_strided_iter_aligns_streams_and_respects_limit() {
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        let mut builder = BufferBuilder::new(&limits, 0);
        builder.set_buffer_limit(16);

        // Seed 2 bytes so the next u32 write must pad to offset 4.
        let r0 = builder.add_strided_iter([1u16].into_iter()).unwrap();
        assert_eq!(r0, 0..2);

        let r1 = builder
            .add_strided_iter([0xAABB_CCDDu32, 0x0102_0304u32].into_iter())
            .unwrap();
        assert_eq!(r1, 4..12);
        assert_eq!(&builder.bytes()[2..4], &[0, 0]);
        assert_eq!(
            &builder.bytes()[4..12],
            bytemuck::cast_slice(&[0xAABB_CCDDu32, 0x0102_0304u32])
        );

        // Empty iterator at aligned offset succeeds without growing.
        let r2 = builder
            .add_strided_iter(core::iter::empty::<u32>())
            .unwrap();
        assert_eq!(r2, 12..12);

        // Exceeding `limit` returns `Err(BufferFull)` without mutating `inner`.
        assert!(builder.add_strided_iter([1u32, 2u32].into_iter()).is_err());
        assert_eq!(builder.bytes().len(), 12);

        // A lying `ExactSizeIterator` that yields more than `len()` is capped at `len()`.
        let r3 = builder
            .add_strided_iter(LyingExactIter {
                reported: 1,
                remaining: 5,
            })
            .unwrap();
        assert_eq!(r3, 12..16);
        assert_eq!(builder.bytes().len(), 16);
    }
}
