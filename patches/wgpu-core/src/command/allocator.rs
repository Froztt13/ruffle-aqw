#[cfg(feature = "std")]
use alloc::sync::Weak;
use alloc::{boxed::Box, sync::Arc, vec::Vec};

use crate::lock::{rank, Mutex};

/// Turu (R3): default cap on pooled free [`wgpu_hal::CommandEncoder`]s per device.
///
/// Parallel segment encoding across several frames in flight can spike to 200+ encoders in
/// crowded AQW rooms. On D3D12 (`ID3D12CommandAllocator`) and Vulkan (`VkCommandPool`),
/// resetting an allocator does not return committed backing pages to the OS, so capping the
/// free pool drops excess allocators when leaving a crowded room. Override with
/// `WGPU_MAX_FREE_ENCODERS` (`0` drops every returned encoder).
const DEFAULT_MAX_FREE_ENCODERS: usize = 64;

#[cfg(feature = "std")]
type PoolVec = Mutex<Vec<Box<dyn hal::DynCommandEncoder>>>;

#[cfg(feature = "std")]
static POOLS: parking_lot::Mutex<Vec<Weak<PoolVec>>> = parking_lot::Mutex::new(Vec::new());

fn max_free_encoders() -> usize {
    #[cfg(feature = "std")]
    {
        static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *LIMIT.get_or_init(|| {
            std::env::var("WGPU_MAX_FREE_ENCODERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_MAX_FREE_ENCODERS)
        })
    }
    #[cfg(not(feature = "std"))]
    {
        DEFAULT_MAX_FREE_ENCODERS
    }
}

/// A pool of free [`wgpu_hal::CommandEncoder`]s, owned by a `Device`.
///
/// Each encoder in this list is in the "closed" state.
///
/// Since a raw [`CommandEncoder`][ce] is itself a pool for allocating
/// raw [`CommandBuffer`][cb]s, this is a pool of pools.
///
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
/// [ce]: hal::CommandEncoder
/// [cb]: hal::Api::CommandBuffer
pub(crate) struct CommandAllocator {
    free_encoders: Arc<Mutex<Vec<Box<dyn hal::DynCommandEncoder>>>>,
}

impl CommandAllocator {
    pub(crate) fn new() -> Self {
        let free_encoders = Arc::new(Mutex::new(
            rank::COMMAND_ALLOCATOR_FREE_ENCODERS,
            Vec::new(),
        ));
        #[cfg(feature = "std")]
        {
            let mut pools = POOLS.lock();
            pools.retain(|w| w.strong_count() > 0);
            pools.push(Arc::downgrade(&free_encoders));
        }
        Self { free_encoders }
    }

    /// Return a fresh [`wgpu_hal::CommandEncoder`] in the "closed" state.
    ///
    /// If we have free encoders in the pool, take one of those. Otherwise,
    /// create a new one on `device`.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub(crate) fn acquire_encoder(
        &self,
        device: &dyn hal::DynDevice,
        queue: &dyn hal::DynQueue,
    ) -> Result<Box<dyn hal::DynCommandEncoder>, hal::DeviceError> {
        let mut free_encoders = self.free_encoders.lock();
        match free_encoders.pop() {
            Some(encoder) => Ok(encoder),
            None => unsafe {
                let hal_desc = hal::CommandEncoderDescriptor { label: None, queue };
                device.create_command_encoder(&hal_desc)
            },
        }
    }

    /// Add `encoder` back to the free pool, or drop it outside the lock if the pool is full.
    pub(crate) fn release_encoder(&self, encoder: Box<dyn hal::DynCommandEncoder>) {
        let overflow = {
            let mut free_encoders = self.free_encoders.lock();
            push_capped(&mut free_encoders, encoder, max_free_encoders())
        };
        drop(overflow);
    }
}

fn push_capped<T>(pool: &mut Vec<T>, item: T, max_free: usize) -> Option<T> {
    if pool.len() < max_free {
        pool.push(item);
        None
    } else {
        Some(item)
    }
}

fn drain_excess<T>(pool: &mut Vec<T>, keep: usize) -> Vec<T> {
    if pool.len() <= keep {
        return Vec::new();
    }
    pool.drain(keep..).collect()
}

/// Turu (R3): trims every live device's free command encoder pool down to `keep` encoders,
/// dropping excess encoders outside the pool locks.
///
/// Dropping a pooled `DynCommandEncoder` remains sound even if its `wgpu_core::Device` drops
/// concurrently while `trim_all` holds `Arc<PoolVec>`, because every HAL backend's
/// `CommandEncoder` retains its own `Arc`/COM reference to shared device state.
#[cfg(feature = "std")]
pub(crate) fn trim_all(keep: usize) {
    let live: Vec<Arc<PoolVec>> = {
        let mut pools = POOLS.lock();
        pools.retain(|w| w.strong_count() > 0);
        pools.iter().filter_map(Weak::upgrade).collect()
    };
    for pool in live {
        let dropped = {
            let mut free_encoders = pool.lock();
            drain_excess(&mut free_encoders, keep)
        };
        drop(dropped);
    }
}

#[cfg(not(feature = "std"))]
pub(crate) fn trim_all(_keep: usize) {}

#[cfg(test)]
mod tests {
    use super::{drain_excess, push_capped};
    use alloc::{sync::Arc, vec::Vec};
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn push_capped_respects_limit_and_returns_overflow() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut pool = Vec::new();

        // Cap of 0 rejects every item immediately.
        assert!(push_capped(&mut pool, DropCounter(drops.clone()), 0).is_some());
        assert_eq!(pool.len(), 0);
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        // Cap of 2 retains 2 items and returns the 3rd for dropping outside the lock.
        assert!(push_capped(&mut pool, DropCounter(drops.clone()), 2).is_none());
        assert!(push_capped(&mut pool, DropCounter(drops.clone()), 2).is_none());
        assert_eq!(pool.len(), 2);
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        let overflow = push_capped(&mut pool, DropCounter(drops.clone()), 2);
        assert!(overflow.is_some());
        assert_eq!(pool.len(), 2);
        drop(overflow);
        assert_eq!(drops.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn drain_excess_trims_to_keep_and_preserves_smaller_pools() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut pool: Vec<_> = (0..5).map(|_| DropCounter(drops.clone())).collect();

        // Trimming to >= len is a no-op.
        let none = drain_excess(&mut pool, 5);
        assert!(none.is_empty());
        assert_eq!(pool.len(), 5);
        assert_eq!(drops.load(Ordering::Relaxed), 0);

        // Trimming to 2 drains 3 items for dropping outside the lock.
        let excess = drain_excess(&mut pool, 2);
        assert_eq!(pool.len(), 2);
        assert_eq!(excess.len(), 3);
        drop(excess);
        assert_eq!(drops.load(Ordering::Relaxed), 3);
    }
}
