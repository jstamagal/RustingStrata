//! The worker's wait for a layer's request on Vulkan (local carry, from kiran-plasma-ai's RDNA2 fork).
//!
//! Upstream's `wait_req_hot` wakes every pool thread and spins them for up to 2 ms per layer, so the expert pass that
//! follows starts on awake threads. That is a measured win on CUDA. On Vulkan, decode with experts on the CPU kept
//! the whole pool at 100% for every layer: on a V620 (Qwen3.6-35B-A3B Q4_K_XL, 2249 of 10240 experts in VRAM) the
//! process burned 91 s of CPU for a 12 s bench, and decode ran 74 tok/s. Waiting on the request thread alone, with
//! a short spin and then naps that grow to 500 us, burned 31 s and decoded 77-80 tok/s.
//! `STRATA_WORKER_SPIN=1` restores upstream's spinning wait on Vulkan too.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Whether the worker of a run on `backend` waits with `wait_req` (true) instead of upstream's `wait_req_hot`.
pub(super) fn calm(backend: &str) -> bool {
    backend == "vulkan" && std::env::var_os("STRATA_WORKER_SPIN").is_none_or(|v| v == "0")
}

/// `wait_req` with a 200 us spin, then sleeps doubling from 50 us to 500 us. The combine waits up to its SPINS polls
/// (mb_wait) for a missed expert, so a nap of a few hundred microseconds is safe.
pub(super) fn wait_req(seq: u32, req: impl Fn() -> u32, skip: impl Fn() -> u32, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let (t0, mut nap) = (Instant::now(), Duration::from_micros(50));
    loop {
        let r = req();
        if r == seq || ahead(r) || ahead(skip()) { return Some(r); }
        if stop.load(Ordering::Relaxed) { return None; }
        if t0.elapsed() < Duration::from_micros(200) {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(nap);
            nap = (nap * 2).min(Duration::from_micros(500));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calm_wait_sees_request_skip_newer_seq_and_stop() {
        let stop = AtomicBool::new(false);
        assert_eq!(wait_req(5, || 5, || 0, &stop), Some(5));
        assert_eq!(wait_req(5, || 6, || 0, &stop), Some(6), "the GPU moved on");
        assert_eq!(wait_req(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
        let req = std::sync::atomic::AtomicU32::new(4);
        std::thread::scope(|s| {
            s.spawn(|| { std::thread::sleep(Duration::from_millis(5)); req.store(5, Ordering::Relaxed) });
            assert_eq!(wait_req(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "a request after the naps");
        });
        stop.store(true, Ordering::Relaxed);
        assert_eq!(wait_req(5, || 4, || 0, &stop), None);
    }

    #[test]
    fn only_vulkan_waits_calm() {
        assert!(!calm("cuda"));
        assert!(!calm("hip"));
    }
}
