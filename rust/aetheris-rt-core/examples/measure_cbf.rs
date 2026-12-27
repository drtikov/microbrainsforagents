//! Single-threaded host measurement. This executable is outside the no_std library.
use aetheris_rt_core::rt_cbf::{dykstra_cbf_project_flat, SolverConfig};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counter = Counter;
// SAFETY: Allocation and deallocation use the same unmodified System layout.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forward the valid layout provided by the caller.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: Every allocation above came from System with this layout.
        unsafe { System.dealloc(p, l) }
    }
}

fn main() {
    let mut matrix = [0.0; 8192];
    for i in 0..64 {
        matrix[64 * i + i] = 1.0;
        matrix[64 * (i + 64) + i] = -1.0;
    }
    let cfg = SolverConfig {
        u_min: None,
        u_max: None,
        max_iters: 4,
        tol: 1e-6,
    };
    let mut ns = [0u128; 1001];
    let mut allocations = 0;
    for t in &mut ns {
        let start = Instant::now();
        let before = CALLS.load(Ordering::Relaxed);
        let r = std::hint::black_box(dykstra_cbf_project_flat(
            std::hint::black_box(&matrix),
            &[-1.; 128],
            128,
            &[2.; 64],
            &cfg,
        ));
        allocations += CALLS.load(Ordering::Relaxed) - before;
        *t = start.elapsed().as_nanos();
        assert!(r.verified_safe && r.u_filtered.iter().all(|v| *v == 1.0));
    }
    let cold = ns[0];
    let warm = &mut ns[1..];
    warm.sort_unstable();
    println!("host={} arch={} warm_n=1000 cold_ns={} p50_ns={} p95_ns={} max_ns={} jitter_range_ns={} misses_1ms={} allocations={}",std::env::consts::OS,std::env::consts::ARCH,cold,warm[499],warm[949],warm[999],warm[999]-warm[0],warm.iter().filter(|v|**v>1_000_000).count(),allocations);
    assert_eq!(allocations, 0);
}
