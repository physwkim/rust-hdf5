//! Blosc2 frames small on disk that declare a large chunk-offsets index,
//! 40000 chunks, blocks of about 2 GiB, or 64 chunks sharing a 2 MiB block
//! (`fixtures/gen_blosc2_frames.py`). The crate reads each as libhdf5 1.14.6
//! and 2.0 read it through hdf5plugin (`ref/<name>`), and allocates about
//! what C touches. C reads one chunk offset at a time (`get_coffset`), never
//! fills the padded chunk it mallocs, and keeps that buffer and its
//! context's from chunk to chunk (`b2nd_get_slice_cbuffer`).
#![cfg(feature = "blosc")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_hdf5::H5File;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    TOTAL.fetch_add(by, Ordering::Relaxed);
    let now = LIVE.fetch_add(by, Ordering::Relaxed) + by;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            if new_size > layout.size() {
                grew(new_size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const FIXTURE: &str = "tests/fixtures/blosc2_frames.h5";
/// The frames declare 2 GiB, 40000 lookups into a 320 KB index, or 64
/// decodes of a 2 MiB block; their values are 16 to 40000 bytes.
const PEAK_CAP: usize = 16 << 20;
const TOTAL_CAP: usize = 64 << 20;

#[test]
fn blosc2_reads_hostile_frames_in_bounded_memory() {
    let file = H5File::open(FIXTURE).unwrap();
    let mut failed = Vec::new();
    for name in [
        "offsets_2p28",
        "b2nd_40000",
        "b2nd_block_46340",
        "b2nd_shared_block",
    ] {
        let d = file.dataset(name).unwrap();
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        let base = LIVE.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        let total = TOTAL.load(Ordering::Relaxed);
        let started = std::time::Instant::now();
        let values = d.read_raw_bytes();
        let took = started.elapsed();
        let peak = PEAK.load(Ordering::Relaxed) - base;
        let total = TOTAL.load(Ordering::Relaxed) - total;
        eprintln!("{name}: {took:?}, {peak} bytes live at once, {total} allocated");
        if values.as_ref().ok() != Some(&reference) || peak >= PEAK_CAP || total >= TOTAL_CAP {
            failed.push((name, values.map(|v| v.len()), peak, total));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
