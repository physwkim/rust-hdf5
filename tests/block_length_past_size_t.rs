//! A block length the file implies is formed in u64 and converted once, at
//! the read, never as a `usize` product that a 32-bit build would overflow:
//! this heap's root indirect block is longer than 2**32 bytes, which
//! libhdf5 2.0 refuses as past the end of allocation, at the length cut to
//! 32 bits by its `unsigned` H5HF_MAN_INDIRECT_SIZE (H5HFpkg.h:119-130 at
//! eeba6ab8); 1.14.6 crashes.
//! Fixture from `fixtures/gen_heap_rows_past_size_t.py`.

use rust_hdf5::H5File;

#[test]
fn a_heap_block_longer_than_size_t_holds_is_refused() {
    let err = H5File::open("tests/fixtures/heap_rows_past_size_t.h5")
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err()
        .to_string();
    let want = if cfg!(target_pointer_width = "64") {
        "addr overflow, addr = 1198, size = 17179607061, eoa = 1710"
    } else {
        "17179607061 does not fit in size_t"
    };
    assert!(err.contains(want), "{err}");
}
