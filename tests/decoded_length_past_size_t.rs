//! A length or count the file records is used whole or refused, never cut to
//! fit a `usize`: libhdf5 refuses a length past `size_t` (H5Dchunk.c:559-560,
//! :4639-4640 at eeba6ab8), and a 64-bit build refuses this collection as
//! reaching past the end of allocation, as libhdf5 1.14.6 and 2.0 both do.
//! Fixture from `fixtures/gen_gcol_size_past_size_t.py`.

use rust_hdf5::H5File;

const GCOL: &str = "tests/fixtures/gcol_size_past_size_t.h5";

#[test]
fn a_global_heap_collection_longer_than_size_t_holds_is_refused() {
    let err = H5File::open(GCOL)
        .and_then(|f| f.dataset("s")?.read_vlen_strings())
        .unwrap_err()
        .to_string();
    let want = if cfg!(target_pointer_width = "64") {
        "actual len exceeds EOA, addr = 2096, len = 4294971392, eoa = 6192"
    } else {
        "4294971392 does not fit in size_t"
    };
    assert!(err.contains(want), "{err}");
}
