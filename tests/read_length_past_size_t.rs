//! A length the file records is read whole or refused, never cut to fit a
//! `usize`: libhdf5 refuses a chunk size that does not fit in `size_t`
//! (H5Dchunk.c:559-560, :4639-4640 at eeba6ab8), and a 64-bit build refuses
//! this one as past the end of allocation, as libhdf5 1.14.6 and 2.0 both do.
//! Fixture from `fixtures/gen_cont_length_past_size_t.py`.

use rust_hdf5::H5File;

const CONT: &str = "tests/fixtures/cont_length_past_size_t.h5";

#[test]
fn a_continuation_longer_than_size_t_holds_is_refused() {
    let err = H5File::open(CONT)
        .and_then(|f| f.dataset("d")?.attr_names())
        .unwrap_err()
        .to_string();
    let want = if cfg!(target_pointer_width = "64") {
        "addr overflow, addr = 4096, size = 4294968600, eoa = 5400"
    } else {
        "read length 4294968600 does not fit in size_t"
    };
    assert!(err.contains(want), "{err}");
}
