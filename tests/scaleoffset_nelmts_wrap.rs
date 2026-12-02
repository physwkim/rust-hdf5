//! A scale-offset filter whose element count times its element size is
//! 2^32 + 16 bytes, 16 in a 32-bit `size_t`, is refused on every width
//! rather than decoded at a wrapped length. libhdf5 1.14.6 and 2.0 take the
//! product unchecked (H5Zscaleoffset.c:1239 at eeba6ab8) and crash reading
//! the chunk, so nothing here asks them to read it. The fixture is from
//! `fixtures/gen_scaleoffset_nelmts_wrap.py`.

use rust_hdf5::H5File;

#[test]
fn an_element_count_past_size_t_is_refused_on_every_width() {
    let f = H5File::open("tests/fixtures/scaleoffset_nelmts_wrap.h5").unwrap();
    assert_eq!(
        f.dataset("plain").unwrap().read_raw::<i32>().unwrap(),
        [7, 8, 9, 10]
    );
    let err = f.dataset("wrapped").unwrap().read_raw::<i32>().unwrap_err();
    assert!(
        err.to_string().contains("scaleoffset: decodes past"),
        "{err}"
    );
}
