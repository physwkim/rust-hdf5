//! A read lands in the vector it returns, which holds no bytes until the
//! read stores them. Run under
//! `MIRIFLAGS="-Zmiri-recursive-validation -Zmiri-disable-isolation" cargo miri test --test read_fresh_image`,
//! where a view of an unstored byte as `u8` is undefined behaviour.

use rust_hdf5::H5File;

#[test]
fn a_whole_read_stores_into_initialized_bytes() {
    let file = H5File::open("tests/fixtures/stab_plain.h5").unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), (0..100).collect::<Vec<_>>());
    assert_eq!(
        d.read_slice::<i32>(&[10], &[5]).unwrap(),
        [10, 11, 12, 13, 14]
    );
}

/// A chunk lands straight in the vector a whole read returns, and is placed
/// run by run into the one a slice read returns. Its filter is masked off:
/// zlib-rs's inflate window fails recursive validation on its own.
#[test]
fn a_chunk_lands_in_unstored_bytes() {
    let file = H5File::open("tests/fixtures/single_chunk_deflate_mask1.h5").unwrap();
    let x = file.dataset("x").unwrap();
    assert_eq!(x.read_raw::<u8>().unwrap(), (0..64).collect::<Vec<u8>>());
    assert_eq!(x.read_slice::<u8>(&[8], &[4]).unwrap(), [8, 9, 10, 11]);
}
