//! A SWMR reader reads past the file's last byte as zeros, as libhdf5 does:
//! `H5FD_read` holds no read to the end of allocation under SWMR read
//! (H5FDint.c:238-260), and the sec2 driver fills what the file lacks with
//! zeros (H5FDsec2.c:668).

use rust_hdf5::swmr::SwmrFileReader;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/swmr_past_eof.h5"
);

#[test]
fn a_chunk_cut_short_by_the_end_of_the_file_reads_zeros_past_it() {
    let mut want: Vec<i32> = (1..=896).collect();
    want.resize(1024, 0);
    let mut reader = SwmrFileReader::open(FIXTURE).unwrap();
    assert_eq!(reader.read_dataset::<i32>("d").unwrap(), want);
    assert_eq!(
        reader.read_slice::<i32>("d", &[890], &[10]).unwrap(),
        want[890..900]
    );
}
