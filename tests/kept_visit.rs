//! A write session's file listing fails where `H5Ovisit` fails inside a
//! group the reopen keeps by its bytes, as a read-only open's does, while
//! what the kept group holds still reads. Fixture from
//! `fixtures/gen_kept_visit.py`.

use rust_hdf5::{H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/kept_visit.h5";

fn assert_visit_fails(file: &H5File) {
    for listing in [file.dataset_names(), file.named_datatype_names()] {
        match listing {
            Err(Hdf5Error::Unsupported(why)) => {
                assert!(why.starts_with("links of '/K/w'"), "{why}")
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        file.dataset("K/w/n07").unwrap().read_raw::<i64>().unwrap(),
        [0]
    );
    assert!(matches!(
        file.dataset("K/w/n08"),
        Err(Hdf5Error::NotFound(_))
    ));
}

#[test]
fn a_file_listing_fails_inside_a_kept_group_in_a_write_session_too() {
    assert_visit_fails(&H5File::open(FIXTURE).unwrap());
    let path = std::env::temp_dir().join(format!("rust_hdf5_kept_visit_{}.h5", std::process::id()));
    std::fs::copy(FIXTURE, &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    assert!(rw.root_group().group("K").is_ok());
    assert_visit_fails(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}
