//! A dataset create checks its name, then its datatype, then its extent, and
//! only then its filters, in `H5D__create`'s order (H5Lint.c:554 then
//! H5Dint.c:1251-1283 at eeba6ab8): libhdf5 1.14.6 and 2.0 both refuse a
//! mandatory filter on a variable-length or scalar dataset whose name is
//! taken with "name already exists", and with "not suitable for filters"
//! only where the name is free.

use rust_hdf5::{Filter, FilterPipeline, H5File};

const T: u64 = 1 << 63;

fn mandatory_deflate() -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id: 1,
            flags: 0,
            cd_values: vec![4],
            name: None,
        }],
    }
}

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_create_check_order_{tag}_{}.h5",
        std::process::id()
    ))
}

fn says(err: impl std::fmt::Display, what: &str) {
    let err = err.to_string();
    assert!(err.contains(what), "{err}");
}

#[test]
fn a_taken_name_is_refused_before_the_filters() {
    let path = temp("name");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<u8>().shape([3]).create("taken").unwrap();
    let vlen = |name| f.write_vlen_strings_compressed(name, &["a", "b"], 2, mandatory_deflate());
    says(vlen("taken").err().unwrap(), "already exists");
    says(vlen("free").err().unwrap(), "not suitable for filters");
    let scalar = |name| {
        f.new_dataset::<u8>()
            .shape([0u64; 0])
            .filter_pipeline(mandatory_deflate())
            .create(name)
    };
    says(scalar("taken").err().unwrap(), "already exists");
    says(scalar("free").err().unwrap(), "not suitable for filters");
    drop(f);
    std::fs::remove_file(&path).ok();
}

/// SZIP's local parameters refuse a chunk smaller than a block of pixels,
/// which is never reached for an extent libhdf5 refuses first.
#[test]
fn an_extent_of_2_pow_63_is_refused_before_the_filters() {
    let path = temp("extent");
    let f = H5File::create(&path).unwrap();
    let szip = FilterPipeline {
        filters: vec![Filter {
            id: 4,
            flags: 0,
            cd_values: vec![32, 32],
            name: None,
        }],
    };
    let err = f
        .new_dataset::<u8>()
        .shape([T, 0])
        .chunk(&[1, 1])
        .filter_pipeline(szip)
        .create("s")
        .err()
        .unwrap();
    says(err, "unable to get the next power of 2");
    drop(f);
    std::fs::remove_file(&path).ok();
}
