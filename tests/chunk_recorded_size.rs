//! A chunk is read at the size its index records, as `H5D__chunk_lock` reads
//! it: a filtered chunk recorded at 0 bytes fails its filters under every
//! index, and an unfiltered chunk must record a whole chunk. Fixtures from
//! `fixtures/gen_chunk_recorded_size.py`.

use rust_hdf5::H5File;

const ZERO: &str = "tests/fixtures/chunk_size_zero.h5";
const ZERO_V1: &str = "tests/fixtures/chunk_size_zero_v1.h5";

fn read(path: &str, name: &str) -> Result<Vec<i32>, String> {
    H5File::open(path)
        .and_then(|f| f.dataset(name)?.read_raw::<i32>())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "deflate")]
#[test]
fn a_filtered_chunk_recorded_at_zero_bytes_fails_its_read() {
    let row: (&[u64], &[u64]) = (&[32], &[16]);
    for (path, name, (start, count), last) in [
        (ZERO, "fa", row, 48),
        (ZERO, "ea", row, 48),
        (ZERO, "bt2", (&[4, 0][..], &[4, 8][..]), 64),
        (ZERO_V1, "filtered", row, 48),
    ] {
        read(path, name).expect_err(name);
        let rest = H5File::open(path)
            .unwrap()
            .dataset(name)
            .unwrap()
            .read_slice::<i32>(start, count)
            .unwrap();
        assert_eq!(rest, (33..=last).collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn an_unfiltered_chunk_must_record_a_whole_chunk() {
    let err = read(ZERO_V1, "unfiltered").unwrap_err();
    assert!(
        err.contains("incorrect chunk size returned from index for unfiltered chunk"),
        "{err}"
    );
    assert_eq!(read(ZERO, "single_short").unwrap(), [1, 2, 3, 4, 5]);
}

#[cfg(feature = "deflate")]
#[test]
fn a_single_chunk_without_a_recorded_size_is_read_at_the_chunk_size() {
    read("tests/fixtures/single_unflagged.h5", "d").unwrap_err();
}

#[cfg(feature = "deflate")]
struct Scratch(std::path::PathBuf);

#[cfg(feature = "deflate")]
impl Scratch {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_chunk_recorded_size_{label}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(ZERO, &path).unwrap();
        Self(path)
    }

    fn write(&self, start: usize, data: &[i32]) -> Result<(), String> {
        let file = H5File::open_rw(&self.0).map_err(|e| e.to_string())?;
        let out = file
            .dataset_writer("ea")
            .and_then(|ds| ds.write_slice(&[start as u64], &[data.len() as u64], data))
            .map_err(|e| e.to_string());
        file.close().unwrap();
        out
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(feature = "deflate")]
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(feature = "deflate")]
#[test]
fn a_partial_write_over_a_chunk_recorded_at_zero_bytes_is_refused() {
    let copy = Scratch::new("partial");
    copy.write(0, &[9]).unwrap_err();
    copy.write(16, &[99]).unwrap();
    let back = H5File::open(copy.path())
        .unwrap()
        .dataset("ea")
        .unwrap()
        .read_slice::<i32>(&[16], &[2])
        .unwrap();
    assert_eq!(back, [99, 18]);

    let copy = Scratch::new("whole");
    let whole: Vec<i32> = (100..116).collect();
    copy.write(0, &whole).unwrap();
    let back = H5File::open(copy.path())
        .unwrap()
        .dataset("ea")
        .unwrap()
        .read_slice::<i32>(&[0], &[20])
        .unwrap();
    assert_eq!(back[..16], whole[..]);
    assert_eq!(back[16..], [17, 18, 19, 20]);
}
