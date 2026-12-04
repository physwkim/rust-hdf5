//! A dataset opened from a file whose pipeline holds a mandatory filter this
//! build cannot encode refuses a write, and an extend whose fill time writes
//! fill at allocation, before either changes anything, as libhdf5 1.14.6 and
//! 2.0 refuse them through `H5Z_can_apply` (H5Dio.c:570-579, H5Dint.c:3026-3039
//! at eeba6ab8). A direct chunk write, any other extend, and a write under an
//! optional filter go ahead (`tests/fixtures/gen_mandatory_filter_write.py
//! check`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/mandatory_filter_write.h5"
);

fn copy(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_mandatory_filter_write_{name}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

fn refused<T: std::fmt::Debug>(what: &str, result: rust_hdf5::Result<T>, needle: &str) {
    let err = result.expect_err(what).to_string();
    assert!(err.contains(needle), "{what}: {err}");
}

const ZFP: &str = "required filter 32013 is not registered";

#[test]
fn a_write_to_an_unencodable_mandatory_filter_is_refused_before_it_changes_anything() {
    let path = copy("write");
    let chunk0 = H5File::open(&path)
        .unwrap()
        .dataset("zfp")
        .unwrap()
        .read_chunk_raw_at(&[0])
        .unwrap();
    let zeros = [0f32; 8];
    let bytes: Vec<u8> = zeros.iter().flat_map(|v| v.to_le_bytes()).collect();
    {
        let file = H5File::open_rw(&path).unwrap();
        let ds = file.dataset("zfp").unwrap();
        refused("write_slice", ds.write_slice(&[0], &[8], &zeros), ZFP);
        refused("write_raw", ds.write_raw(&[0f32; 16]), ZFP);
        refused("write_chunk", ds.write_chunk(0, &bytes), ZFP);
        refused("write_chunk_at", ds.write_chunk_at(&[1], &bytes), ZFP);
        refused("append", ds.append(&zeros), ZFP);
        assert_eq!(ds.shape().unwrap(), vec![16]);
        ds.write_chunk_raw(0, &chunk0.0, chunk0.1).unwrap();
        drop(ds);
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("zfp").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![16]);
    assert_eq!(ds.read_chunk_raw_at(&[0]).unwrap(), chunk0);
    drop(file);
    std::fs::remove_file(&path).ok();
}

/// A direct chunk write inside the extent goes ahead, as `H5Dwrite_chunk`
/// does; one that grows the extent over its chunk is refused as the extend
/// it makes is, before the chunk is stored.
#[test]
fn an_extend_is_refused_only_where_its_fill_time_writes_fill() {
    let path = copy("extend");
    let (chunk, mask) = H5File::open(&path)
        .unwrap()
        .dataset("zfp")
        .unwrap()
        .read_chunk_raw_at(&[0])
        .unwrap();
    {
        let file = H5File::open_rw(&path).unwrap();
        let zfp = file.dataset("zfp").unwrap();
        zfp.set_extent(&[24]).unwrap();
        zfp.write_chunk_raw_at(&[3], &chunk, mask).unwrap();
        for name in ["zfp_alloc", "zfp_fill"] {
            let ds = file.dataset(name).unwrap();
            refused(name, ds.set_extent(&[24]), ZFP);
            refused(name, ds.extend(&[24]), ZFP);
            refused(name, ds.write_chunk_raw_at(&[2], &chunk, mask), ZFP);
            ds.write_chunk_raw_at(&[1], &chunk, mask).unwrap();
            assert_eq!(ds.shape().unwrap(), vec![16], "{name}");
        }
        drop(zfp);
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(file.dataset("zfp").unwrap().shape().unwrap(), vec![32]);
    for name in ["zfp_alloc", "zfp_fill"] {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.shape().unwrap(), vec![16], "{name}");
        assert!(ds.read_chunk_raw_at(&[2]).is_err(), "{name}");
        assert_eq!(
            ds.read_chunk_raw_at(&[1]).unwrap(),
            (chunk.clone(), mask),
            "{name}"
        );
    }
    drop(file);
    std::fs::remove_file(&path).ok();
}

#[test]
fn an_optional_filter_it_cannot_encode_is_skipped() {
    let path = copy("optional");
    let zeros = [0f32; 8];
    {
        let file = H5File::open_rw(&path).unwrap();
        let ds = file.dataset("zfp_optional").unwrap();
        ds.write_slice(&[0], &[8], &zeros).unwrap();
        drop(ds);
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let (raw, mask) = file
        .dataset("zfp_optional")
        .unwrap()
        .read_chunk_raw_at(&[0])
        .unwrap();
    assert_eq!((raw.len(), mask), (32, 1));
    drop(file);
    std::fs::remove_file(&path).ok();
}

#[cfg(not(feature = "deflate"))]
#[test]
fn a_mandatory_filter_whose_feature_is_off_is_refused() {
    let path = copy("deflate");
    {
        let file = H5File::open_rw(&path).unwrap();
        let ds = file.dataset("deflate").unwrap();
        refused(
            "write_slice",
            ds.write_slice(&[0], &[8], &[0f32; 8]),
            "'deflate'",
        );
        refused("set_extent", ds.set_extent(&[24]), "'deflate'");
        assert_eq!(ds.shape().unwrap(), vec![16]);
        drop(ds);
        file.close().unwrap();
    }
    std::fs::remove_file(&path).ok();
}

/// Only refused operations: the file closes as it was.
#[test]
fn refused_operations_leave_the_file_as_it_was() {
    let path = copy("unchanged");
    let (chunk, mask) = H5File::open(&path)
        .unwrap()
        .dataset("zfp")
        .unwrap()
        .read_chunk_raw_at(&[0])
        .unwrap();
    {
        let file = H5File::open_rw(&path).unwrap();
        let zfp = file.dataset("zfp").unwrap();
        refused("write_slice", zfp.write_slice(&[0], &[8], &[0f32; 8]), ZFP);
        refused("write_raw", zfp.write_raw(&[0f32; 16]), ZFP);
        refused("write_chunk", zfp.write_chunk(0, &[0; 32]), ZFP);
        refused("write_chunk_at", zfp.write_chunk_at(&[1], &[0; 32]), ZFP);
        refused("append", zfp.append(&[0f32; 8]), ZFP);
        drop(zfp);
        for name in ["zfp_alloc", "zfp_fill"] {
            let ds = file.dataset(name).unwrap();
            refused(name, ds.set_extent(&[24]), ZFP);
            refused(name, ds.extend(&[24]), ZFP);
            refused(name, ds.write_chunk_raw_at(&[2], &chunk, mask), ZFP);
        }
        file.close().unwrap();
    }
    assert!(std::fs::read(&path).unwrap() == std::fs::read(FIXTURE).unwrap());
    std::fs::remove_file(&path).ok();
}
