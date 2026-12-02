//! A dataset whose header carries an external file list reads its raw data
//! from those files whatever class its layout message names, as
//! `H5D__layout_oh_read` (H5Dlayout.c:455-468) routes it.

use rust_hdf5::H5File;
use std::path::PathBuf;

const EXTERNAL: &[u8; 14] = b"ABCDEFGHIJKLMN";

struct Case {
    dir: PathBuf,
    path: PathBuf,
}

impl Case {
    /// A version-1 header (8-byte aligned messages, no checksum) whose
    /// contiguous layout message is rewritten as `layout`.
    fn new(label: &str, layout: &[u8]) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_external_storage_layout_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let payload = dir.join("payload.raw");
        std::fs::write(&payload, [0u8; 14]).unwrap();
        let path = dir.join("efl.h5");
        {
            let file = H5File::options()
                .libver(rust_hdf5::LibverBound::Earliest)
                .create(&path)
                .unwrap();
            file.new_dataset::<u8>()
                .shape([14usize])
                .external(&[(payload.to_str().unwrap(), 0, 14)])
                .create("e")
                .unwrap()
                .write_raw(EXTERNAL)
                .unwrap();
            file.close().unwrap();
        }
        let mut bytes = std::fs::read(&path).unwrap();
        let mut contiguous = vec![3u8, 1];
        contiguous.extend_from_slice(&[0xff; 8]);
        contiguous.extend_from_slice(&14u64.to_le_bytes());
        let hits: Vec<usize> = bytes
            .windows(contiguous.len())
            .enumerate()
            .filter(|(_, w)| *w == contiguous.as_slice())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits.len(), 1, "layout message found at {hits:?}");
        let at = hits[0];
        assert_eq!(u16::from_le_bytes([bytes[at - 8], bytes[at - 7]]), 8);
        let size = u16::from_le_bytes([bytes[at - 6], bytes[at - 5]]) as usize;
        assert!(layout.len() <= size, "{label}: {} > {size}", layout.len());
        bytes[at..at + size].fill(0);
        bytes[at..at + layout.len()].copy_from_slice(layout);
        std::fs::write(&path, &bytes).unwrap();
        Self { dir, path }
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn compact() -> Vec<u8> {
    let mut m = vec![3u8, 0];
    m.extend_from_slice(&14u16.to_le_bytes());
    m.extend_from_slice(b"abcdefghijklmn");
    m
}

fn chunked() -> Vec<u8> {
    let mut m = vec![3u8, 2, 2];
    m.extend_from_slice(&[0xff; 8]);
    m.extend_from_slice(&7u32.to_le_bytes());
    m.extend_from_slice(&1u32.to_le_bytes());
    m
}

/// A compact payload of 4 bytes and a chunk whose element-size dimension is
/// 3: neither layout's own storage holds the 14 one-byte elements, and with
/// an external list libhdf5 never asks it to.
fn misfit_compact() -> Vec<u8> {
    let mut m = vec![3u8, 0];
    m.extend_from_slice(&4u16.to_le_bytes());
    m.extend_from_slice(b"wxyz");
    m
}

fn misfit_chunked() -> Vec<u8> {
    let mut m = vec![3u8, 2, 2];
    m.extend_from_slice(&[0xff; 8]);
    m.extend_from_slice(&7u32.to_le_bytes());
    m.extend_from_slice(&3u32.to_le_bytes());
    m
}

#[test]
fn an_external_list_holds_the_data_of_any_layout() {
    for (label, layout) in [
        ("compact", compact()),
        ("chunked", chunked()),
        ("misfit_compact", misfit_compact()),
        ("misfit_chunked", misfit_chunked()),
    ] {
        let case = Case::new(label, &layout);
        let file = H5File::open(&case.path).unwrap();
        let ds = file.dataset("e").unwrap();
        assert_eq!(ds.read_raw::<u8>().unwrap(), EXTERNAL, "{label}");
        assert_eq!(
            ds.read_slice::<u8>(&[3], &[4]).unwrap(),
            &EXTERNAL[3..7],
            "{label}"
        );
    }
}

#[test]
fn a_read_write_open_keeps_a_non_contiguous_external_dataset_untouched() {
    for (label, layout) in [
        ("rw_compact", compact()),
        ("rw_chunked", chunked()),
        ("rw_misfit_compact", misfit_compact()),
        ("rw_misfit_chunked", misfit_chunked()),
    ] {
        let case = Case::new(label, &layout);
        let file = H5File::open_rw(&case.path).unwrap();
        let err = file.dataset_writer("e").err().unwrap().to_string();
        assert!(
            err.contains("kept exactly as it found it") && err.contains("external file list"),
            "{label}: {err}"
        );
        file.close().unwrap();
        let after = std::fs::read(&case.path).unwrap();
        let reopened = H5File::open(&case.path).unwrap();
        assert_eq!(
            reopened.dataset("e").unwrap().read_raw::<u8>().unwrap(),
            EXTERNAL,
            "{label}"
        );
        assert!(
            after.windows(layout.len()).any(|w| w == layout.as_slice()),
            "{label}: the layout message was rewritten"
        );
    }
}
