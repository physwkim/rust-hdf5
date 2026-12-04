//! A contiguous or compact layout message is encoded at the version it holds:
//! `H5O__layout_encode` writes `mesg->version`, raising only one below 3
//! (H5Olayout.c:608 at eeba6ab8). A header rewrite therefore keeps the
//! version 4 libhdf5 1.14.6 stores under a v1.10 low bound
//! (`fixtures/gen_layout_version_kept.py`), and a dataset created here is
//! still written at 3, as libhdf5 2.0 creates one (H5Dcontig.c:488,
//! H5Dcompact.c:201).

pub mod common;

use rust_hdf5::format::messages::link::{LinkMessage, LinkTarget};
use rust_hdf5::format::messages::{MSG_DATA_LAYOUT, MSG_LINK};
use rust_hdf5::format::object_header::ObjectHeader;
use rust_hdf5::format::superblock::SuperblockV2V3;
use rust_hdf5::format::FormatContext;
use rust_hdf5::{H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/layout_version_kept.h5";
const NAMES: [&str; 3] = ["contig", "empty", "compact"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_layout_version_kept_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The body of the root-level dataset `name`'s data layout message, as the
/// file stores it.
fn layout_of(path: &std::path::Path, name: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let sb = SuperblockV2V3::decode(&bytes).unwrap();
    let ctx = FormatContext {
        sizeof_addr: sb.sizeof_offsets,
        sizeof_size: sb.sizeof_lengths,
    };
    let header = |addr: u64| {
        ObjectHeader::decode(&bytes[(sb.base_address + addr) as usize..])
            .unwrap()
            .0
    };
    let addr = header(sb.root_group_object_header_address)
        .messages
        .iter()
        .filter(|m| m.msg_type == MSG_LINK)
        .filter_map(|m| LinkMessage::decode(&m.data, &ctx).ok())
        .find_map(|(l, _)| match l.target {
            LinkTarget::Hard { address } if l.name == name => Some(address),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no link '{name}' in the root group"));
    header(addr)
        .messages
        .into_iter()
        .find(|m| m.msg_type == MSG_DATA_LAYOUT)
        .unwrap_or_else(|| panic!("'{name}' has no data layout message"))
        .data
}

#[test]
fn a_header_rewrite_keeps_the_layout_version_libhdf5_stored() {
    let ours = Scratch::new("rewrite");
    std::fs::copy(FIXTURE, &ours.0).unwrap();
    let file = H5File::open_rw(&ours.0).unwrap();
    for name in NAMES {
        file.dataset(name)
            .unwrap()
            .new_attr::<i32>()
            .shape([1u64])
            .create("note")
            .unwrap()
            .write_array(&[7])
            .unwrap();
    }
    file.close().unwrap();

    for name in NAMES {
        let stored = layout_of(FIXTURE.as_ref(), name);
        assert_eq!(stored[0], 4, "{name}");
        assert_eq!(layout_of(&ours.0, name), stored, "{name}");
    }
    let file = H5File::open(&ours.0).unwrap();
    for (name, want) in [
        ("contig", (0..8).collect::<Vec<i32>>()),
        ("empty", vec![0; 8]),
        ("compact", (0..8).collect()),
    ] {
        assert_eq!(file.dataset(name).unwrap().read_raw::<i32>().unwrap(), want);
    }
    drop(file);

    for py in common::pythons("the libhdf5 read of the rewritten layouts") {
        let seen = common::run_python(&py, |c| {
            c.args([
                "-c",
                "import sys, h5py\n\
                 with h5py.File(sys.argv[1], 'r') as f:\n\
                 \x20   for n in sys.argv[2:]:\n\
                 \x20       print(n, f[n][()].tolist(), f[n].attrs['note'].tolist())\n",
            ])
            .arg(&ours.0)
            .args(NAMES)
        });
        assert_eq!(
            seen,
            "contig [0, 1, 2, 3, 4, 5, 6, 7] [7]\n\
             empty [0, 0, 0, 0, 0, 0, 0, 0] [7]\n\
             compact [0, 1, 2, 3, 4, 5, 6, 7] [7]\n",
            "{}",
            py.display()
        );
    }
}

#[test]
fn a_new_contiguous_or_compact_dataset_is_written_at_version_3() {
    let ours = Scratch::new("create");
    let file = H5File::options()
        .libver(LibverBound::V110)
        .create(&ours.0)
        .unwrap();
    let data: Vec<i32> = (0..8).collect();
    file.new_dataset::<i32>()
        .shape([8u64])
        .create("contig")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    file.new_dataset::<i32>()
        .shape([8u64])
        .create("empty")
        .unwrap();
    file.new_dataset::<i32>()
        .shape([8u64])
        .compact()
        .create("compact")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    file.close().unwrap();

    for name in NAMES {
        assert_eq!(&layout_of(&ours.0, name)[..1], [3], "{name}");
    }
}
