//! `H5File::delete_link`, libhdf5's `H5Ldelete`: whatever link a path is —
//! a committed datatype's name, a soft, external or hard link, or one a
//! reopen kept by its bytes — it is removed without being followed.
//! Fixtures and checks come from h5py, as in `reopen_preserves_unmodelled`.

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::format::messages::MSG_LINK;
use rust_hdf5::format::object_header::ObjectHeader;
use rust_hdf5::format::superblock::SuperblockV2V3;
use rust_hdf5::{DatatypeMessage, H5File, LibverBound};

const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

fn python() -> Option<&'static str> {
    static PY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PY.get_or_init(|| {
        let candidate = std::env::var("RUST_HDF5_TEST_PYTHON")
            .or_else(|_| std::env::var("RUST_HDF5_ORACLE_PYTHON"))
            .unwrap_or_else(|_| PINNED_PYTHON.to_string());
        if std::path::Path::new(&candidate).exists() {
            Some(candidate)
        } else {
            eprintln!("skipping h5py fixture test: {candidate} not present");
            None
        }
    })
    .as_deref()
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_delete_link_{}_{}_{}",
        name,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn py_run(py: &str, file: &std::path::Path, body: &str) {
    let script = format!(
        "import h5py, numpy as np\nFILE = r'{}'\n{}\n",
        file.display(),
        body
    );
    let status = std::process::Command::new(py)
        .arg("-c")
        .arg(&script)
        .status()
        .expect("failed to spawn python");
    assert!(status.success(), "python step failed");
}

/// A committed datatype's last name takes the type with it, unless a dataset
/// still shares the type: then the type stays, nameless, with the dataset's
/// share as its one reference — what `del f['u']` leaves in libhdf5.
#[test]
fn a_committed_datatype_name_is_deleted() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir(&format!("type_{libver}"));
        let path = dir.join("f.h5");
        {
            let bound = match libver {
                "earliest" => LibverBound::Earliest,
                _ => LibverBound::V200,
            };
            let file = H5File::options().libver(bound).create(&path).unwrap();
            file.commit_datatype("t", DatatypeMessage::i32_type())
                .unwrap();
            file.commit_datatype("u", DatatypeMessage::f64_type())
                .unwrap();
            file.new_dataset::<f64>()
                .committed_type("u")
                .shape([3])
                .create("d")
                .unwrap()
                .write_raw(&[0.0, 1.0, 2.0])
                .unwrap();
            file.delete_link("t").unwrap();
            file.delete_link("/u").unwrap();
            assert!(file.named_datatype_names().unwrap().is_empty());
            file.close().unwrap();
        }
        py_run(
            py,
            &path,
            "with h5py.File(FILE, 'r') as f:\n\
             \x20   assert sorted(f) == ['d'], sorted(f)\n\
             \x20   tid = f['d'].id.get_type()\n\
             \x20   assert tid.committed()\n\
             \x20   assert h5py.h5o.get_info(tid).rc == 1\n\
             \x20   assert f['d'][()].tolist() == [0.0, 1.0, 2.0]\n\
             with h5py.File(FILE, 'r+') as f:\n\
             \x20   del f['d']\n\
             with h5py.File(FILE, 'r') as f:\n\
             \x20   assert len(f) == 0\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// A reopened file's links of every kind this writer models — a committed
/// datatype's name, a soft link, an external link, a hard link — are each
/// removed and not followed: the dataset the soft and hard links name stays.
#[test]
fn every_kind_of_reopened_link_is_deleted() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir(&format!("reopened_{libver}"));
        let path = dir.join("f.h5");
        py_run(
            py,
            &path,
            &format!(
                "with h5py.File(FILE, 'w', libver='{libver}') as f:\n\
                 \x20   f['t'] = np.dtype('<i4')\n\
                 \x20   f['u'] = np.dtype('<f8')\n\
                 \x20   f.create_dataset('d', data=np.arange(3.0), dtype=f['u'])\n\
                 \x20   f['s'] = h5py.SoftLink('/d')\n\
                 \x20   f['e'] = h5py.ExternalLink('elsewhere.h5', '/x')\n\
                 \x20   f['h'] = f['d']\n"
            ),
        );
        {
            let file = H5File::open_rw(&path).unwrap();
            for name in ["t", "u", "s", "e", "h"] {
                file.delete_link(name)
                    .unwrap_or_else(|e| panic!("{libver} {name}: {e}"));
            }
            assert!(matches!(
                file.delete_link("s"),
                Err(rust_hdf5::Hdf5Error::NotFound(_))
            ));
            file.close().unwrap();
        }
        py_run(
            py,
            &path,
            "with h5py.File(FILE, 'r') as f:\n\
             \x20   assert sorted(f) == ['d'], sorted(f)\n\
             \x20   assert h5py.h5o.get_info(f['d'].id).rc == 1\n\
             \x20   assert h5py.h5o.get_info(f['d'].id.get_type()).rc == 1\n\
             \x20   assert f['d'][()].tolist() == [0.0, 1.0, 2.0]\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// A soft and an external link made this session are removed, not followed;
/// a group's or a dataset's own name goes as `delete_group` and
/// `delete_dataset` take it.
#[test]
fn a_link_made_this_session_is_deleted() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("session");
    let path = dir.join("f.h5");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([2])
            .create("d")
            .unwrap()
            .write_raw(&[1i32, 2])
            .unwrap();
        file.create_soft_link("s", "/d").unwrap();
        file.create_external_link("e", "elsewhere.h5", "/x")
            .unwrap();
        let g = file.create_group("g").unwrap();
        g.new_dataset::<i32>()
            .shape([1])
            .create("x")
            .unwrap()
            .write_raw(&[3i32])
            .unwrap();
        file.new_dataset::<i32>()
            .shape([1])
            .create("y")
            .unwrap()
            .write_raw(&[4i32])
            .unwrap();
        for name in ["s", "e", "g", "y"] {
            file.delete_link(name).unwrap();
        }
        file.close().unwrap();
    }
    py_run(
        py,
        &path,
        "with h5py.File(FILE, 'r') as f:\n\
         \x20   assert sorted(f) == ['d'], sorted(f)\n\
         \x20   assert f['d'][()].tolist() == [1, 2]\n",
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Turn the external link `name` in the root group's chunk 0 into a link of
/// user-defined class 65, and chunk 0's checksum to match.
fn retype_link_as_unregistered(path: &std::path::Path, name: &str) {
    let mut bytes = std::fs::read(path).unwrap();
    let superblock = SuperblockV2V3::decode(&bytes).unwrap();
    let at = (superblock.base_address + superblock.root_group_object_header_address) as usize;
    let (header, chunk0_len) = ObjectHeader::decode(&bytes[at..]).unwrap();
    let data = header
        .messages
        .iter()
        .find(|m| {
            m.msg_type == MSG_LINK && m.data.windows(name.len()).any(|w| w == name.as_bytes())
        })
        .map(|m| m.data.clone())
        .unwrap();
    assert_eq!(data[1] & 0x08, 0x08, "the link type is stored");
    assert_eq!(data[2], 64);
    let body = bytes[at..at + chunk0_len]
        .windows(data.len())
        .position(|w| w == &data[..])
        .unwrap()
        + at;
    bytes[body + 2] = 65;
    let end = at + chunk0_len;
    let sum = checksum_metadata(&bytes[at..end - 4]);
    bytes[end - 4..end].copy_from_slice(&sum.to_le_bytes());
    std::fs::write(path, &bytes).unwrap();
}

/// A link a reopen kept by its bytes is dropped when nothing else changes
/// with it: a hard link to the root lowers only the root's count, which the
/// writer recomputes. A hard link to a group kept by its bytes (its header
/// has a version this crate does not read) is refused, since that group's
/// count cannot be lowered, and so is a user-defined link of a class
/// libhdf5 has not registered, as `H5O_link_delete` refuses it. Both
/// refused links stay.
#[test]
fn a_kept_link_is_deleted_only_when_its_bytes_are_all_it_holds() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("kept");
    let path = dir.join("f.h5");
    py_run(
        py,
        &path,
        "with h5py.File(FILE, 'w', libver='latest') as f:\n\
         \x20   f['ud'] = h5py.ExternalLink('elsewhere.h5', '/x')\n\
         \x20   f.create_group('g')['up'] = f['/']\n\
         \x20   at = h5py.h5o.get_info(f.create_group('pres').id).addr\n\
         raw = bytearray(open(FILE, 'rb').read())\n\
         assert raw[at:at + 4] == b'OHDR' and raw[at + 4] == 2\n\
         raw[at + 4] = 9\n\
         open(FILE, 'wb').write(raw)\n",
    );
    retype_link_as_unregistered(&path, "ud");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.delete_link("g/up").unwrap();
        for name in ["pres", "ud"] {
            assert!(
                matches!(
                    file.delete_link(name),
                    Err(rust_hdf5::Hdf5Error::Unsupported(_))
                ),
                "{name}"
            );
        }
        file.close().unwrap();
    }
    py_run(
        py,
        &path,
        "with h5py.File(FILE, 'r') as f:\n\
         \x20   assert sorted(f) == ['g', 'pres', 'ud'], sorted(f)\n\
         \x20   assert len(f['g']) == 0\n\
         \x20   assert h5py.h5o.get_info(f['/'].id).rc == 1\n\
         \x20   assert f.id.links.get_info(b'ud').type == 65\n\
         \x20   assert f.id.links.get_info(b'pres').type == h5py.h5l.TYPE_HARD\n",
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Links libhdf5 deleted from a dense group leave their bytes in the heap;
/// only the name index says they are gone, so neither a read nor a rewrite
/// brings them back.
#[test]
fn links_libhdf5_deleted_from_dense_storage_stay_deleted() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("dense_deleted");
    let path = dir.join("f.h5");
    py_run(
        py,
        &path,
        "with h5py.File(FILE, 'w', libver='latest') as f:\n\
         \x20   g = f.create_group('g')\n\
         \x20   for i in range(9): g.create_group(f'c{i}')\n\
         \x20   del g['c0'], g['c1']\n",
    );
    let live: Vec<String> = (2..9).map(|i| format!("c{i}")).collect();
    {
        let file = H5File::open(&path).unwrap();
        let g = file.root_group().group("g").unwrap();
        assert_eq!(g.link_names().unwrap(), live);
        assert!(g.group("c0").is_err());
    }
    {
        let file = H5File::open_rw(&path).unwrap();
        file.create_group("g/new").unwrap();
        file.close().unwrap();
    }
    py_run(
        py,
        &path,
        "with h5py.File(FILE, 'r') as f:\n\
         \x20   names = sorted(f['g'])\n\
         \x20   assert names == [f'c{i}' for i in range(2, 9)] + ['new'], names\n\
         \x20   f.visit(lambda n: f[n])\n",
    );
    std::fs::remove_dir_all(&dir).ok();
}
