//! A contiguous dataset's storage is allocated when its declared allocation
//! time says: at the first write by default (`H5D_ALLOC_TIME_LATE`), at
//! create under `early_allocation()` (`H5D_ALLOC_TIME_EARLY`), as
//! `H5D__alloc_storage` (H5Dint.c) does. Checked against h5py's
//! `get_storage_size` and `get_offset`; without an interpreter it skips.

use rust_hdf5::{AllocTime, H5File};

const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    let found = candidates
        .iter()
        .find(|c| std::path::Path::new(c).exists())
        .cloned();
    if found.is_none() {
        eprintln!("skipping h5py cross-check: none of {candidates:?} present");
    }
    found
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_contig_alloc_{}_{}.h5",
        name,
        std::process::id()
    ))
}

/// `(storage size, allocated, alloc time)` as h5py reports them.
fn h5py_storage(py: &str, path: &std::path::Path) -> (u64, bool, u8) {
    let out = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(format!(
            "import h5py\nwith h5py.File(r'{}','r') as f:\n  d=f['d'].id\n  \
             print(d.get_storage_size(), d.get_offset() is not None, \
             d.get_create_plist().get_alloc_time())",
            path.display()
        ))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut it = text.split_whitespace();
    (
        it.next().unwrap().parse().unwrap(),
        it.next().unwrap() == "True",
        it.next().unwrap().parse().unwrap(),
    )
}

enum Write {
    None,
    Partial,
    Full,
}

struct Case {
    name: &'static str,
    early: bool,
    write: Write,
    /// Bytes h5py's `get_storage_size` reports.
    storage: u64,
    /// The `H5D_alloc_time_t` h5py reads back.
    alloc: u8,
    /// The first four elements; the rest equal the fourth.
    head: [i32; 4],
}

#[test]
fn contiguous_storage_is_allocated_when_its_alloc_time_says() {
    let Some(py) = python() else { return };
    let cases = [
        Case {
            name: "unwritten",
            early: false,
            write: Write::None,
            storage: 0,
            alloc: 2,
            head: [7; 4],
        },
        Case {
            name: "partial",
            early: false,
            write: Write::Partial,
            storage: 64,
            alloc: 2,
            head: [1, 2, 7, 7],
        },
        Case {
            name: "full",
            early: false,
            write: Write::Full,
            storage: 64,
            alloc: 2,
            head: [1; 4],
        },
        Case {
            name: "early",
            early: true,
            write: Write::None,
            storage: 64,
            alloc: 1,
            head: [7; 4],
        },
    ];
    for Case {
        name,
        early,
        write,
        storage,
        alloc,
        head,
    } in cases
    {
        let path = tmp(name);
        {
            let file = H5File::create(&path).unwrap();
            let mut b = file.new_dataset::<i32>().shape([16]).fill_value(7);
            if early {
                b = b.early_allocation();
            }
            let ds = b.create("d").unwrap();
            assert_eq!(
                ds.alloc_time().unwrap(),
                if early {
                    AllocTime::Early
                } else {
                    AllocTime::Late
                },
                "{name}"
            );
            match write {
                Write::Partial => ds.write_slice(&[0], &[2], &[1i32, 2]).unwrap(),
                Write::Full => ds.write_raw(&[1i32; 16]).unwrap(),
                Write::None => {}
            }
            file.close().unwrap();
        }
        assert_eq!(
            h5py_storage(&py, &path),
            (storage, storage > 0, alloc),
            "{name}"
        );
        let file = H5File::open(&path).unwrap();
        let got = file.dataset("d").unwrap().read_raw::<i32>().unwrap();
        assert_eq!(got[..4], head, "{name}");
        assert!(got[4..].iter().all(|&v| v == head[3]), "{name}");
        drop(file);
        std::fs::remove_file(&path).ok();
    }
}
