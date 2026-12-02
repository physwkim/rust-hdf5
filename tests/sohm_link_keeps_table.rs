//! A link made to an object whose header holds shared messages leaves the
//! shared-message table as found, as libhdf5 1.14.6 and 2.0 leave it: the
//! header's link count changes, none of its shared messages does, and the
//! table changes only as one does (`H5SM_try_share`, `H5SM_delete`,
//! H5SM.c:1041, :1522 at eeba6ab8). "shared1" holds heap pointers, "shared0"
//! the first copy of the dataspace an index records in its header. Fixture `fixtures/sohm_named_attr.h5`
//! from `fixtures/gen_sohm.c`; `fixtures/gen_sohm_link_keeps_table.py`
//! replays the session through libhdf5 and reads the result back.

use std::path::Path;

use rust_hdf5::H5File;

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// The master table, its list index, the index heap's header and its one
/// direct block, as the fixture holds them.
const TABLE: [(&[u8; 4], usize, usize); 4] = [
    (b"SMTB", 88, 38),
    (b"SMLI", 1125, 858),
    (b"FRHP", 1983, 146),
    (b"FHDB", 5892, 1024),
];

#[test]
fn a_link_to_a_holder_of_shared_messages_leaves_the_table() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture = root.join("tests/fixtures/sohm_named_attr.h5");
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_link_keeps_table_{}.h5",
        std::process::id()
    ));
    std::fs::copy(&fixture, &work).unwrap();
    let f = H5File::open_rw(&work).unwrap();
    f.root_group().link("lnk", "/shared1").unwrap();
    f.root_group().link("lnk0", "/shared0").unwrap();
    f.close().unwrap();
    let (before, after) = (
        std::fs::read(&fixture).unwrap(),
        std::fs::read(&work).unwrap(),
    );
    for (sig, at, len) in TABLE {
        assert_eq!(&before[at..at + 4], sig);
        assert!(
            before[at..at + len] == after[at..at + len],
            "{} at {at} changed",
            String::from_utf8_lossy(sig)
        );
    }
    let script = root.join("tests/fixtures/gen_sohm_link_keeps_table.py");
    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I"])
            .arg(&script)
            .arg(&work)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap(), EXPECTED, "{py}");
    }
    std::fs::remove_file(&work).ok();
}

const EXPECTED: &str = "\
['lnk', 'lnk0', 'named_i32', 'shared0', 'shared1', 'shared2', 'shared3', 'uses_named']
True 2 True 2
lnk [0.5, 1.5, 2.5]
lnk0 [0.5, 1.5, 2.5]
named_i32 [0.5, 1.5, 2.5]
shared0 [0.5, 1.5, 2.5]
shared1 [0.5, 1.5, 2.5]
shared2 [0.5, 1.5, 2.5]
shared3 [0.5, 1.5, 2.5]
uses_named -
more [0, 1, 2, 3, 4, 5, 6, 7] [0.5, 1.5, 2.5]
";
