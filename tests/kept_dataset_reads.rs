//! A dataset the reopen keeps by its bytes is refused to writes, but read in
//! a write session it gives what a read-only open gives. Fixtures from
//! `fixtures/gen_kept_dataset_reads.py`.

use rust_hdf5::{H5File, Selection};

const LATEST: &str = "tests/fixtures/kept_dataset_reads.h5";
const V1: &str = "tests/fixtures/kept_dataset_reads_v1.h5";

const LATEST_NAMES: &[&str] = &[
    "plain",
    "attr_bad",
    "attr_bad_alias",
    "in_kept/d",
    "in_kept/alias",
    "in_kept/soft",
    "vds_kept",
    "nlink_bad",
    "nlink_bad2",
    "ea_bad",
    "vds_bad",
    "time",
    "hdr_bad",
];

fn work_copy(fixture: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_reads_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let work = dir.join("work.h5");
    std::fs::copy(fixture, &work).unwrap();
    work
}

/// Everything a read of `name` answers: shape and data, or the error.
fn read(file: &H5File, name: &str) -> Result<(Vec<u64>, bool, Vec<i32>), String> {
    let ds = file.dataset(name).map_err(|e| e.to_string())?;
    let data = ds.read_raw::<i32>().map_err(|e| e.to_string())?;
    Ok((ds.shape(), ds.is_chunked(), data))
}

#[test]
fn a_kept_dataset_reads_in_a_write_session_as_in_a_read_only_open() {
    for (fixture, names) in [(LATEST, LATEST_NAMES), (V1, &["plain", "mtime_bad"][..])] {
        let ro = H5File::open(fixture).unwrap();
        let rw = H5File::open_rw(work_copy(fixture)).unwrap();
        for name in names {
            assert_eq!(read(&rw, name), read(&ro, name), "{fixture} {name}");
            assert_eq!(
                rw.root_group().unreadable_reason(name).unwrap(),
                ro.root_group().unreadable_reason(name).unwrap(),
                "{fixture} {name}"
            );
        }
        rw.close().unwrap();
    }
    // An attribute set with one that does not decode still answers for the
    // others, in a write session as in a read.
    let ro = H5File::open(LATEST).unwrap();
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    let good = |f: &H5File| {
        f.dataset("attr_bad")
            .and_then(|d| d.attr("good"))
            .and_then(|a| a.read_numeric::<i32>())
            .map_err(|e| e.to_string())
    };
    assert_eq!(good(&rw), good(&ro));
    rw.close().unwrap();
}

/// A group whose links do not read whole is kept, and a path that a link the
/// crate cannot follow refuses: each answers as in a read-only open.
/// Fixtures from `fixtures/gen_unread_links.py` and
/// `fixtures/gen_user_defined_link.py`.
#[test]
fn a_path_through_a_kept_group_whose_links_do_not_read_answers_as_in_a_read_only_open() {
    let snod = (0..20).map(|i| format!("snod/n{i:02}"));
    let stab = ["d", "good/in0", "heap/in0", "heap/in1"].map(String::from);
    let compact = ["d", "compact/in0", "compact/in1", "dense/in0", "dense/in5"].map(String::from);
    let user = ["d", "ud", "ud/x", "s", "s2", "g/in", "g/ud2/y"].map(String::from);
    for (fixture, names) in [
        (
            "tests/fixtures/unread_links_stab.h5",
            stab.into_iter().chain(snod).collect::<Vec<_>>(),
        ),
        ("tests/fixtures/unread_links_compact.h5", compact.to_vec()),
        ("tests/fixtures/user_defined_link.h5", user.to_vec()),
    ] {
        let ro = H5File::open(fixture).unwrap();
        let rw = H5File::open_rw(work_copy(fixture)).unwrap();
        for name in &names {
            let read = |f: &H5File| {
                f.dataset(name)
                    .and_then(|d| d.read_raw::<i64>())
                    .map_err(|e| e.to_string())
            };
            let why = |f: &H5File| {
                f.root_group()
                    .unreadable_reason(name)
                    .map_err(|e| e.to_string())
            };
            assert_eq!(read(&rw), read(&ro), "{fixture} {name}");
            assert_eq!(why(&rw), why(&ro), "{fixture} {name}");
        }
        rw.close().unwrap();
    }
}

#[test]
fn a_kept_dataset_is_refused_to_writes_with_why_it_was_kept() {
    let work = work_copy(LATEST);
    let file = H5File::open_rw(&work).unwrap();
    let ds = file.dataset("attr_bad").unwrap();
    for err in [
        ds.write_raw(&[9i32; 4]).unwrap_err(),
        file.dataset_writer("attr_bad").err().unwrap(),
    ] {
        assert!(
            err.to_string().contains("kept exactly as it found it"),
            "{err}"
        );
    }
    drop(ds);
    file.close().unwrap();
    let file = H5File::open(&work).unwrap();
    assert_eq!(
        file.dataset("attr_bad").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
}

/// An attribute written through a handle on a kept object whose own
/// attribute set does not read, built or opened, is refused, as libhdf5
/// 1.14.6 and 2.0 refuse it (H5Aint.c:302 at eeba6ab8), and the file keeps
/// what it had. `tests/kept_attr_writes.rs` writes to the others.
#[test]
fn an_attribute_on_a_kept_object_whose_attributes_do_not_read_is_refused() {
    let work = work_copy(LATEST);
    let file = H5File::open_rw(&work).unwrap();
    let mut errs = Vec::new();
    for name in ["attr_bad", "vds_kept"] {
        let ds = file.dataset(name).unwrap();
        let attr = ds.new_attr::<i32>().shape(()).create("zz").unwrap();
        errs.push((name, attr.write_numeric(&1i32).unwrap_err()));
        errs.push((name, attr.write_string("s").unwrap_err()));
        let attr = ds.new_attr::<i32>().shape([1]).create("zz").unwrap();
        errs.push((name, attr.write_array(&[1i32]).unwrap_err()));
        errs.push((name, attr.write_string_array(&["s"]).unwrap_err()));
        errs.push((name, attr.write_object_references(&["/plain"]).unwrap_err()));
    }
    let group = file.root_group().group("in_kept").unwrap();
    errs.push((
        "in_kept",
        group.attr("g").unwrap().write_numeric(&1i32).unwrap_err(),
    ));
    errs.push(("in_kept", group.set_attr_numeric("zz", &1i32).unwrap_err()));
    for (name, err) in errs {
        assert!(
            err.to_string()
                .contains("its attributes do not read back whole"),
            "{name}: {err}"
        );
    }
    file.close().unwrap();
    let before = H5File::open(LATEST).unwrap();
    let after = H5File::open(&work).unwrap();
    for name in ["attr_bad", "vds_kept", "in_kept/d", "in_kept/sub/x"] {
        assert_eq!(
            after
                .dataset(name)
                .unwrap()
                .attr_names()
                .map_err(|e| e.to_string()),
            before
                .dataset(name)
                .unwrap()
                .attr_names()
                .map_err(|e| e.to_string()),
            "{name}"
        );
    }
    let attrs = |f: &H5File, g: &str| {
        let g = f.root_group().group(g).unwrap();
        (
            g.attr("a").and_then(|a| a.read_numeric::<i32>()).ok(),
            g.attr("g").and_then(|a| a.read_numeric::<i32>()).ok(),
        )
    };
    for g in ["in_kept", "in_kept/sub"] {
        assert_eq!(attrs(&after, g), attrs(&before, g), "{g}");
    }
}

/// `in_kept/alias` and `in_kept/soft` name `plain`, and `vds_kept` maps it:
/// read in the session, each sees what the session wrote to it, through a
/// handle that read it before the write too.
#[test]
fn a_kept_path_to_a_dataset_the_session_models_reads_the_session() {
    let file = H5File::open_rw(work_copy(LATEST)).unwrap();
    let names = ["in_kept/alias", "in_kept/soft", "vds_kept"];
    let opened: Vec<_> = names.iter().map(|n| file.dataset(n).unwrap()).collect();
    for (name, ds) in names.iter().zip(&opened) {
        assert_eq!(ds.read_raw::<i32>().unwrap(), [0, 1, 2, 3], "{name}");
    }
    file.dataset_writer("plain")
        .unwrap()
        .write_raw(&[9i32; 4])
        .unwrap();
    for (name, ds) in names.iter().zip(&opened) {
        assert_eq!(ds.read_raw::<i32>().unwrap(), [9; 4], "{name}, read again");
        assert_eq!(
            file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [9; 4],
            "{name}"
        );
    }
    drop(opened);
    file.close().unwrap();
}

#[test]
fn a_session_dataset_reads_a_kept_source() {
    let file = H5File::open_rw(work_copy(LATEST)).unwrap();
    file.new_dataset::<i32>()
        .shape([4])
        .fill_value(-1)
        .virtual_mapping(Selection::All, ".", "attr_bad", Selection::All)
        .create("v")
        .unwrap();
    assert_eq!(
        file.dataset("v").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    file.close().unwrap();
}

/// A reference to a kept dataset names it by the session's paths, and the
/// name opens it. libhdf5's search of this file fails at `nlink_bad` before
/// it reaches either, in a read-only open as in a write session; this crate
/// follows it in a read-only open only.
#[test]
fn a_reference_to_a_kept_dataset_names_it_in_a_write_session() {
    let reads = |f: &H5File| {
        f.dataset("refs")
            .unwrap()
            .read_references()
            .unwrap()
            .iter()
            .take(2)
            .map(|r| {
                let path = r.path().unwrap().to_string();
                let data = f.dataset(&path).unwrap().read_raw::<i32>().unwrap();
                (path, data)
            })
            .collect::<Vec<_>>()
    };
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    assert_eq!(
        reads(&rw),
        [
            ("/attr_bad".to_string(), vec![0, 1, 2, 3]),
            ("/in_kept2/d".to_string(), vec![0, 1, 2]),
        ]
    );
    rw.close().unwrap();
}

/// A reference in an attribute names a kept dataset by the session's paths,
/// whether or not the session's view holds the kept objects yet; see the
/// test above for libhdf5's search.
#[test]
fn a_reference_attribute_to_a_kept_dataset_names_it_in_a_write_session() {
    let named = |f: &H5File, ds: &str, attr: &str| {
        let refs = f.dataset(ds).unwrap().attr(attr).unwrap();
        let refs = refs.read_references().unwrap();
        refs.iter()
            .map(|r| r.path().map(str::to_string))
            .collect::<Vec<_>>()
    };
    let want = [Some("/vds_kept".to_string())];
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    assert_eq!(named(&rw, "plain", "rk"), want);
    let kept = rw.dataset("attr_bad").unwrap().attr("r").unwrap();
    rw.dataset_writer("plain")
        .unwrap()
        .write_raw(&[9i32; 4])
        .unwrap();
    let after_write = kept.read_references().unwrap();
    assert_eq!(after_write[0].path(), Some("/vds_kept"));
    drop(kept);
    rw.close().unwrap();
}

/// The one read that differs by intent: libhdf5 refuses to open an object
/// with an unknown message flagged fail-if-unknown-and-open-for-write when
/// the file is open for writing (H5Ocache.c:1374), and reads it otherwise.
#[test]
fn a_fail_if_unknown_for_write_message_refuses_the_read_in_a_write_session() {
    let ro = H5File::open(LATEST).unwrap();
    assert_eq!(
        read(&ro, "unknown_w"),
        Ok((vec![4], false, vec![0, 1, 2, 3]))
    );
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    let err = read(&rw, "unknown_w").unwrap_err();
    assert!(err.contains("'fail if unknown' flag found"), "{err}");
    rw.close().unwrap();
}
