//! A group the reopen keeps by its bytes, and what is inside it, reads in a
//! write session as in a read-only open; a path through it to an object the
//! session models reaches the session's object. Fixture from
//! `fixtures/gen_kept_dataset_reads.py`.

use rust_hdf5::{H5File, H5Group};

const LATEST: &str = "tests/fixtures/kept_dataset_reads.h5";

fn work_copy(fixture: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_groups_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let work = dir.join("work.h5");
    std::fs::copy(fixture, &work).unwrap();
    work
}

/// Everything a group handle answers, each answer or its error.
fn answers(g: &H5Group) -> Vec<String> {
    let e = |e: rust_hdf5::Hdf5Error| e.to_string();
    let mut out = vec![
        g.name().to_string(),
        format!("{:?}", g.dataset_names().map_err(e)),
        format!("{:?}", g.group_names().map_err(e)),
        format!("{:?}", g.link_names().map_err(e)),
        format!("{:?}", g.named_datatype_names().map_err(e)),
        format!("{:?}", g.attr_names().map_err(e)),
        format!("{:?}", g.attr_creation_order().map_err(e)),
        format!("{:?}", g.attr_storage().map_err(e)),
        format!("{:?}", g.header_attr_count().map_err(e)),
        format!("{:?}", g.link_creation_order().map_err(e)),
        format!("{:?}", g.link_storage().map_err(e)),
        format!("{:?}", g.attrs_unreadable_reason().map_err(e)),
    ];
    for attr in ["g", "a", "zq_gbad"] {
        out.push(format!(
            "{:?} {:?}",
            g.attr(attr)
                .and_then(|a| a.read_numeric::<i32>())
                .map_err(e),
            g.attr_unreadable_reason(attr).map_err(e)
        ));
    }
    // `kid` is a group the session models: see the last test.
    for child in ["d", "alias", "soft", "sub", "t", "x", "nope"] {
        out.push(format!(
            "{child}: {:?} {:?} {:?} {:?}",
            g.link_class(child).map_err(e),
            g.unreadable_reason(child).map_err(e),
            g.group(child).map(|s| s.name().to_string()).map_err(e),
            // A write session reads `alias` through the session's `plain`,
            // which its miss names.
            g.named_datatype(child)
                .and_then(|t| t.datatype())
                .map(|t| t.to_string())
                .map_err(|err| (child != "alias").then(|| e(err))),
        ));
    }
    out
}

#[test]
fn a_kept_group_reads_in_a_write_session_as_in_a_read_only_open() {
    let ro = H5File::open(LATEST).unwrap();
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    for path in [
        "in_kept",
        "in_kept2",
        "in_kept/sub",
        "in_kept2/sub",
        "nope",
        "in_kept/nope",
    ] {
        let open = |f: &H5File| f.root_group().group(path).map_err(|e| e.to_string());
        match (open(&ro), open(&rw)) {
            (Ok(a), Ok(b)) => assert_eq!(answers(&b), answers(&a), "{path}"),
            (a, b) => assert_eq!(b.map(|_| ()), a.map(|_| ()), "{path}"),
        }
    }
    rw.close().unwrap();
}

/// What a write session lists of the whole file takes in what kept groups
/// hold, as a read-only open lists it.
#[test]
fn a_write_session_lists_what_a_kept_group_holds() {
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    let ro = H5File::open(LATEST).unwrap();
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    assert_eq!(
        sorted(rw.dataset_names().unwrap()),
        sorted(ro.dataset_names().unwrap())
    );
    assert_eq!(
        sorted(rw.named_datatype_names().unwrap()),
        sorted(ro.named_datatype_names().unwrap())
    );
    assert_eq!(rw.named_datatype_names().unwrap(), ["in_kept2/t"]);
    rw.close().unwrap();
}

/// A committed type inside a kept group opens on its own, before anything
/// else of the session has read a kept object.
#[test]
fn a_committed_type_inside_a_kept_group_opens_in_a_write_session() {
    let ro = H5File::open(LATEST).unwrap();
    let want = ro.named_datatype("in_kept/t").unwrap().datatype().unwrap();
    let rw = H5File::open_rw(work_copy(LATEST)).unwrap();
    assert_eq!(
        rw.named_datatype("in_kept/t").unwrap().datatype().unwrap(),
        want
    );
    rw.close().unwrap();
}

/// `in_kept/kid` is a hard link to `kid`, a group the session models: the
/// path opens the session's group, and what is written through it is there.
#[test]
fn a_kept_path_to_a_group_the_session_models_opens_the_session_group() {
    let work = work_copy(LATEST);
    let rw = H5File::open_rw(&work).unwrap();
    let ro = H5File::open(LATEST).unwrap();
    let in_kept = |f: &H5File| f.root_group().group("in_kept").unwrap();
    assert_eq!(
        in_kept(&rw).link_class("kid").unwrap(),
        in_kept(&ro).link_class("kid").unwrap()
    );
    let kid = in_kept(&rw).group("kid").unwrap();
    assert_eq!(kid.name(), "/in_kept/kid");
    kid.set_attr_numeric("n", &2i32).unwrap();
    drop(kid);
    rw.close().unwrap();
    let ro = H5File::open(&work).unwrap();
    let kid = ro.root_group().group("kid").unwrap();
    assert_eq!(kid.attr("n").unwrap().read_numeric::<i32>().unwrap(), 2);
}
