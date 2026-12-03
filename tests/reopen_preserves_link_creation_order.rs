//! An append session must keep a group's link creation order.
//!
//! libhdf5 lists — and netcdf-c numbers variables — in creation order when a
//! group tracks it, which every NetCDF-4 group does. The reopen walk meets
//! links in header-message order for compact storage, so the rewrite
//! must take each link's stored creation order rather than its discovery
//! order, or a session that changes nothing still reorders the group.
//!
//! The file is written by h5py/libhdf5 (the case that matters: files this
//! writer did not create), so the test needs an interpreter with h5py, found as
//! in `h5py_cross_validation.rs`: `RUST_HDF5_TEST_PYTHON`, else the pinned
//! paths. Without one it skips (passes).

use rust_hdf5::H5File;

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
        "rust_hdf5_reopen_corder_{}_{}.h5",
        name,
        std::process::id()
    ))
}

fn run_python(py: &str, script: &str) {
    let out = std::process::Command::new(py)
        .arg("-c")
        .arg(script)
        .output()
        .expect("run python");
    assert!(
        out.status.success(),
        "python failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Names deliberately out of alphabetical order. With `grp` the root holds 7
/// links and `grp` 3, so both stay in compact (header-message) storage — the
/// case the reopen walk used to reorder; dense storage already kept its order.
const NAMES: [&str; 6] = ["y", "x", "time", "Hs", "Tp", "Dir"];

fn check_script(path: &std::path::Path, expected_root: &[&str], expected_sub: &[&str]) -> String {
    format!(
        r#"
import h5py
def order(g):
    names = []
    g.id.links.iterate(lambda n: names.append(n.decode()), idx_type=h5py.h5.INDEX_CRT_ORDER)
    return names
with h5py.File(r"{}", "r") as f:
    assert order(f) == {:?}, order(f)
    assert order(f["grp"]) == {:?}, order(f["grp"])
"#,
        path.display(),
        expected_root,
        expected_sub
    )
}

#[test]
fn noop_append_session_keeps_link_creation_order() {
    let Some(py) = python() else { return };
    let path = tmp("noop");
    let names: Vec<&str> = NAMES.iter().copied().chain(["grp"]).collect();
    run_python(
        &py,
        &format!(
            r#"
import h5py, numpy as np
with h5py.File(r"{}", "w", libver="latest", track_order=True) as f:
    for n in {:?}:
        f.create_dataset(n, data=np.arange(3, dtype="f4"))
    g = f.create_group("grp", track_order=True)
    for n in ["c", "a", "b"]:
        g.create_dataset(n, data=np.zeros(1, dtype="i4"))
"#,
            path.display(),
            NAMES
        ),
    );
    run_python(&py, &check_script(&path, &names, &["c", "a", "b"]));

    let file = H5File::open_rw(&path).unwrap();
    file.close().unwrap();

    run_python(&py, &check_script(&path, &names, &["c", "a", "b"]));
    std::fs::remove_file(&path).ok();
}

#[test]
fn links_added_in_an_append_session_follow_the_existing_ones() {
    let Some(py) = python() else { return };
    let path = tmp("add");
    run_python(
        &py,
        &format!(
            r#"
import h5py, numpy as np
with h5py.File(r"{}", "w", libver="latest", track_order=True) as f:
    for n in {:?}:
        f.create_dataset(n, data=np.arange(3, dtype="f4"))
    g = f.create_group("grp", track_order=True)
    for n in ["c", "a", "b"]:
        g.create_dataset(n, data=np.zeros(1, dtype="i4"))
"#,
            path.display(),
            NAMES
        ),
    );

    let file = H5File::open_rw(&path).unwrap();
    let ds = file
        .new_dataset::<f32>()
        .shape([2])
        .create("added")
        .unwrap();
    ds.write_raw(&[1.0f32, 2.0]).unwrap();
    file.close().unwrap();

    let names: Vec<&str> = NAMES.iter().copied().chain(["grp", "added"]).collect();
    run_python(&py, &check_script(&path, &names, &["c", "a", "b"]));
    std::fs::remove_file(&path).ok();
}

/// Links the writer carries through by their bytes (here a soft link in the
/// root and one in `grp`) are renumbered with the modelled links, so no two
/// links of a group share a creation order after the rewrite.
#[test]
fn preserved_links_keep_their_place_in_the_creation_order() {
    let Some(py) = python() else { return };
    let path = tmp("preserved");
    run_python(
        &py,
        &format!(
            r#"
import h5py, numpy as np
with h5py.File(r"{}", "w", libver="latest", track_order=True) as f:
    f.create_dataset("a", data=np.zeros(1))
    f["s"] = h5py.SoftLink("/a")
    f.create_dataset("b", data=np.zeros(1))
    g = f.create_group("grp", track_order=True)
    g.create_dataset("c", data=np.zeros(1))
    g["t"] = h5py.SoftLink("/a")
    g.create_dataset("d", data=np.zeros(1))
"#,
            path.display()
        ),
    );
    let corders = |root: &[&str], sub: &[&str]| {
        format!(
            r#"
import h5py
def order(g):
    names = []
    g.id.links.iterate(lambda n: names.append(n.decode()), idx_type=h5py.h5.INDEX_CRT_ORDER)
    return names
def corders(g):
    return [g.id.links.get_info(n.encode()).corder for n in order(g)]
with h5py.File(r"{}", "r") as f:
    assert order(f) == {:?}, order(f)
    assert corders(f) == list(range({})), corders(f)
    assert order(f["grp"]) == {:?}, order(f["grp"])
    assert corders(f["grp"]) == list(range({})), corders(f["grp"])
"#,
            path.display(),
            root,
            root.len(),
            sub,
            sub.len()
        )
    };

    let file = H5File::open_rw(&path).unwrap();
    file.close().unwrap();
    run_python(&py, &corders(&["a", "s", "b", "grp"], &["c", "t", "d"]));

    let file = H5File::open_rw(&path).unwrap();
    file.new_dataset::<f32>()
        .shape([1])
        .create("added")
        .unwrap();
    file.close().unwrap();
    run_python(
        &py,
        &corders(&["a", "s", "b", "grp", "added"], &["c", "t", "d"]),
    );
    std::fs::remove_file(&path).ok();
}

/// Whether the root group's links live in dense storage, read off its Link
/// Info message in the file's bytes.
fn root_links_dense(path: &std::path::Path) -> bool {
    use rust_hdf5::format::messages::link_info::LinkInfoMessage;
    use rust_hdf5::format::messages::MSG_LINK_INFO;
    use rust_hdf5::format::object_header::ObjectHeader;
    use rust_hdf5::format::superblock::SuperblockV2V3;
    use rust_hdf5::format::{FormatContext, UNDEF_ADDR};

    let bytes = std::fs::read(path).unwrap();
    let sb = SuperblockV2V3::decode(&bytes).unwrap();
    let ctx = FormatContext {
        sizeof_addr: sb.sizeof_offsets,
        sizeof_size: sb.sizeof_lengths,
    };
    let root = ObjectHeader::decode(&bytes[sb.root_group_object_header_address as usize..])
        .unwrap()
        .0;
    let linfo = root
        .messages
        .iter()
        .find(|m| m.msg_type == MSG_LINK_INFO)
        .unwrap();
    LinkInfoMessage::decode(&linfo.data, &ctx)
        .unwrap()
        .0
        .fractal_heap_address
        != UNDEF_ADDR
}

/// A preserved link goes to dense storage with the rest of its group once
/// the group passes `max_compact`, its bytes becoming the heap object, as
/// libhdf5's `H5G_obj_insert` moves every link on the phase change.
#[test]
fn a_preserved_link_moves_to_dense_storage_with_its_group() {
    let Some(py) = python() else { return };
    let path = tmp("pins");
    let names: Vec<String> = (0..9).map(|i| format!("v{i}")).collect();
    run_python(
        &py,
        &format!(
            r#"
import h5py, numpy as np
with h5py.File(r"{}", "w", libver="latest", track_order=True) as f:
    f.create_dataset("a", data=np.zeros(1))
    f["s"] = h5py.SoftLink("/a")
"#,
            path.display()
        ),
    );
    let file = H5File::open_rw(&path).unwrap();
    for n in &names {
        file.new_dataset::<f32>().shape([1]).create(n).unwrap();
    }
    file.close().unwrap();
    assert!(root_links_dense(&path));
    let mut expected = vec!["a".to_string(), "s".to_string()];
    expected.extend(names.iter().cloned());
    run_python(
        &py,
        &format!(
            r#"
import h5py
def order(g):
    names = []
    g.id.links.iterate(lambda n: names.append(n.decode()), idx_type=h5py.h5.INDEX_CRT_ORDER)
    return names
with h5py.File(r"{}", "r") as f:
    assert order(f) == {:?}, order(f)
    assert [f.id.links.get_info(n.encode()).corder for n in order(f)] == list(range({}))
    assert f["s"].shape == (1,)
"#,
            path.display(),
            expected,
            expected.len()
        ),
    );
    std::fs::remove_file(&path).ok();
}

/// A soft link whose message is past the 64 KiB a header message can hold
/// keeps its group dense through a session that preserves it.
#[test]
fn a_preserved_link_too_large_for_a_header_message_stays_dense() {
    let path = tmp("oversized");
    let target = format!("/{}", "b".repeat(65_529));
    {
        let f = H5File::create(&path).unwrap();
        f.new_dataset::<f32>().shape([1]).create("a").unwrap();
        f.create_soft_link("long", &target).unwrap();
        f.close().unwrap();
    }
    {
        let f = H5File::open_rw(&path).unwrap();
        f.new_dataset::<f32>().shape([1]).create("x").unwrap();
        f.close().unwrap();
    }
    assert!(root_links_dense(&path));
    let f = H5File::open(&path).unwrap();
    assert_eq!(f.root_group().link_names().unwrap(), ["a", "long", "x"]);
    assert_eq!(
        f.root_group().link_class("long").unwrap(),
        rust_hdf5::LinkClass::Soft {
            path: target.clone()
        }
    );
    if let Some(py) = python() {
        run_python(
            &py,
            &format!(
                r#"
import h5py
with h5py.File(r"{}", "r") as f:
    assert sorted(f) == ["a", "long", "x"], sorted(f)
    assert f.get("long", getlink=True).path == {:?}
"#,
                path.display(),
                target
            ),
        );
    }
    std::fs::remove_file(&path).ok();
}
