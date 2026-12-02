//! Paths that cross an external link in a file open for writing, against
//! libhdf5 1.14.6 and 2.0.0 opened `r+`: the target opens read-write under
//! the same locking, what is written lands in it, and it closes when the
//! last object reached through the link does.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::{DatatypeMessage, FileLocking, H5File, H5FileOptions, LibverBound};

fn enabled() -> H5FileOptions {
    H5File::options().locking(FileLocking::Enabled)
}

fn tmp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_elink_write_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `a.h5` holding `to_b` → `<b_name>:/`, and the target holding `d = [1, 2, 3, 4]`.
fn linked_pair(dir: &Path, b_dir: &Path, b_name: &str) -> PathBuf {
    let b = enabled().create(b_dir.join(b_name)).unwrap();
    b.new_dataset::<i32>()
        .shape([4u64])
        .create("d")
        .unwrap()
        .write_raw(&[1i32, 2, 3, 4])
        .unwrap();
    b.close().unwrap();
    let a = dir.join("a.h5");
    let file = enabled().create(&a).unwrap();
    file.create_external_link("to_b", b_name, "/").unwrap();
    file.close().unwrap();
    a
}

fn datatype_flags(file: &H5File, path: &str) -> u8 {
    file.object_message_flags(path)
        .unwrap()
        .into_iter()
        .find(|&(kind, _)| kind == 3)
        .unwrap()
        .1
}

#[test]
fn what_is_written_through_the_link_lands_in_the_target() {
    let dir = tmp_dir("lands");
    let a = linked_pair(&dir, &dir, "b.h5");
    {
        let file = enabled().open_rw(&a).unwrap();
        file.dataset_writer("to_b/d")
            .unwrap()
            .write_raw(&[5i32, 6, 7, 8])
            .unwrap();
        file.new_dataset::<i32>()
            .shape([2u64])
            .create("to_b/new")
            .unwrap()
            .write_raw(&[9i32, 10])
            .unwrap();
        let g = file.create_group("to_b/g").unwrap();
        g.create_group("inner").unwrap();
        file.root_group()
            .group("to_b")
            .unwrap()
            .write_vlen_strings("s", &["x", "yz"])
            .unwrap();
        file.close().unwrap();
    }
    let b = enabled().open(dir.join("b.h5")).unwrap();
    assert_eq!(
        b.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [5, 6, 7, 8]
    );
    assert_eq!(
        b.dataset("new").unwrap().read_raw::<i32>().unwrap(),
        [9, 10]
    );
    assert_eq!(
        b.root_group().group("g").unwrap().group_names().unwrap(),
        ["inner"]
    );
    assert_eq!(
        b.dataset("s").unwrap().read_vlen_strings().unwrap(),
        ["x", "yz"]
    );
    let file = enabled().open(&a).unwrap();
    assert_eq!(file.root_group().link_names().unwrap(), ["to_b"]);
    let _ = std::fs::remove_dir_all(dir);
}

/// A→B→A reaches the file already open for writing, which a second open
/// would be refused by its own lock, and sees what the session has not yet
/// flushed.
#[test]
fn a_chain_back_to_the_writing_file_reaches_its_session() {
    let dir = tmp_dir("back");
    let a = linked_pair(&dir, &dir, "b.h5");
    {
        let b = enabled().open_rw(dir.join("b.h5")).unwrap();
        b.create_external_link("back", "a.h5", "/").unwrap();
        b.close().unwrap();
    }
    let file = enabled().open_rw(&a).unwrap();
    file.new_dataset::<i32>()
        .shape([3u64])
        .create("x")
        .unwrap()
        .write_raw(&[7i32, 8, 9])
        .unwrap();
    assert_eq!(
        file.dataset("to_b/back/x")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [7, 8, 9]
    );
    file.create_group("to_b/back/g").unwrap();
    file.close().unwrap();
    let file = enabled().open(&a).unwrap();
    let mut names = file.root_group().group_names().unwrap();
    names.sort();
    assert_eq!(names, ["g"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_target_closes_with_the_last_object_reached_through_it() {
    let dir = tmp_dir("release");
    let a = linked_pair(&dir, &dir, "b.h5");
    let b = dir.join("b.h5");
    let file = enabled().open_rw(&a).unwrap();
    let ds = file.dataset_writer("to_b/d").unwrap();
    assert!(
        enabled().open(&b).is_err(),
        "the target holds its write lock"
    );
    let again = file.dataset("to_b/d").unwrap();
    drop(ds);
    assert!(
        enabled().open(&b).is_err(),
        "one object is still open in it"
    );
    drop(again);
    enabled().open(&b).unwrap().close().unwrap();
    file.close().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_hard_link_between_files_is_refused() {
    let dir = tmp_dir("hard");
    let a = linked_pair(&dir, &dir, "b.h5");
    {
        let b = enabled().open_rw(dir.join("b.h5")).unwrap();
        b.create_external_link("back", "a.h5", "/").unwrap();
        b.close().unwrap();
    }
    let file = enabled().open_rw(&a).unwrap();
    file.create_group("here").unwrap();
    let into_b = file.root_group().link("h", "to_b/d").unwrap_err();
    assert!(
        into_b
            .to_string()
            .contains("interfile hard links are not allowed"),
        "{into_b}"
    );
    let from_b = file
        .root_group()
        .group("to_b")
        .unwrap()
        .link("h", "back/here")
        .unwrap_err();
    assert!(
        from_b
            .to_string()
            .contains("interfile hard links are not allowed"),
        "{from_b}"
    );
    file.root_group()
        .group("to_b")
        .unwrap()
        .link("h", "/d")
        .unwrap();
    file.close().unwrap();
    let b = enabled().open(dir.join("b.h5")).unwrap();
    assert_eq!(
        b.dataset("h").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// A dataset an external link puts in another file holds a copy of a type
/// committed in this one; a type committed in the target is shared.
#[test]
fn a_committed_type_is_shared_only_within_its_own_file() {
    let dir = tmp_dir("committed");
    let a = linked_pair(&dir, &dir, "b.h5");
    {
        let file = enabled().open_rw(&a).unwrap();
        let _held = file.root_group().group("to_b").unwrap();
        file.commit_datatype("t", DatatypeMessage::i32_type())
            .unwrap();
        file.commit_datatype("to_b/bt", DatatypeMessage::i32_type())
            .unwrap();
        file.named_datatype("to_b/bt").unwrap();
        for (name, committed) in [
            ("same", "t"),
            ("to_b/copied", "t"),
            ("to_b/shared", "to_b/bt"),
        ] {
            file.new_dataset::<i32>()
                .committed_type(committed)
                .shape([2u64])
                .create(name)
                .unwrap()
                .write_raw(&[3i32, 4])
                .unwrap();
        }
        file.close().unwrap();
    }
    let file = enabled().open(&a).unwrap();
    assert_ne!(datatype_flags(&file, "same") & 0x02, 0);
    let b = enabled().open(dir.join("b.h5")).unwrap();
    assert_eq!(datatype_flags(&b, "copied") & 0x02, 0);
    assert_ne!(datatype_flags(&b, "shared") & 0x02, 0);
    assert_eq!(b.named_datatype_names().unwrap(), ["bt"]);
    assert_eq!(
        b.dataset("copied").unwrap().read_raw::<i32>().unwrap(),
        [3, 4]
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// The target opens under the bound the linking file was given, as
/// `H5L__extern_traverse` opens it with `H5F_get_access_plist` of the parent.
#[test]
fn the_target_opens_under_the_linking_file_s_bound() {
    let dir = tmp_dir("libver");
    let a = linked_pair(&dir, &dir, "b.h5");
    let member = |name: &str, offset| CompoundMember {
        name: name.into(),
        offset,
        datatype: DatatypeMessage::f32_type(),
    };
    let compound = DatatypeMessage::Compound {
        size: 8,
        members: vec![member("x", 0), member("y", 4)],
    };
    {
        let file = enabled().open_rw(&a).unwrap();
        file.set_libver_bound(LibverBound::V112).unwrap();
        file.new_dataset::<u8>()
            .datatype(compound)
            .shape([2u64])
            .create("to_b/c")
            .unwrap()
            .write_raw_bytes(&[0u8; 16])
            .unwrap();
        file.close().unwrap();
    }
    let b = enabled().open(dir.join("b.h5")).unwrap();
    assert_eq!(b.object_datatype_versions("c").unwrap()[0].version, 4);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn deleting_through_the_link_removes_from_the_target() {
    let dir = tmp_dir("delete");
    let a = linked_pair(&dir, &dir, "b.h5");
    {
        let file = enabled().open_rw(&a).unwrap();
        file.delete_dataset("to_b/d").unwrap();
        file.close().unwrap();
    }
    let b = enabled().open(dir.join("b.h5")).unwrap();
    assert!(b.dataset_names().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn elink_prefix_finds_the_target_of_a_file_open_for_writing() {
    let dir = tmp_dir("prefix");
    let sub = dir.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    let b_name = format!("{}.h5", dir.file_name().unwrap().to_str().unwrap());
    let a = linked_pair(&dir, &sub, &b_name);
    let file = enabled().open_rw(&a).unwrap();
    assert!(file.dataset("to_b/d").is_err());
    drop(file);
    let file = enabled()
        .elink_prefix(sub.to_str().unwrap())
        .open_rw(&a)
        .unwrap();
    assert_eq!(
        file.dataset("to_b/d").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    file.close().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}
