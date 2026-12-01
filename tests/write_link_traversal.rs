//! A file open for writing follows links in a path the way libhdf5 does:
//! hard and soft links, created this session or carried in by a reopen,
//! lead to their targets, and an external link is refused on every path.

use std::path::PathBuf;

use rust_hdf5::{H5File, Hdf5Error};

fn tmp_path(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_write_links_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("f.h5")
}

fn linked_file(path: &std::path::Path) -> H5File {
    let f = H5File::create(path).unwrap();
    f.new_dataset::<i32>()
        .shape([4usize])
        .create("data")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    let g = f.create_group("g").unwrap();
    g.new_dataset::<i32>()
        .shape([4usize])
        .create("d")
        .unwrap()
        .write_raw(&[5, 6, 7, 8])
        .unwrap();
    f.create_soft_link("soft", "/data").unwrap();
    f.create_soft_link("gs", "/g").unwrap();
    g.create_soft_link("rel", "d").unwrap();
    f.create_soft_link("chain", "gs/rel").unwrap();
    f
}

fn assert_reads_through_soft_links(f: &H5File) {
    let read = |name: &str| f.dataset(name).unwrap().read_raw::<i32>().unwrap();
    assert_eq!(read("soft"), [1, 2, 3, 4]);
    assert_eq!(read("gs/d"), [5, 6, 7, 8]);
    assert_eq!(read("g/rel"), [5, 6, 7, 8]);
    assert_eq!(read("gs/rel"), [5, 6, 7, 8]);
    assert_eq!(read("chain"), [5, 6, 7, 8]);
    assert_eq!(
        f.root_group()
            .group("gs")
            .unwrap()
            .dataset_writer("d")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [5, 6, 7, 8]
    );
}

#[test]
fn a_write_session_opens_objects_through_its_soft_links() {
    let path = tmp_path("session");
    let f = linked_file(&path);
    assert_reads_through_soft_links(&f);

    f.dataset("soft").unwrap().write_raw(&[9, 9, 9, 9]).unwrap();
    f.new_dataset::<i32>()
        .shape([2usize])
        .create("gs/new")
        .unwrap()
        .write_raw(&[3, 4])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(
        f.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        [9; 4]
    );
    assert_eq!(
        f.dataset("g/new").unwrap().read_raw::<i32>().unwrap(),
        [3, 4]
    );
}

#[test]
fn a_reopened_file_opens_objects_through_the_soft_links_it_carried() {
    let path = tmp_path("reopen");
    linked_file(&path).close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    assert_reads_through_soft_links(&f);
    f.new_dataset::<i32>()
        .shape([2usize])
        .create("gs/new")
        .unwrap();
    f.close().unwrap();
    assert!(H5File::open(&path).unwrap().dataset("g/new").is_ok());
}

#[test]
fn a_create_at_a_link_s_name_is_refused_not_redirected() {
    let path = tmp_path("leaf");
    let f = linked_file(&path);
    f.create_soft_link("dangling", "/nowhere").unwrap();

    for name in ["dangling", "gs", "soft"] {
        let err = f
            .new_dataset::<i32>()
            .shape([2usize])
            .create(name)
            .err()
            .unwrap_or_else(|| panic!("creating '{name}' should be refused"));
        assert!(
            err.to_string().contains("already exists"),
            "{name}: unexpected error: {err}"
        );
    }
    assert!(f.create_group("dangling").is_err());
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert!(f.dataset("nowhere").is_err());
    assert_eq!(
        f.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
}

#[test]
fn a_path_through_an_external_link_is_refused_whoever_made_the_link() {
    let path = tmp_path("external");
    let f = linked_file(&path);
    f.create_external_link("ext", "other.h5", "/x").unwrap();
    let unsupported = |r: Result<(), Hdf5Error>, what: &str| match r {
        Err(Hdf5Error::Unsupported(msg)) => assert!(msg.contains("'ext'"), "{what}: {msg}"),
        other => panic!("{what}: expected Unsupported, got {other:?}"),
    };
    unsupported(f.dataset("ext").map(drop), "session open");
    unsupported(
        f.new_dataset::<i32>()
            .shape([2usize])
            .create("ext/y")
            .map(drop),
        "session create",
    );
    unsupported(f.delete_dataset("ext"), "session delete");
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    unsupported(f.dataset("ext").map(drop), "reopen open");
    unsupported(
        f.new_dataset::<i32>()
            .shape([2usize])
            .create("ext/y")
            .map(drop),
        "reopen create",
    );
}
