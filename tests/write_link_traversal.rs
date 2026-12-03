//! A file open for writing follows links in a path the way libhdf5 does:
//! hard and soft links, created this session or carried in by a reopen,
//! lead to their targets, and an external link leads into its target file.

use std::path::PathBuf;

use rust_hdf5::{H5File, Hdf5Error, Hyperslab, RegularHyperslab, Selection};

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
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    let g = f.create_group("g").unwrap();
    g.new_dataset::<i32>()
        .shape([4u64])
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
        .shape([2u64])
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
        .shape([2u64])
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
            .shape([2u64])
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
fn a_path_through_an_external_link_is_followed_whoever_made_the_link() {
    let path = tmp_path("external");
    let other = H5File::create(path.with_file_name("other.h5")).unwrap();
    other.create_group("x").unwrap();
    other.close().unwrap();
    let f = linked_file(&path);
    f.create_external_link("ext", "other.h5", "/x").unwrap();
    f.new_dataset::<i32>()
        .shape([2u64])
        .create("ext/y")
        .unwrap()
        .write_raw(&[1i32, 2])
        .unwrap();
    assert_eq!(
        f.dataset("ext/y").unwrap().read_raw::<i32>().unwrap(),
        [1, 2]
    );
    match f.delete_dataset("ext") {
        Err(Hdf5Error::Unsupported(msg)) => assert!(msg.contains("'ext'"), "{msg}"),
        other => panic!("removing the link itself: expected Unsupported, got {other:?}"),
    }
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    assert_eq!(
        f.dataset("ext/y").unwrap().read_raw::<i32>().unwrap(),
        [1, 2]
    );
    f.new_dataset::<i32>()
        .shape([2u64])
        .create("ext/z")
        .unwrap();
    f.close().unwrap();
    let other = H5File::open(path.with_file_name("other.h5")).unwrap();
    assert_eq!(other.dataset_names().unwrap(), ["x/y", "x/z"]);
}

const SOURCES: [(&str, &str); 4] = [
    ("alias", "data"),
    ("soft", "data"),
    ("g2/d", "g/d"),
    ("gs/d", "g/d"),
];

fn link_sources(path: &std::path::Path) -> H5File {
    let f = H5File::create(path).unwrap();
    f.new_dataset::<i32>()
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    f.create_group("g")
        .unwrap()
        .new_dataset::<i32>()
        .shape([4u64])
        .create("d")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    f.root_group().link("alias", "/data").unwrap();
    f.create_soft_link("soft", "/data").unwrap();
    f.root_group().link("g2", "/g").unwrap();
    f.create_soft_link("gs", "/g").unwrap();
    f
}

fn add_virtual(f: &H5File, source: &str) {
    f.new_dataset::<i32>()
        .shape([4u64])
        .fill_value(-1i32)
        .virtual_mapping(Selection::All, ".", source, [4u64], Selection::All)
        .create("v")
        .unwrap();
}

fn read_v(f: &H5File) -> Vec<i32> {
    f.dataset("v").unwrap().read_raw::<i32>().unwrap()
}

#[test]
fn a_write_session_reads_virtual_sources_named_through_links() {
    for (source, target) in SOURCES {
        let path = tmp_path("vds_session");
        let f = link_sources(&path);
        add_virtual(&f, source);
        assert_eq!(read_v(&f), [1, 2, 3, 4], "{source}");
        f.dataset(target).unwrap().write_raw(&[5, 6, 7, 8]).unwrap();
        assert_eq!(read_v(&f), [5, 6, 7, 8], "{source} after the write");
    }
}

#[test]
fn a_reopened_file_reads_virtual_sources_named_through_its_links() {
    for (source, target) in SOURCES {
        let path = tmp_path("vds_reopen");
        link_sources(&path).close().unwrap();
        let f = H5File::open_rw(&path).unwrap();
        add_virtual(&f, source);
        assert_eq!(read_v(&f), [1, 2, 3, 4], "{source}");
        f.dataset(target).unwrap().write_raw(&[5, 6, 7, 8]).unwrap();
        assert_eq!(read_v(&f), [5, 6, 7, 8], "{source} after the write");
    }
}

#[test]
fn a_write_session_reads_through_a_group_s_hard_link_to_itself() {
    let path = tmp_path("vds_self_link");
    let f = link_sources(&path);
    f.root_group()
        .group("g")
        .unwrap()
        .link("self", "/g")
        .unwrap();
    add_virtual(&f, "g/self/d");
    assert_eq!(read_v(&f), [1, 2, 3, 4]);
}

#[test]
fn a_write_session_reads_printf_sources_built_through_a_soft_link() {
    let path = tmp_path("vds_printf");
    let f = H5File::create(&path).unwrap();
    let g = f.create_group("g").unwrap();
    for b in 0..4 {
        g.new_dataset::<i32>()
            .shape([2u64])
            .create(&format!("block{b}"))
            .unwrap()
            .write_raw(&[10 * b, 10 * b + 1])
            .unwrap();
    }
    f.create_soft_link("gs", "/g").unwrap();
    let rows = Selection::Hyperslab {
        rank: 2,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0, 0],
            stride: vec![1, 1],
            count: vec![u64::MAX, 1],
            block: vec![1, 2],
        }),
    };
    f.new_dataset::<i32>()
        .shape([1u64, 2])
        .max_shape(&[None, Some(2)])
        .fill_value(-1i32)
        .virtual_mapping(rows, ".", "gs/block%b", [2u64], Selection::All)
        .create("p")
        .unwrap();
    let p = f.dataset("p").unwrap();
    assert_eq!(p.read_raw::<i32>().unwrap(), [0, 1, 10, 11, 20, 21, 30, 31]);
    assert_eq!(p.shape().unwrap(), [4, 2]);

    f.new_dataset::<i32>()
        .shape([2u64])
        .create("gs/block4")
        .unwrap()
        .write_raw(&[40, 41])
        .unwrap();
    assert_eq!(p.shape().unwrap(), [5, 2]);
    assert_eq!(
        p.read_raw::<i32>().unwrap(),
        [0, 1, 10, 11, 20, 21, 30, 31, 40, 41]
    );
}
