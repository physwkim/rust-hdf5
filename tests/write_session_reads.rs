//! Reads through a file open for writing see what the session has written,
//! and the same values a reader of the closed file sees.

use std::path::{Path, PathBuf};

use rust_hdf5::{
    ChunkIndex, DatasetAccess, H5Dataset, H5File, Hyperslab, RegularHyperslab, Selection,
    VarLenUnicode,
};

fn tmp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_session_read_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn block(start: usize, len: usize) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![start as u64],
            stride: vec![len as u64],
            count: vec![1],
            block: vec![len as u64],
        }),
    }
}

fn seq(n: usize, base: i32) -> Vec<i32> {
    (0..n as i32).map(|i| base + i).collect()
}

fn assert_closed_reads(path: &Path, live: &[(&str, Vec<i32>)]) {
    let file = H5File::open(path).unwrap();
    for (name, want) in live {
        assert_eq!(
            &file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            want,
            "{name} after close"
        );
    }
}

#[test]
fn open_rw_reads_existing_data_and_its_own_writes() {
    let dir = tmp_dir("rw");
    let path = dir.join("f.h5");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([8])
            .create("contig")
            .unwrap()
            .write_raw(&seq(8, 0))
            .unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0])
            .chunk(&[4])
            .max_shape(&[None])
            .create("grow")
            .unwrap();
        ds.append(&seq(6, 100)).unwrap();
        file.close().unwrap();
    }

    let file = H5File::open_rw(&path).unwrap();
    let contig = file.dataset("contig").unwrap();
    let grow = file.dataset("grow").unwrap();
    assert_eq!(contig.read_raw::<i32>().unwrap(), seq(8, 0));
    assert_eq!(grow.read_raw::<i32>().unwrap(), seq(6, 100));
    assert_eq!(
        contig.datatype().unwrap(),
        <i32 as rust_hdf5::H5Type>::hdf5_type()
    );
    assert_eq!(
        grow.chunk_index().unwrap(),
        Some(ChunkIndex::ExtensibleArray)
    );

    contig.write_slice(&[2], &[3], &[-1, -2, -3]).unwrap();
    let contig_now = vec![0, 1, -1, -2, -3, 5, 6, 7];
    assert_eq!(contig.read_raw::<i32>().unwrap(), contig_now);

    grow.append(&seq(5, 106)).unwrap();
    let grow_now = seq(11, 100);
    assert_eq!(grow.read_raw::<i32>().unwrap(), grow_now);
    assert_eq!(grow.read_slice::<i32>(&[5], &[3]).unwrap(), [105, 106, 107]);
    assert_eq!(grow.max_shape().unwrap(), [None]);

    drop((contig, grow));
    file.close().unwrap();
    assert_closed_reads(&path, &[("contig", contig_now), ("grow", grow_now)]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn every_chunk_index_reads_back_in_the_session() {
    let dir = tmp_dir("index");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let make = |name: &str, shape: &[u64], chunk: &[u64], max: Option<&[Option<u64>]>| {
        let mut b = file.new_dataset::<i32>().shape(shape).chunk(chunk);
        if let Some(max) = max {
            b = b.max_shape(max);
        }
        b.create(name).unwrap()
    };
    let earray = make("earray", &[0], &[4], Some(&[None]));
    let farray = make("farray", &[16], &[4], None);
    let btree2 = make("btree2", &[4, 4], &[2, 2], Some(&[None, None]));
    let single = make("single", &[8], &[8], None);
    let implicit = file
        .new_dataset::<i32>()
        .shape([16])
        .chunk(&[4])
        .fill_value(-7)
        .early_allocation()
        .create("implicit")
        .unwrap();
    #[cfg(feature = "deflate")]
    let filtered = file
        .new_dataset::<i32>()
        .shape([0])
        .chunk(&[4])
        .max_shape(&[None])
        .deflate(4)
        .create("filtered")
        .unwrap();
    file.set_libver_latest(false).unwrap();
    let btree1 = make("btree1", &[0], &[4], Some(&[None]));

    let kinds: [(&H5Dataset, ChunkIndex); 6] = [
        (&earray, ChunkIndex::ExtensibleArray),
        (&farray, ChunkIndex::FixedArray),
        (&btree2, ChunkIndex::BtreeV2),
        (&single, ChunkIndex::SingleChunk),
        (&implicit, ChunkIndex::Implicit),
        (&btree1, ChunkIndex::BtreeV1),
    ];
    for (ds, kind) in kinds {
        assert_eq!(ds.chunk_index().unwrap(), Some(kind));
    }

    earray.append(&seq(10, 0)).unwrap();
    btree1.append(&seq(10, 50)).unwrap();
    farray.write_raw(&seq(16, 200)).unwrap();
    single.write_raw(&seq(8, 300)).unwrap();
    btree2.write_raw(&seq(16, 400)).unwrap();
    implicit.write_slice(&[4], &[4], &[1, 2, 3, 4]).unwrap();
    #[cfg(feature = "deflate")]
    filtered.append(&seq(10, 600)).unwrap();

    assert_eq!(earray.read_raw::<i32>().unwrap(), seq(10, 0));
    assert_eq!(btree1.read_raw::<i32>().unwrap(), seq(10, 50));
    assert_eq!(farray.read_raw::<i32>().unwrap(), seq(16, 200));
    assert_eq!(single.read_raw::<i32>().unwrap(), seq(8, 300));
    assert_eq!(btree2.read_raw::<i32>().unwrap(), seq(16, 400));
    let mut implicit_now = vec![-7; 16];
    implicit_now[4..8].copy_from_slice(&[1, 2, 3, 4]);
    assert_eq!(implicit.read_raw::<i32>().unwrap(), implicit_now);
    #[cfg(feature = "deflate")]
    assert_eq!(filtered.read_raw::<i32>().unwrap(), seq(10, 600));

    // Grow past the extent the handles were created with, then rewrite
    // across a chunk boundary.
    earray.append(&seq(3, 10)).unwrap();
    btree1.append(&seq(3, 60)).unwrap();
    btree2.extend(&[6, 4]).unwrap();
    btree2.write_slice(&[4, 0], &[2, 4], &seq(8, 416)).unwrap();
    farray.write_slice(&[3], &[2], &[-1, -2]).unwrap();
    #[cfg(feature = "deflate")]
    filtered.write_slice(&[2], &[4], &[-1, -2, -3, -4]).unwrap();

    let earray_now = seq(13, 0);
    let btree1_now = seq(13, 50);
    let btree2_now = seq(24, 400);
    let mut farray_now = seq(16, 200);
    farray_now[3..5].copy_from_slice(&[-1, -2]);
    assert_eq!(earray.read_raw::<i32>().unwrap(), earray_now);
    assert_eq!(btree1.read_raw::<i32>().unwrap(), btree1_now);
    assert_eq!(btree2.read_raw::<i32>().unwrap(), btree2_now);
    assert_eq!(
        btree2.read_slice::<i32>(&[3, 1], &[2, 2]).unwrap(),
        [413, 414, 417, 418]
    );
    assert_eq!(farray.read_raw::<i32>().unwrap(), farray_now);
    #[cfg(feature = "deflate")]
    let filtered_now = {
        let mut v = seq(10, 600);
        v[2..6].copy_from_slice(&[-1, -2, -3, -4]);
        assert_eq!(filtered.read_raw::<i32>().unwrap(), v);
        v
    };

    drop((earray, farray, btree2, single, implicit, btree1));
    #[cfg(feature = "deflate")]
    drop(filtered);
    file.close().unwrap();
    let closed = [
        ("earray", earray_now),
        ("btree1", btree1_now),
        ("btree2", btree2_now),
        ("farray", farray_now),
        ("single", seq(8, 300)),
        ("implicit", implicit_now),
        #[cfg(feature = "deflate")]
        ("filtered", filtered_now),
    ];
    assert_closed_reads(&path, &closed);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn compact_contiguous_and_external_read_back_in_the_session() {
    let dir = tmp_dir("layouts");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let compact = file
        .new_dataset::<i32>()
        .shape([6])
        .compact()
        .create("compact")
        .unwrap();
    let contig = file
        .new_dataset::<i32>()
        .shape([6])
        .create("contig")
        .unwrap();
    let external = file
        .new_dataset::<i32>()
        .shape([6])
        .external(&[("raw.bin", 0, 24)])
        .efile_prefix(dir.display().to_string())
        .create("external")
        .unwrap();
    compact.write_raw(&seq(6, 0)).unwrap();
    contig.write_raw(&seq(6, 10)).unwrap();
    external.write_raw(&seq(6, 20)).unwrap();

    assert_eq!(compact.read_raw::<i32>().unwrap(), seq(6, 0));
    assert_eq!(contig.read_raw::<i32>().unwrap(), seq(6, 10));
    assert_eq!(external.read_raw::<i32>().unwrap(), seq(6, 20));
    assert_eq!(
        external.read_slice::<i32>(&[2], &[3]).unwrap(),
        [22, 23, 24]
    );

    let compact_now = vec![0, -1, -2, 3, 4, 5];
    compact.write_slice(&[1], &[2], &[-1, -2]).unwrap();
    assert_eq!(compact.read_raw::<i32>().unwrap(), compact_now);

    drop((compact, contig, external));
    file.close().unwrap();
    assert_closed_reads(&path, &[("compact", compact_now), ("contig", seq(6, 10))]);
    let file = H5File::open(&path).unwrap();
    let access = rust_hdf5::DatasetAccess::new().efile_prefix(dir.display().to_string());
    assert_eq!(
        file.dataset_with("external", access)
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        seq(6, 20)
    );
    drop(file);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_dataset_not_yet_written_reads_as_zeros() {
    let dir = tmp_dir("unwritten");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([4])
        .create("unwritten")
        .unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), [0; 4]);
    assert_eq!(ds.read_slice::<i32>(&[1], &[2]).unwrap(), [0; 2]);
    drop(ds);
    file.close().unwrap();
    assert_closed_reads(&path, &[("unwritten", vec![0; 4])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn virtual_datasets_read_their_sources_in_the_session() {
    let dir = tmp_dir("vds");
    {
        let src = H5File::create(dir.join("src.h5")).unwrap();
        src.new_dataset::<i32>()
            .shape([4])
            .create("data")
            .unwrap()
            .write_raw(&seq(4, 100))
            .unwrap();
        src.close().unwrap();
    }
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let local = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("local")
        .unwrap();
    local.write_raw(&seq(4, 0)).unwrap();
    let vds = file
        .new_dataset::<i32>()
        .shape([8])
        .virtual_mapping(block(0, 4), ".", "local", [4u64], Selection::All)
        .virtual_mapping(block(4, 4), "src.h5", "data", [4u64], Selection::All)
        .create("v")
        .unwrap();

    let mut want = seq(4, 0);
    want.extend(seq(4, 100));
    assert_eq!(vds.read_raw::<i32>().unwrap(), want);

    local.write_slice(&[1], &[2], &[-1, -2]).unwrap();
    want[1..3].copy_from_slice(&[-1, -2]);
    assert_eq!(vds.read_raw::<i32>().unwrap(), want);
    assert_eq!(
        vds.read_slice::<i32>(&[2], &[4]).unwrap(),
        [-2, 3, 100, 101]
    );

    drop((local, vds));
    file.close().unwrap();
    assert_closed_reads(&path, &[("v", want)]);
    std::fs::remove_dir_all(&dir).ok();
}

/// A virtual dataset holds the open of each source it has read
/// (H5Dvirtual.c:901-902), and a later open of that source joins it, so it
/// may not disagree about the external file prefix (H5Dint.c:1533-1545).
/// Measured under libhdf5 1.14.6 and 2.0.0, read-only and `r+`: with `v`
/// open and read, opening `x` under a prefix is refused, and allowed once `v`
/// is closed.
#[test]
fn an_open_of_a_source_joins_the_open_a_virtual_dataset_holds_in_the_session() {
    let dir = tmp_dir("vds_source_join");
    let file = H5File::create(dir.join("main.h5")).unwrap();
    file.new_dataset::<i32>()
        .shape([4])
        .create("x")
        .unwrap()
        .write_raw(&seq(4, 0))
        .unwrap();
    drop(
        file.new_dataset::<i32>()
            .shape([4])
            .virtual_mapping(Selection::All, ".", "x", [4u64], Selection::All)
            .create("v")
            .unwrap(),
    );
    let far = || DatasetAccess::new().efile_prefix(dir.join("far").display().to_string());
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), seq(4, 0));
    assert!(
        file.dataset_with("x", far()).is_err(),
        "`v` holds the open of `x`, which disagrees about the prefix"
    );
    drop(v);
    assert_eq!(
        file.dataset_with("x", far())
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        seq(4, 0)
    );
    file.close().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// The first open's printf gap holds for every handle until the last one
/// goes (H5Dvirtual.c:2178-2188), whichever handle does the reading.
#[test]
fn the_first_open_of_a_virtual_dataset_fixes_its_gap_in_the_session() {
    let dir = tmp_dir("vds_gap");
    let file = H5File::create(dir.join("main.h5")).unwrap();
    for (b, base) in [(0, 0i32), (1, 100), (3, 300)] {
        file.new_dataset::<i32>()
            .shape([2u64])
            .create(&format!("block{b}"))
            .unwrap()
            .write_raw(&[base, base + 1])
            .unwrap();
    }
    let rows = Selection::Hyperslab {
        rank: 2,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0, 0],
            stride: vec![1, 1],
            count: vec![u64::MAX, 1],
            block: vec![1, 2],
        }),
    };
    drop(
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7i32)
            .virtual_mapping(rows, ".", "block%b", [2u64], Selection::All)
            .create("vds")
            .unwrap(),
    );
    let gap = |g: u64| DatasetAccess::new().virtual_printf_gap(g);
    let two = vec![0, 1, 100, 101];
    let four = vec![0, 1, 100, 101, -7, -7, 300, 301];
    {
        let a = file.dataset_with("vds", gap(0)).unwrap();
        let b = file.dataset_with("vds", gap(1)).unwrap();
        assert_eq!(
            (a.shape().unwrap(), b.shape().unwrap()),
            (vec![2, 2], vec![2, 2])
        );
        assert_eq!(b.read_raw::<i32>().unwrap(), two);
        assert_eq!(a.read_raw::<i32>().unwrap(), two);
        assert_eq!(b.read_raw::<i32>().unwrap(), two);
    }
    {
        let c = file.dataset_with("vds", gap(1)).unwrap();
        let d = file.dataset_with("vds", gap(0)).unwrap();
        assert_eq!(
            (c.shape().unwrap(), d.shape().unwrap()),
            (vec![4, 2], vec![4, 2])
        );
        assert_eq!(d.read_raw::<i32>().unwrap(), four);
        assert_eq!(c.read_raw::<i32>().unwrap(), four);
    }
    let e = file.dataset_with("vds", gap(0)).unwrap();
    assert_eq!(e.shape().unwrap(), [2, 2]);
    assert_eq!(e.read_raw::<i32>().unwrap(), two);
    file.new_dataset::<i32>()
        .shape([2u64])
        .create("block2")
        .unwrap()
        .write_raw(&[200, 201])
        .unwrap();
    assert_eq!(e.shape().unwrap(), [4, 2]);
    assert_eq!(
        e.read_raw::<i32>().unwrap(),
        [0, 1, 100, 101, 200, 201, 300, 301]
    );
    drop(e);
    file.close().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_virtual_read_sees_the_session_through_nested_sources() {
    let dir = tmp_dir("vds_nested");
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let leaf = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("leaf")
        .unwrap();
    leaf.write_raw(&seq(4, 10)).unwrap();
    for (name, source) in [("mid", "leaf"), ("top", "mid")] {
        drop(
            file.new_dataset::<i32>()
                .shape([4])
                .virtual_mapping(Selection::All, ".", source, [4u64], Selection::All)
                .create(name)
                .unwrap(),
        );
    }
    let top = file.dataset("top").unwrap();
    assert_eq!(top.read_raw::<i32>().unwrap(), seq(4, 10));
    leaf.write_slice(&[2], &[2], &[-3, -4]).unwrap();
    assert_eq!(top.read_raw::<i32>().unwrap(), [10, 11, -3, -4]);
    drop((leaf, top));
    file.close().unwrap();
    assert_closed_reads(&path, &[("top", vec![10, 11, -3, -4])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_source_in_another_file_that_points_back_reads_the_session() {
    let dir = tmp_dir("vds_back");
    {
        let other = H5File::create(dir.join("other.h5")).unwrap();
        drop(
            other
                .new_dataset::<i32>()
                .shape([4])
                .virtual_mapping(Selection::All, "main.h5", "local", [4u64], Selection::All)
                .create("back")
                .unwrap(),
        );
        other.close().unwrap();
    }
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let local = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("local")
        .unwrap();
    local.write_raw(&seq(4, 10)).unwrap();
    let v = file
        .new_dataset::<i32>()
        .shape([4])
        .virtual_mapping(Selection::All, "other.h5", "back", [4u64], Selection::All)
        .create("v")
        .unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), seq(4, 10));
    local.write_slice(&[0], &[2], &[-1, -2]).unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), [-1, -2, 12, 13]);
    drop((local, v));
    file.close().unwrap();
    assert_closed_reads(&path, &[("v", vec![-1, -2, 12, 13])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_source_named_through_an_external_link_back_reads_the_session() {
    let dir = tmp_dir("vds_elink_back");
    {
        let other = H5File::create(dir.join("other.h5")).unwrap();
        other
            .create_external_link("lnk", "main.h5", "/local")
            .unwrap();
        other.close().unwrap();
    }
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let local = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("local")
        .unwrap();
    local.write_raw(&seq(4, 10)).unwrap();
    let v = file
        .new_dataset::<i32>()
        .shape([4])
        .virtual_mapping(Selection::All, "other.h5", "lnk", [4u64], Selection::All)
        .create("v")
        .unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), seq(4, 10));
    local.write_slice(&[0], &[2], &[-1, -2]).unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), [-1, -2, 12, 13]);
    drop((local, v));
    file.close().unwrap();
    assert_closed_reads(&path, &[("v", vec![-1, -2, 12, 13])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_unlimited_source_in_another_file_that_points_back_reads_the_session() {
    let dir = tmp_dir("vds_back_unlimited");
    let unlimited = || Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![u64::MAX],
            block: vec![1],
        }),
    };
    {
        let other = H5File::create(dir.join("other.h5")).unwrap();
        drop(
            other
                .new_dataset::<i32>()
                .shape([4])
                .max_shape(&[None])
                .fill_value(-1)
                .virtual_mapping(unlimited(), "main.h5", "local", [4u64], unlimited())
                .create("back")
                .unwrap(),
        );
        other.close().unwrap();
    }
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let local = file
        .new_dataset::<i32>()
        .shape([4])
        .max_shape(&[None])
        .chunk(&[2])
        .create("local")
        .unwrap();
    local.write_raw(&seq(4, 10)).unwrap();
    let v = file
        .new_dataset::<i32>()
        .shape([4])
        .virtual_mapping(Selection::All, "other.h5", "back", [4u64], Selection::All)
        .create("v")
        .unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), seq(4, 10));
    local.write_slice(&[0], &[2], &[-3, -4]).unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), [-3, -4, 12, 13]);
    drop((local, v));
    file.close().unwrap();
    assert_closed_reads(&path, &[("v", vec![-3, -4, 12, 13])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(unix)]
fn links_to_main(dir: &Path) -> Vec<String> {
    std::os::unix::fs::symlink("main.h5", dir.join("alias.h5")).unwrap();
    std::fs::hard_link(dir.join("main.h5"), dir.join("hard.h5")).unwrap();
    vec!["alias.h5".to_string(), "hard.h5".to_string()]
}

#[cfg(not(unix))]
fn links_to_main(_: &Path) -> Vec<String> {
    Vec::new()
}

#[test]
fn virtual_sources_naming_this_file_read_the_session() {
    let dir = tmp_dir("vds_self");
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    let local = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("local")
        .unwrap();
    local.write_raw(&seq(4, 0)).unwrap();
    let names: Vec<String> = ["main.h5".to_string(), path.display().to_string()]
        .into_iter()
        .chain(links_to_main(&dir))
        .collect();
    let mut builder = file.new_dataset::<i32>().shape([(4 * names.len()) as u64]);
    for (i, name) in names.iter().enumerate() {
        builder = builder.virtual_mapping(block(4 * i, 4), name, "local", [4u64], Selection::All);
    }
    let vds = builder.create("v").unwrap();

    local.write_slice(&[1], &[2], &[-1, -2]).unwrap();
    let want: Vec<i32> = names.iter().flat_map(|_| [0, -1, -2, 3]).collect();
    assert_eq!(vds.read_raw::<i32>().unwrap(), want);

    drop((local, vds));
    file.close().unwrap();
    assert_closed_reads(&path, &[("v", want)]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn strings_and_attributes_read_back_in_the_session() {
    let dir = tmp_dir("strings");
    let path = dir.join("f.h5");
    {
        let file = H5File::create(&path).unwrap();
        let ds = file
            .write_vlen_strings("names", &["a", "bb", "ccc"])
            .unwrap();
        assert_eq!(ds.read_vlen_strings().unwrap(), ["a", "bb", "ccc"]);
        assert_eq!(ds.read_strings().unwrap(), ["a", "bb", "ccc"]);

        ds.new_attr::<VarLenUnicode>()
            .shape(())
            .create("note")
            .unwrap()
            .write_string("first")
            .unwrap();
        ds.new_attr::<f64>()
            .shape(())
            .create("scale")
            .unwrap()
            .write_numeric(&2.5)
            .unwrap();
        assert_eq!(ds.attr("note").unwrap().read_string().unwrap(), "first");
        assert_eq!(
            ds.attr("scale").unwrap().read_numeric::<f64>().unwrap(),
            2.5
        );
        let mut names = ds.attr_names().unwrap();
        names.sort();
        assert_eq!(names, ["note", "scale"]);
        file.close().unwrap();
    }

    let file = H5File::open_rw(&path).unwrap();
    let ds = file.dataset("names").unwrap();
    assert_eq!(ds.attr("note").unwrap().read_string().unwrap(), "first");
    ds.new_attr::<VarLenUnicode>()
        .shape(())
        .create("later")
        .unwrap()
        .write_string("second")
        .unwrap();
    assert_eq!(ds.attr("later").unwrap().read_string().unwrap(), "second");
    assert_eq!(ds.read_vlen_strings().unwrap(), ["a", "bb", "ccc"]);
    drop(ds);
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("names").unwrap();
    assert_eq!(ds.attr("later").unwrap().read_string().unwrap(), "second");
    drop((ds, file));
    std::fs::remove_dir_all(&dir).ok();
}

/// A reference value is readable once its target's header is in the file,
/// whether the value is an attribute, a dataset element or a heap object; one
/// naming an object this session created refuses until close.
#[test]
fn references_resolve_only_once_their_addresses_are_on_disk() {
    let dir = tmp_dir("refs");
    let path = dir.join("f.h5");
    {
        let file = H5File::create(&path).unwrap();
        let target = file
            .new_dataset::<i32>()
            .shape([2])
            .create("target")
            .unwrap();
        let refs = file
            .new_dataset::<u64>()
            .object_references()
            .shape([1])
            .create("refs")
            .unwrap();
        refs.write_object_references(&["/target"]).unwrap();
        assert!(refs.read_references().is_err());
        target
            .new_attr::<u64>()
            .shape(())
            .create("self")
            .unwrap()
            .write_object_references(&["/target"])
            .unwrap();
        assert!(target
            .attr("self")
            .and_then(|a| a.read_references())
            .is_err());
        file.close().unwrap();
    }

    let file = H5File::open_rw(&path).unwrap();
    let refs = file.dataset("refs").unwrap();
    let target = file.dataset("target").unwrap();
    assert_eq!(refs.read_references().unwrap()[0].path(), Some("/target"));
    assert_eq!(
        target.attr("self").unwrap().read_references().unwrap()[0].path(),
        Some("/target")
    );

    let fresh = file
        .new_dataset::<i32>()
        .shape([2])
        .create("fresh")
        .unwrap();
    let on_disk = file
        .new_dataset::<i32>()
        .shape([1])
        .create("holder")
        .unwrap();
    on_disk
        .new_attr::<u64>()
        .shape(())
        .create("old")
        .unwrap()
        .write_object_references(&["/target"])
        .unwrap();
    on_disk
        .new_attr::<u64>()
        .shape(())
        .create("new")
        .unwrap()
        .write_object_references(&["/fresh"])
        .unwrap();
    assert_eq!(
        on_disk.attr("old").unwrap().read_references().unwrap()[0].path(),
        Some("/target")
    );
    assert!(on_disk
        .attr("new")
        .and_then(|a| a.read_references())
        .is_err());
    let refs2 = file
        .new_dataset::<u64>()
        .object_references()
        .shape([1])
        .create("refs2")
        .unwrap();
    refs2.write_object_references(&["/target"]).unwrap();
    assert_eq!(refs2.read_references().unwrap()[0].path(), Some("/target"));
    assert_eq!(refs.read_references().unwrap()[0].path(), Some("/target"));
    let mixed = file
        .new_dataset::<u64>()
        .object_references()
        .shape([2])
        .create("mixed")
        .unwrap();
    mixed
        .write_object_references(&["/target", "/fresh"])
        .unwrap();
    assert!(mixed.read_references().is_err());
    // The raw element is the address the reference resolves through, so a
    // read of the bytes sees what the resolved read saw, by any selection.
    let addr = refs.read_raw::<u64>().unwrap();
    assert_ne!(addr, [0]);
    assert_eq!(refs2.read_raw::<u64>().unwrap(), addr);
    assert_eq!(refs2.read_raw_bytes().unwrap(), addr[0].to_le_bytes());
    let three = file
        .new_dataset::<u64>()
        .object_references()
        .shape([3])
        .create("three")
        .unwrap();
    three
        .write_object_references(&["/target", "/target", "/target"])
        .unwrap();
    assert_eq!(three.read_slice::<u64>(&[1], &[2]).unwrap(), [addr[0]; 2]);
    assert_eq!(three.read_points::<u64>(&[vec![2]]).unwrap(), addr);
    assert!(mixed.read_raw::<u64>().is_err());
    #[cfg(feature = "mmap")]
    assert!(three.read_mapped::<u64>().is_err());
    let region = |name: &str, target: &str| {
        let ds = file
            .new_dataset::<u64>()
            .region_references()
            .shape([1])
            .create(name)
            .unwrap();
        ds.write_region_references(&[(target, Selection::All)])
            .unwrap();
        ds
    };
    let old_region = region("old_region", "/target");
    let new_region = region("new_region", "/fresh");
    assert_eq!(
        old_region.read_references().unwrap()[0].path(),
        Some("/target")
    );
    assert!(new_region.read_references().is_err());

    drop((refs, target, fresh, on_disk, refs2, mixed, three));
    drop((old_region, new_region));
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("holder")
            .unwrap()
            .attr("new")
            .unwrap()
            .read_references()
            .unwrap()[0]
            .path(),
        Some("/fresh")
    );
    let paths = |name: &str| -> Vec<Option<String>> {
        file.dataset(name)
            .unwrap()
            .read_references()
            .unwrap()
            .iter()
            .map(|r| r.path().map(str::to_string))
            .collect()
    };
    assert_eq!(paths("refs2"), [Some("/target".to_string())]);
    assert_eq!(
        paths("mixed"),
        [Some("/target".to_string()), Some("/fresh".to_string())]
    );
    assert_eq!(paths("new_region"), [Some("/fresh".to_string())]);
    drop(file);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn references_to_a_named_datatype_resolve_in_the_session() {
    let dir = tmp_dir("named_type_refs");
    let path = dir.join("f.h5");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/named_type_refs.h5"),
        &path,
    )
    .unwrap();
    let paths = |refs: Vec<rust_hdf5::Reference>| {
        refs.iter()
            .map(|r| r.path().map(str::to_string))
            .collect::<Vec<_>>()
    };
    let want = vec![
        Some("/t".to_string()),
        Some("/data".to_string()),
        Some("/".to_string()),
    ];

    let file = H5File::open_rw(&path).unwrap();
    let attr = file.dataset("data").unwrap().attr("refs").unwrap();
    assert_eq!(paths(attr.read_references().unwrap()), want);
    assert_eq!(
        paths(file.dataset("refs").unwrap().read_references().unwrap()),
        want[..1]
    );
    drop(attr);
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    let attr = file.dataset("data").unwrap().attr("refs").unwrap();
    assert_eq!(paths(attr.read_references().unwrap()), want);
    drop((attr, file));
    std::fs::remove_dir_all(&dir).ok();
}

/// Close keeps an untouched dataset's header, so the session reports the
/// storage that header names; one this session changed is laid out anew.
#[test]
fn attribute_storage_is_what_close_will_write() {
    use rust_hdf5::AttributeStorage;
    let dir = tmp_dir("dense_attrs_kept");
    let path = dir.join("f.h5");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dense_attrs_kept.h5"),
        &path,
    )
    .unwrap();
    let closed = |path: &Path| {
        H5File::open(path)
            .unwrap()
            .dataset("data")
            .unwrap()
            .attr_storage()
            .unwrap()
    };

    let file = H5File::open_rw(&path).unwrap();
    let ds = file.dataset("data").unwrap();
    assert_eq!(ds.attr_storage().unwrap(), AttributeStorage::Dense);
    assert_eq!(ds.attr_names().unwrap().len(), 7);
    assert_eq!(ds.attr("a6").unwrap().read_numeric::<i32>().unwrap(), 6);
    drop(ds);
    file.close().unwrap();
    assert_eq!(closed(&path), AttributeStorage::Dense);

    let file = H5File::open_rw(&path).unwrap();
    let ds = file.dataset("data").unwrap();
    ds.new_attr::<i32>()
        .shape(())
        .create("a7")
        .unwrap()
        .write_numeric(&7)
        .unwrap();
    let live = ds.attr_storage().unwrap();
    drop(ds);
    file.close().unwrap();
    assert_eq!(live, closed(&path));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn attribute_order_is_what_close_will_write() {
    for track in [false, true] {
        let dir = tmp_dir(&format!("attr_order_{track}"));
        let path = dir.join("f.h5");
        let file = H5File::create(&path).unwrap();
        file.set_track_order(track).unwrap();
        let ds = file.new_dataset::<i32>().shape([2]).create("d").unwrap();
        for name in ["b", "c", "a"] {
            ds.new_attr::<i32>()
                .shape(())
                .create(name)
                .unwrap()
                .write_numeric(&1)
                .unwrap();
        }
        let live = ds.attr_names().unwrap();
        drop(ds);
        file.close().unwrap();
        let closed = H5File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .attr_names()
            .unwrap();
        assert_eq!(live, closed, "track_order {track}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn group_snapshot(group: &rust_hdf5::H5Group) -> String {
    let names = group.attr_names().unwrap();
    let values: Vec<String> = names
        .iter()
        .map(|n| {
            let attr = group.attr(n).unwrap();
            match attr.read_string() {
                Ok(s) => format!("{n}={s:?}"),
                Err(_) => format!("{n}={:?}", attr.read_raw().unwrap()),
            }
        })
        .collect();
    format!(
        "{} {names:?} {:?} {:?} {} {:?} {:?} {values:?}",
        group.name(),
        group.attr_creation_order().unwrap(),
        group.attr_storage().unwrap(),
        group.header_attr_count().unwrap(),
        group.link_creation_order().unwrap(),
        group.link_storage().unwrap(),
    )
}

fn object_snapshots(file: &H5File, groups: &[&str], types: &[&str]) -> Vec<String> {
    let root = file.root_group();
    let mut out = vec![
        group_snapshot(&root),
        format!("{:?}", file.attr_names().unwrap()),
    ];
    for name in groups {
        out.push(group_snapshot(&root.group(name).unwrap()));
    }
    for name in types {
        let t = file.named_datatype(name).unwrap();
        out.push(format!(
            "{name} {:?} {:?} {}",
            t.datatype().unwrap(),
            t.attr_names().unwrap(),
            t.header_attr_count().unwrap()
        ));
    }
    out
}

#[test]
fn group_and_named_type_reads_are_what_close_will_write() {
    use rust_hdf5::{DatatypeMessage, LibverBound, LinkStorage};
    let groups = ["g", "g/sub", "o"];
    let types = ["t", "g/u"];
    for (tag, libver) in [("default", None), ("earliest", Some(LibverBound::Earliest))] {
        let dir = tmp_dir(&format!("group_reads_{tag}"));
        let path = dir.join("f.h5");
        let mut options = H5File::options();
        if let Some(libver) = libver {
            options = options.libver(libver);
        }
        let file = options.create(&path).unwrap();
        file.set_attr_string("title", "run").unwrap();
        file.set_attr_numeric("n", &3i32).unwrap();
        let g = file.create_group("g").unwrap();
        for i in 0..10 {
            g.set_attr_numeric(&format!("a{i}"), &i).unwrap();
            g.create_group(&format!("c{i}")).unwrap();
        }
        g.set_attr_string("NX_class", "NXentry").unwrap();
        g.create_group("sub")
            .unwrap()
            .set_attr_numeric("x", &1.5f64)
            .unwrap();
        g.commit_datatype("u", DatatypeMessage::f64_type()).unwrap();
        file.commit_datatype("t", DatatypeMessage::i32_type())
            .unwrap();
        if libver.is_none() {
            file.set_track_order(true).unwrap();
        }
        let o = file.create_group("o").unwrap();
        o.set_attr_numeric("b", &2i32).unwrap();
        o.set_attr_numeric("a", &1i32).unwrap();
        o.create_group("z").unwrap();
        drop((g, o));

        let live = object_snapshots(&file, &groups, &types);
        let g = file.root_group().group("g").unwrap();
        let expected = match libver {
            None => LinkStorage::Dense,
            Some(_) => LinkStorage::SymbolTable,
        };
        assert_eq!(g.link_storage().unwrap(), expected, "{tag}");
        drop(g);
        file.close().unwrap();
        let closed = object_snapshots(&H5File::open(&path).unwrap(), &groups, &types);
        assert_eq!(live, closed, "{tag}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn a_reopened_file_reads_its_groups_and_named_types_in_the_session() {
    use rust_hdf5::DatatypeMessage;
    let dir = tmp_dir("reopened_objects");
    let path = dir.join("f.h5");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/named_type_refs.h5"),
        &path,
    )
    .unwrap();
    let file = H5File::open_rw(&path).unwrap();
    assert!(matches!(
        file.named_datatype("t").unwrap().datatype().unwrap(),
        DatatypeMessage::FixedPoint { size: 4, .. }
    ));
    file.set_attr_string("note", "reopened").unwrap();
    file.commit_datatype("u", DatatypeMessage::f32_type())
        .unwrap();
    assert!(file.named_datatype("missing").is_err());
    let live = object_snapshots(&file, &[], &["t", "u"]);
    file.close().unwrap();
    let closed = object_snapshots(&H5File::open(&path).unwrap(), &[], &["t", "u"]);
    assert_eq!(live, closed);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_reopened_null_dataset_is_null() {
    let dir = tmp_dir("null");
    let path = dir.join("f.h5");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>().null().create("n").unwrap();
        file.close().unwrap();
    }
    let file = H5File::open_rw(&path).unwrap();
    let ds = file.dataset("n").unwrap();
    assert!(ds.is_null());
    assert_eq!(ds.total_elements().unwrap(), 0);
    drop((ds, file));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn every_handle_reports_the_current_shape() {
    let dir = tmp_dir("shape");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let grown = file
        .new_dataset::<i32>()
        .shape([0, 3])
        .chunk(&[2, 3])
        .max_shape(&[None, None])
        .create("grown")
        .unwrap();
    let other = file.dataset("grown").unwrap();
    grown.append(&seq(9, 0)).unwrap();
    for ds in [&grown, &other] {
        assert_eq!(ds.shape().unwrap(), [3, 3]);
        assert_eq!(ds.total_elements().unwrap(), 9);
    }
    other.extend(&[5, 3]).unwrap();
    for ds in [&grown, &other] {
        assert_eq!(ds.shape().unwrap(), [5, 3]);
        assert_eq!(ds.ndims().unwrap(), 2);
        assert_eq!(ds.total_elements().unwrap(), 15);
    }
    grown.write_raw(&seq(15, 0)).unwrap();
    drop((grown, other));
    file.close().unwrap();
    assert_eq!(
        H5File::open(&path)
            .unwrap()
            .dataset("grown")
            .unwrap()
            .shape()
            .unwrap(),
        [5, 3]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn each_read_sees_the_writes_before_it() {
    use rust_hdf5::DatatypeMessage;
    let dir = tmp_dir("between");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let packed = file.new_dataset::<i32>().shape([8]).chunk(&[4]);
    #[cfg(feature = "deflate")]
    let packed = packed.deflate(4);
    let packed = packed.create("packed").unwrap();
    let other = file
        .new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("other")
        .unwrap();
    let grow = file
        .new_dataset::<i32>()
        .shape([0])
        .chunk(&[1])
        .max_shape(&[None])
        .create("grow")
        .unwrap();
    packed.write_raw(&[0; 8]).unwrap();
    other.write_raw(&seq(4, 50)).unwrap();
    assert_eq!(packed.read_raw::<i32>().unwrap(), [0; 8]);
    assert_eq!(other.read_raw::<i32>().unwrap(), seq(4, 50));

    let noisy: Vec<i32> = (0..8i32).map(|i| i.wrapping_mul(-0x61c8_8647)).collect();
    packed.write_raw(&noisy).unwrap();
    assert_eq!(packed.read_raw::<i32>().unwrap(), noisy);
    assert_eq!(other.read_raw::<i32>().unwrap(), seq(4, 50));
    packed.write_slice(&[2], &[2], &[7, 7]).unwrap();
    let mut packed_now = noisy.clone();
    packed_now[2..4].copy_from_slice(&[7, 7]);
    assert_eq!(packed.read_raw::<i32>().unwrap(), packed_now);

    for n in 1..=40 {
        grow.append(&[n]).unwrap();
        assert_eq!(grow.read_raw::<i32>().unwrap(), seq(n as usize, 1));
    }
    grow.set_extent(&[3]).unwrap();
    assert_eq!(grow.read_raw::<i32>().unwrap(), [1, 2, 3]);
    grow.set_extent(&[5]).unwrap();
    assert_eq!(grow.read_raw::<i32>().unwrap(), [1, 2, 3, 0, 0]);

    let again = file.dataset("packed").unwrap();
    assert!(again.attr_names().unwrap().is_empty());
    packed
        .new_attr::<i32>()
        .shape(())
        .create("a")
        .unwrap()
        .write_numeric(&9)
        .unwrap();
    assert_eq!(again.attr_names().unwrap(), ["a"]);
    assert_eq!(again.attr("a").unwrap().read_numeric::<i32>().unwrap(), 9);

    assert!(file.dataset("alias").is_err());
    file.root_group().link("alias", "/packed").unwrap();
    assert_eq!(
        file.dataset("alias").unwrap().read_raw::<i32>().unwrap(),
        packed_now
    );

    file.delete_dataset("other").unwrap();
    assert!(other.read_raw::<i32>().is_err());
    file.new_dataset::<i32>()
        .shape([3])
        .create("other")
        .unwrap()
        .write_raw(&[-5, -6, -7])
        .unwrap();
    assert_eq!(
        file.dataset("other").unwrap().read_raw::<i32>().unwrap(),
        [-5, -6, -7]
    );
    assert!(other.read_raw::<i32>().is_err());

    let root = file.root_group();
    let g = root.create_group("g").unwrap();
    assert!(root.attr_names().unwrap().is_empty());
    assert!(g.attr_names().unwrap().is_empty());
    assert!(file.named_datatype("t").is_err());
    file.set_attr_numeric("n", &1i32).unwrap();
    g.set_attr_numeric("m", &2i32).unwrap();
    file.commit_datatype("t", DatatypeMessage::i32_type())
        .unwrap();
    assert_eq!(root.attr_names().unwrap(), ["n"]);
    assert_eq!(g.attr_names().unwrap(), ["m"]);
    assert!(file.named_datatype("t").is_ok());

    drop((packed, other, grow, again, root, g));
    file.close().unwrap();
    assert_closed_reads(
        &path,
        &[
            ("packed", packed_now.clone()),
            ("alias", packed_now),
            ("other", vec![-5, -6, -7]),
            ("grow", vec![1, 2, 3, 0, 0]),
        ],
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn reads_before_a_creation_policy_change_do_not_outlive_it() {
    use rust_hdf5::LibverBound;
    let groups = ["a", "b", "c"];
    let dir = tmp_dir("policy");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    file.create_group("a").unwrap().create_group("x").unwrap();
    object_snapshots(&file, &groups[..1], &[]);
    file.set_track_order(true).unwrap();
    let b = file.create_group("b").unwrap();
    for name in ["z", "y"] {
        b.create_group(name).unwrap();
    }
    object_snapshots(&file, &groups[..2], &[]);
    file.set_libver_bound(LibverBound::Earliest).unwrap();
    let c = file.create_group("c").unwrap();
    c.create_group("w").unwrap();
    let live = object_snapshots(&file, &groups, &[]);
    drop((b, c));
    file.close().unwrap();
    let closed = object_snapshots(&H5File::open(&path).unwrap(), &groups, &[]);
    assert_eq!(live, closed);
    std::fs::remove_dir_all(&dir).ok();
}

/// One thread appends while others read the same dataset and another one: a
/// read sees a whole number of appends, each in order, never a torn one.
#[cfg(feature = "threadsafe")]
#[test]
fn reads_alongside_appends_see_whole_appends() {
    const BATCH: usize = 64;
    const BATCHES: usize = 200;
    let dir = tmp_dir("concurrent");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    let grow = file
        .new_dataset::<i32>()
        .shape([0])
        .chunk(&[100])
        .max_shape(&[None])
        .create("grow")
        .unwrap();
    let fixed = file
        .new_dataset::<i32>()
        .shape([1000])
        .chunk(&[100])
        .create("fixed")
        .unwrap();
    fixed.write_raw(&seq(1000, 5000)).unwrap();

    std::thread::scope(|s| {
        s.spawn(|| {
            for b in 0..BATCHES {
                grow.append(&seq(BATCH, (b * BATCH) as i32)).unwrap();
            }
        });
        for _ in 0..4 {
            s.spawn(|| {
                let mut last = 0;
                while last < BATCH * BATCHES {
                    let got = grow.read_raw::<i32>().unwrap();
                    assert_eq!(got.len() % BATCH, 0, "torn append");
                    assert!(got.len() >= last, "extent went backwards");
                    assert!(got.iter().enumerate().all(|(i, &x)| x == i as i32));
                    last = got.len();
                    assert_eq!(fixed.read_raw::<i32>().unwrap(), seq(1000, 5000));
                }
            });
        }
    });

    drop((grow, fixed));
    file.close().unwrap();
    assert_closed_reads(&path, &[("grow", seq(BATCH * BATCHES, 0))]);
    std::fs::remove_dir_all(&dir).ok();
}

/// An open of a dataset by name joins the open a virtual dataset holds of it
/// as a source, so what that open resolves the virtual dataset sees.
///
/// Measured (both references), in a file open for writing with `v` over `m`
/// over the chunked `s`, each mapping unlimited: `v` reads 5 elements;
/// after `s` grows to 7, `v` still reports 5, `m` opened by name reports 7,
/// and `v` then reports 7, as does `v` reopened.
#[test]
fn an_open_by_name_joins_the_source_open_a_virtual_dataset_holds() {
    let dir = tmp_dir("vds_join_held");
    let path = dir.join("main.h5");
    let unlimited = || Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![rust_hdf5::format::selection::UNLIMITED],
            block: vec![1],
        }),
    };
    let file = H5File::create(&path).unwrap();
    let s = file
        .new_dataset::<i32>()
        .shape([5u64])
        .chunk(&[2])
        .max_shape(&[None])
        .create("s")
        .unwrap();
    s.write_raw(&seq(5, 0)).unwrap();
    for (name, source) in [("m", "s"), ("v", "m")] {
        drop(
            file.new_dataset::<i32>()
                .shape([5u64])
                .max_shape(&[None])
                .fill_value(-3i32)
                .virtual_mapping(unlimited(), ".", source, [5u64], unlimited())
                .create(name)
                .unwrap(),
        );
    }
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), seq(5, 0));
    s.set_extent(&[7]).unwrap();
    s.write_slice(&[5], &[2], &[5, 6]).unwrap();
    assert_eq!(v.shape().unwrap(), [5], "`v` after `s` grows");
    let m = file.dataset("m").unwrap();
    assert_eq!(m.shape().unwrap(), [7], "`m` by name");
    assert_eq!(v.shape().unwrap(), [7], "`v` after `m` by name");
    drop((v, m, s));
    assert_eq!(
        file.dataset("v").unwrap().shape().unwrap(),
        [7],
        "`v` reopened"
    );
    file.close().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}
