//! A read of part of a virtual dataset reads only what lands in that part:
//! a mapping the read misses is passed over without its source being opened
//! (`H5D__virtual_pre_io`, H5Dvirtual.c), and every region reads the same
//! elements the whole dataset holds there.

use std::path::PathBuf;

use rust_hdf5::{H5File, Hyperslab, HyperslabBlock, RegularHyperslab, Selection};

fn tmp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_vds_selective_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn regular(start: &[u64], stride: &[u64], count: &[u64], block: &[u64]) -> Selection {
    Selection::Hyperslab {
        rank: start.len(),
        form: Hyperslab::Regular(RegularHyperslab {
            start: start.to_vec(),
            stride: stride.to_vec(),
            count: count.to_vec(),
            block: block.to_vec(),
        }),
    }
}

fn boxed(start: &[u64], count: &[u64]) -> Selection {
    regular(start, &vec![1; start.len()], &vec![1; start.len()], count)
}

/// An irregular hyperslab of the inclusive `(start, end)` blocks.
fn blocks(list: &[(&[u64], &[u64])]) -> Selection {
    Selection::Hyperslab {
        rank: list[0].0.len(),
        form: Hyperslab::Blocks(
            list.iter()
                .map(|(start, end)| HyperslabBlock {
                    start: start.to_vec(),
                    end: end.to_vec(),
                })
                .collect(),
        ),
    }
}

fn seq(n: usize, base: i32) -> Vec<i32> {
    (0..n as i32).map(|i| base + i).collect()
}

/// The `[r0, r0 + nr) x [c0, c0 + nc)` region of a row-major image with
/// `cols` columns.
fn region(
    image: &[i32],
    cols: usize,
    (r0, c0): (usize, usize),
    (nr, nc): (usize, usize),
) -> Vec<i32> {
    (r0..r0 + nr)
        .flat_map(|r| image[r * cols + c0..r * cols + c0 + nc].to_vec())
        .collect()
}

/// Read every rectangular region of the 2-D `ds` and compare it with the
/// same region of `image`.
fn every_region_matches(ds: &rust_hdf5::H5Dataset, image: &[i32]) {
    let shape = ds.shape().unwrap();
    let (rows, cols) = (shape[0] as usize, shape[1] as usize);
    for r0 in 0..rows {
        for c0 in 0..cols {
            for nr in 1..=rows - r0 {
                for nc in 1..=cols - c0 {
                    assert_eq!(
                        ds.read_slice::<i32>(&[r0 as u64, c0 as u64], &[nr as u64, nc as u64])
                            .unwrap(),
                        region(image, cols, (r0, c0), (nr, nc)),
                        "region at ({r0}, {c0}) of ({nr}, {nc})"
                    );
                }
            }
        }
    }
}

/// libhdf5 refuses a read that reaches the string source (no `H5T_conv`
/// path from a string to an integer) and serves one that misses it, which
/// never opens that source.
#[test]
fn a_read_that_misses_a_mapping_never_opens_its_source() {
    let dir = tmp_dir("miss");
    let path = dir.join("main.h5");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([8])
            .create("good")
            .unwrap()
            .write_raw(&seq(8, 100))
            .unwrap();
        file.write_vlen_strings("names", &["a", "bb", "ccc", "dddd"])
            .unwrap();
        file.new_dataset::<i32>()
            .shape([12])
            .fill_value(-1)
            .virtual_mapping(boxed(&[0], &[8]), ".", "good", [8u64], Selection::All)
            .virtual_mapping(boxed(&[8], &[4]), ".", "names", [4u64], Selection::All)
            .create("v")
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_slice::<i32>(&[0], &[8]).unwrap(), seq(8, 100));
    assert_eq!(v.read_slice::<i32>(&[3], &[2]).unwrap(), [103, 104]);
    assert_eq!(
        v.read_points::<i32>(&[vec![7], vec![2]]).unwrap(),
        [107, 102]
    );
    assert_eq!(
        v.read_hyperslab::<i32>(&[1], &[3], &[3], &[1]).unwrap(),
        [101, 104, 107]
    );
    for refused in [
        v.read_slice::<i32>(&[6], &[4]).unwrap_err(),
        v.read_points::<i32>(&[vec![1], vec![9]]).unwrap_err(),
        v.read_raw::<i32>().unwrap_err(),
    ] {
        assert!(refused.to_string().contains("conversion"), "{refused}");
    }
    drop((v, file));
    std::fs::remove_dir_all(&dir).ok();
}

/// Mappings of every shape — a 1-D source filling a 2-D block, a strided
/// source, a strided virtual selection, a nested virtual source in another
/// file, irregular block lists — some overlapping, where the later mapping
/// wins, and some cells mapped by none.
#[test]
fn every_region_of_a_mixed_virtual_dataset_reads_what_the_whole_holds() {
    let dir = tmp_dir("mixed");
    let path = dir.join("main.h5");
    let flat = seq(8, 10);
    let flat2 = seq(8, 2000);
    let grid = |r: usize, c: usize| 1000 + 10 * r as i32 + c as i32;
    {
        let src = H5File::create(dir.join("src.h5")).unwrap();
        src.new_dataset::<i32>()
            .shape([8])
            .create("flat")
            .unwrap()
            .write_raw(&flat)
            .unwrap();
        let grid_image: Vec<i32> = (0..4)
            .flat_map(|r| (0..6).map(move |c| grid(r, c)))
            .collect();
        src.new_dataset::<i32>()
            .shape([4, 6])
            .chunk(&[3, 4])
            .create("grid")
            .unwrap()
            .write_raw(&grid_image)
            .unwrap();
        src.close().unwrap();

        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([8])
            .create("flat2")
            .unwrap()
            .write_raw(&flat2)
            .unwrap();
        file.new_dataset::<i32>()
            .shape([2, 6])
            .virtual_mapping(
                Selection::All,
                "src.h5",
                "grid",
                [4u64, 6],
                boxed(&[2, 0], &[2, 6]),
            )
            .create("inner")
            .unwrap();
        file.new_dataset::<i32>()
            .shape([6, 8])
            .fill_value(-1)
            .virtual_mapping(
                boxed(&[0, 0], &[2, 4]),
                "src.h5",
                "flat",
                [8u64],
                Selection::All,
            )
            .virtual_mapping(
                boxed(&[0, 4], &[2, 3]),
                "src.h5",
                "grid",
                [4u64, 6],
                regular(&[0, 1], &[2, 2], &[2, 3], &[1, 1]),
            )
            .virtual_mapping(
                regular(&[2, 0], &[1, 2], &[2, 4], &[1, 1]),
                ".",
                "flat2",
                [8u64],
                Selection::All,
            )
            .virtual_mapping(
                boxed(&[3, 1], &[2, 6]),
                ".",
                "inner",
                [2u64, 6],
                Selection::All,
            )
            .virtual_mapping(
                blocks(&[(&[0, 0], &[0, 0]), (&[4, 0], &[5, 0]), (&[5, 7], &[5, 7])]),
                "src.h5",
                "flat",
                [8u64],
                blocks(&[(&[1], &[1]), (&[5], &[7])]),
            )
            .create("v")
            .unwrap();
        file.close().unwrap();
    }

    let mut want = vec![-1i32; 48];
    let mut put = |r: usize, c: usize, v: i32| want[r * 8 + c] = v;
    for (i, &v) in flat.iter().enumerate() {
        put(i / 4, i % 4, v);
    }
    for (i, (r, c)) in [(0, 1), (0, 3), (0, 5), (2, 1), (2, 3), (2, 5)]
        .into_iter()
        .enumerate()
    {
        put(i / 3, 4 + i % 3, grid(r, c));
    }
    for (i, &v) in flat2.iter().enumerate() {
        put(2 + i / 4, 2 * (i % 4), v);
    }
    for r in 0..2 {
        for c in 0..6 {
            put(3 + r, 1 + c, grid(2 + r, c));
        }
    }
    for ((r, c), i) in [((0, 0), 1), ((4, 0), 5), ((5, 0), 6), ((5, 7), 7)] {
        put(r, c, flat[i]);
    }

    let file = H5File::open(&path).unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), want);
    every_region_matches(&v, &want);

    let picked = |rows: &[usize], cols: &[usize]| -> Vec<i32> {
        rows.iter()
            .flat_map(|&r| cols.iter().map(move |&c| (r, c)))
            .map(|(r, c)| want[r * 8 + c])
            .collect()
    };
    assert_eq!(
        v.read_hyperslab::<i32>(&[0, 1], &[2, 3], &[3, 2], &[1, 2])
            .unwrap(),
        picked(&[0, 2, 4], &[1, 2, 4, 5])
    );
    assert_eq!(
        v.read_hyperslab::<i32>(&[1, 0], &[3, 4], &[2, 2], &[2, 3])
            .unwrap(),
        picked(&[1, 2, 4, 5], &[0, 1, 2, 4, 5, 6])
    );
    let all: Vec<Vec<u64>> = (0..48).rev().map(|e| vec![e / 8, e % 8]).collect();
    let mut backwards = want.clone();
    backwards.reverse();
    assert_eq!(v.read_points::<i32>(&all).unwrap(), backwards);
    drop((v, file));
    std::fs::remove_dir_all(&dir).ok();
}

/// Mapping `k` of 60 covers `[59 - k, 79 - k)`. libhdf5 leaves overlapping
/// mappings undefined (H5Dvirtual.c); 1.14.6 lets the later listed one hold
/// the element, as this crate does, while 2.0.0 at 50 mappings or more
/// follows its mapping tree and reads 77 of these 79 elements from another.
#[test]
fn where_many_mappings_overlap_the_last_listed_holds_the_element() {
    const N: u64 = 60;
    const LEN: u64 = 20;
    let dir = tmp_dir("overlap");
    let path = dir.join("main.h5");
    let value = |k: u64, j: u64| (1000 * k + j) as i32;
    {
        let file = H5File::create(&path).unwrap();
        let mut builder = file
            .new_dataset::<i32>()
            .shape([N - 1 + LEN])
            .fill_value(-1);
        for k in 0..N {
            let data: Vec<i32> = (0..LEN).map(|j| value(k, j)).collect();
            file.new_dataset::<i32>()
                .shape([LEN])
                .create(&format!("s{k}"))
                .unwrap()
                .write_raw(&data)
                .unwrap();
            builder = builder.virtual_mapping(
                boxed(&[N - 1 - k], &[LEN]),
                ".",
                &format!("s{k}"),
                [LEN],
                Selection::All,
            );
        }
        builder.create("v").unwrap();
        file.close().unwrap();
    }
    let want: Vec<i32> = (0..N - 1 + LEN)
        .map(|c| {
            let k = (N - 1).min(N - 1 + LEN - 1 - c);
            value(k, c + k + 1 - N)
        })
        .collect();
    let file = H5File::open(&path).unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), want);
    for start in 0..want.len() {
        for count in 1..=want.len() - start {
            assert_eq!(
                v.read_slice::<i32>(&[start as u64], &[count as u64])
                    .unwrap(),
                want[start..start + count],
                "region at {start} of {count}"
            );
        }
    }
    drop((v, file));
    std::fs::remove_dir_all(&dir).ok();
}

/// An unlimited mapping and a printf one are read by region through the
/// concrete mappings their resolution makes them.
#[test]
fn regions_of_unlimited_and_printf_mappings_read_what_the_whole_holds() {
    let dir = tmp_dir("unlim");
    let path = dir.join("main.h5");
    let rows = regular(&[0, 0], &[1, 1], &[u64::MAX, 1], &[1, 2]);
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([3u64, 2])
            .max_shape(&[None, Some(2)])
            .chunk(&[1, 2])
            .create("grow")
            .unwrap()
            .write_raw(&seq(6, 500))
            .unwrap();
        for b in 0..4 {
            file.new_dataset::<i32>()
                .shape([2u64])
                .create(&format!("block{b}"))
                .unwrap()
                .write_raw(&seq(2, 100 * b))
                .unwrap();
        }
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7)
            .virtual_mapping(rows.clone(), ".", "grow", [3u64, 2], rows.clone())
            .create("u")
            .unwrap();
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7)
            .virtual_mapping(rows, ".", "block%b", [2u64], Selection::All)
            .create("p")
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let u = file.dataset("u").unwrap();
    assert_eq!(u.shape().unwrap(), [3, 2]);
    assert_eq!(u.read_raw::<i32>().unwrap(), seq(6, 500));
    every_region_matches(&u, &seq(6, 500));
    let p = file.dataset("p").unwrap();
    let blocks: Vec<i32> = (0..4).flat_map(|b| seq(2, 100 * b)).collect();
    assert_eq!(p.shape().unwrap(), [4, 2]);
    assert_eq!(p.read_raw::<i32>().unwrap(), blocks);
    every_region_matches(&p, &blocks);
    drop((u, p, file));
    std::fs::remove_dir_all(&dir).ok();
}
