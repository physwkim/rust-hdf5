//! Threads racing from a fresh open under the `threadsafe` feature, each
//! asking in its own order for what a lazy reader loads only when asked:
//! lookups through nested groups, group hard links and soft links, listings,
//! the walk of the whole file and the search that names a reference's
//! target. Every answer must be the one a single thread gets from a fresh
//! open, error text included.

#![cfg(feature = "threadsafe")]

use rust_hdf5::H5File;

const THREADS: usize = 32;
const ROUNDS: usize = 150;
/// What races is a load no thread has done yet, so each round opens the file
/// afresh and each thread asks for a few things only.
const PER_THREAD: usize = 4;

const DATASETS: &[&str] = &[
    "g1/d0",
    "g1/d4",
    "g1/sub/deep/x",
    "alias/d3",
    "alias/sub/deep/x",
    "soft/deep/x",
    "dense/back/deep/x",
    "dense/n01",
    "dense/n39",
    "dense/n17",
    "dense/s04/v",
    "dense/s04/inner/w",
    "dense/soft2/w",
    "g1/dlink",
    "dense/dhard",
    "alias/dlink",
    "ext",
    "g1/nope",
    "dense/nope/x",
    "alias/nope",
    "soft/nope",
    "dense/s36/inner/w",
    "dense/back/nope",
];

const GROUPS: &[&str] = &[
    "",
    "g1",
    "alias",
    "g1/sub",
    "soft",
    "dense",
    "dense/back",
    "dense/s04",
    "dense/soft2",
    "alias/sub/deep",
    "dense/s20/inner",
    "nope",
];

const GROUP_OPS: usize = 7;

fn dataset_op(file: &H5File, path: &str) -> String {
    let ds = match file.dataset(path) {
        Ok(ds) => ds,
        Err(e) => return format!("ERR {e}"),
    };
    let leaf = path.rsplit('/').next().unwrap();
    let values = match leaf {
        "dlink" | "dhard" => format!("{:?}", ds.read_raw::<u8>()),
        _ if leaf.starts_with('x') => format!("{:?}", ds.read_raw::<f64>()),
        _ if leaf.starts_with('v') => format!("{:?}", ds.read_raw::<i16>()),
        _ if leaf.starts_with('w') => format!("{:?}", ds.read_raw::<i64>()),
        _ => format!("{:?}", ds.read_raw::<i32>()),
    };
    format!("{} {:?} {values}", ds.name(), ds.shape())
}

fn group_op(file: &H5File, path: &str, op: usize) -> String {
    let group = match path {
        "" => Ok(file.root_group()),
        _ => file.root_group().group(path),
    };
    let group = match group {
        Ok(group) => group,
        Err(e) => return format!("ERR {e}"),
    };
    match op {
        0 => format!("{} {:?}", group.name(), group.link_names()),
        1 => format!("{:?}", group.group_names()),
        2 => format!("{:?}", group.dataset_names()),
        3 => format!("{:?}", group.named_datatype_names()),
        4 => format!("{:?} {:?}", group.attr_names(), group.link_storage()),
        5 => format!("{:?}", group.link_creation_order()),
        _ => [
            "sub", "d0", "back", "soft2", "T2", "nope", "dhard", "s04", "x", "deep",
        ]
        .iter()
        .map(|name| format!("{name}={:?}", group.link_class(name)))
        .collect::<Vec<_>>()
        .join(";"),
    }
}

fn ops() -> usize {
    DATASETS.len() + GROUPS.len() * GROUP_OPS + 4
}

fn op(file: &H5File, i: usize) -> String {
    if let Some(path) = DATASETS.get(i) {
        return dataset_op(file, path);
    }
    let i = i - DATASETS.len();
    if i < GROUPS.len() * GROUP_OPS {
        return group_op(file, GROUPS[i / GROUP_OPS], i % GROUP_OPS);
    }
    match i - GROUPS.len() * GROUP_OPS {
        0 => format!("{:?}", file.dataset_names()),
        1 => format!("{:?}", file.named_datatype_names()),
        2 => format!("{:?}", file.named_datatype("dense/T2").map(|_| ())),
        _ => format!(
            "{:?}",
            file.dataset("refs").and_then(|d| d.read_references())
        ),
    }
}

/// Positions `0..n` in an order of `seed`'s own.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    for i in (1..n).rev() {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        order.swap(i, (x >> 33) as usize % (i + 1));
    }
    order
}

#[test]
fn threads_racing_from_a_fresh_open_answer_as_one_thread_does() {
    for libver in ["earliest", "latest"] {
        let path = format!("tests/fixtures/lazy_lookup_race_{libver}.h5");
        let alone: Vec<String> = {
            let file = H5File::open(&path).unwrap();
            (0..ops()).map(|i| op(&file, i)).collect()
        };
        for round in 0..ROUNDS {
            let file = H5File::open(&path).unwrap();
            let start = std::sync::Barrier::new(THREADS);
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    let (file, alone, start) = (&file, &alone, &start);
                    s.spawn(move || {
                        let order = shuffled(ops(), (round * THREADS + t) as u64);
                        start.wait();
                        for &i in &order[..PER_THREAD] {
                            assert_eq!(
                                op(file, i),
                                alone[i],
                                "{libver} round {round} thread {t} op {i}"
                            );
                        }
                    });
                }
            });
        }
    }
}
