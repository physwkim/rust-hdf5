//! Creation-order counters at the attribute bound, 65535
//! (`H5O_MAX_CRT_ORDER_IDX`): `H5O__attr_create` refuses an attribute once
//! its object's counter stands there and leaves the object as it was, while
//! a link's creation order is 64 bits wide and goes past it. Each line of
//! `fixtures/creation_index_bound.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixture from `fixtures/gen_creation_index_bound.py`.

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/creation_index_bound.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// Whether `py` is here to run its libhdf5 check; stderr says when it is not.
fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

fn work_copy(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_creation_index_bound_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

#[test]
fn a_create_at_the_attribute_bound_is_refused_and_a_link_passes_it() {
    let path = work_copy("ops");
    let plan = std::fs::read_to_string("tests/fixtures/creation_index_bound.txt").unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let mut wrong = Vec::new();
    for line in plan.lines().filter(|l| !l.starts_with("names ")) {
        let f: Vec<&str> = line.split(' ').collect();
        let g = file.root_group().group(f[1]).unwrap();
        let got = match f[0] {
            "attr" => g.set_attr_numeric(f[2], &3i32),
            "write" => g.set_attr_numeric(f[2], &4i32),
            _ => g.create_soft_link(f[2], "/x"),
        };
        if got.is_ok() != (f[3] != "ERR") {
            wrong.push(format!("{line}: {got:?}"));
        }
    }
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    for line in plan.lines().filter(|l| l.starts_with("names ")) {
        let f: Vec<&str> = line.split(' ').collect();
        let g = file.root_group().group(f[1]).unwrap();
        let attrs: Vec<String> = g
            .attr_names()
            .unwrap()
            .iter()
            .map(|n| format!("{n}={}", g.attr(n).unwrap().read_numeric::<i32>().unwrap()))
            .collect();
        let links = g.link_names().unwrap();
        let join = |v: &[String]| {
            if v.is_empty() {
                "-".to_string()
            } else {
                v.join(",")
            }
        };
        let got = format!("names {} {} {}", f[1], join(&attrs), join(&links));
        if got != line {
            wrong.push(format!("{line}: {got}"));
        }
    }
    drop(file);
    std::fs::remove_file(&path).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A refused create leaves the file byte for byte as a session that tried
/// nothing leaves it, whether its value is stored inline or in the global
/// heap.
#[test]
fn a_refused_attribute_create_leaves_nothing_behind() {
    let untouched = work_copy("untouched");
    H5File::open_rw(&untouched).unwrap().close().unwrap();
    let refused = work_copy("refused");
    let file = H5File::open_rw(&refused).unwrap();
    for group in ["full", "gone", "gap", "dense", "eight", "seven"] {
        let g = file.root_group().group(group).unwrap();
        assert!(g.set_attr_numeric("c", &3i32).is_err(), "{group}");
        assert!(g.set_attr_string("c", "v").is_err(), "{group}");
        assert!(
            g.set_attr_string_array("c", &["v", "w"]).is_err(),
            "{group}"
        );
    }
    file.close().unwrap();
    let (a, b) = (
        std::fs::read(&untouched).unwrap(),
        std::fs::read(&refused).unwrap(),
    );
    std::fs::remove_file(&untouched).ok();
    std::fs::remove_file(&refused).ok();
    assert!(a == b, "the refused creates changed the file");
}

// Deliberately not libhdf5's result: H5O__attr_create moves a full compact
// set to dense storage (H5Oattribute.c:259-277 at eeba6ab8) before it
// refuses at the bound (:290), so the set it leaves holds no attributes and
// the dense blocks are orphaned. The refusal here keeps the set.
#[test]
fn a_create_refused_on_a_full_compact_set_keeps_every_attribute() {
    let path = work_copy("full_compact");
    let file = H5File::open_rw(&path).unwrap();
    for group in ["eight", "seven"] {
        let g = file.root_group().group(group).unwrap();
        assert!(g.set_attr_numeric("z", &9i32).is_err(), "{group}");
        assert!(g.set_attr_string("z", "v").is_err(), "{group}");
    }
    file.close().unwrap();
    let script = "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   for n in ('eight', 'seven'):\n\
         \x20       g = f[n]\n\
         \x20       print(n, ','.join(f'{a}={h5py.h5a.get_info(g.id, a.encode()).corder}'\n\
         \x20                         for a in g.attrs))\n";
    let want = |n: usize| {
        (0..n)
            .map(|i| format!("a{i}={i}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let want = format!("eight {}\nseven {}", want(8), want(7));
    for py in PYTHONS.iter().filter(|py| present(py)) {
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), want, "{py}");
    }
    std::fs::remove_file(&path).ok();
}

/// Two creates racing for the last index on "edge": one lands, and the
/// file the other's refusal leaves is the one it leaves when the two run
/// one after the other, so the loser allocated nothing for its value.
#[cfg(feature = "threadsafe")]
#[test]
fn a_create_refused_in_a_race_for_the_last_index_leaves_nothing_behind() {
    use std::collections::HashMap;

    type Create = fn(&rust_hdf5::H5Group, &str) -> rust_hdf5::Result<()>;
    let string: Create = |g, n| g.set_attr_string(n, "a value held in the global heap");
    let numeric: Create = |g, n| g.set_attr_numeric(n, &7i32);
    for (pair, creates) in [("strings", [string, string]), ("mixed", [string, numeric])] {
        let names = ["x", "y"];
        let mut sequential = HashMap::new();
        for (first, second) in [(0, 1), (1, 0)] {
            let path = work_copy(&format!("race_{pair}_{first}"));
            let file = H5File::open_rw(&path).unwrap();
            let g = file.root_group().group("edge").unwrap();
            creates[first](&g, names[first]).unwrap();
            assert!(creates[second](&g, names[second]).is_err());
            drop(g);
            file.close().unwrap();
            sequential.insert(names[first], std::fs::read(&path).unwrap());
            std::fs::remove_file(&path).unwrap();
        }
        for round in 0..100 {
            let path = work_copy(&format!("race_{pair}"));
            let file = H5File::open_rw(&path).unwrap();
            let barrier = std::sync::Barrier::new(2);
            let landed: Vec<&str> = std::thread::scope(|s| {
                let racers: Vec<_> = (0..2)
                    .map(|i| {
                        let (file, barrier) = (&file, &barrier);
                        s.spawn(move || {
                            let g = file.root_group().group("edge").unwrap();
                            barrier.wait();
                            creates[i](&g, names[i]).is_ok().then_some(names[i])
                        })
                    })
                    .collect();
                racers
                    .into_iter()
                    .filter_map(|r| r.join().unwrap())
                    .collect()
            });
            file.close().unwrap();
            assert_eq!(landed.len(), 1, "{pair} round {round}: {landed:?}");
            assert!(
                std::fs::read(&path).unwrap() == sequential[landed[0]],
                "{pair} round {round}: '{}' landed, and the refused create left bytes behind",
                landed[0]
            );
            std::fs::remove_file(&path).unwrap();
        }
    }
}
