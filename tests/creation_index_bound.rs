//! Creation-order counters at the attribute bound, 65535
//! (`H5O_MAX_CRT_ORDER_IDX`): `H5O__attr_create` refuses an attribute once
//! its object's counter stands there and leaves the object as it was, while
//! a link's creation order is 64 bits wide and goes past it. Each line of
//! `fixtures/creation_index_bound.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixture from `fixtures/gen_creation_index_bound.py`.

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/creation_index_bound.h5";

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
    for group in ["full", "gone", "gap", "dense"] {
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
