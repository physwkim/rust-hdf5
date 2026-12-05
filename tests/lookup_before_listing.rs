//! A lookup searches its group's index for the one name it asks for, as
//! `H5G__obj_lookup` does, and gives the answer, error text included, that
//! it gives once the group has been listed: over the damaged indexes of the
//! fixtures whose libhdf5 answers the tests they are named after check.

use rust_hdf5::H5File;

/// What looking `name` up in `group` answers, as a link and as a dataset.
fn answers(file: &H5File, group: &str, name: &str) -> String {
    let class = file.root_group().group(group).map(|g| g.link_class(name));
    let open = file.dataset(&format!("{group}/{name}")).map(|_| ());
    format!("{class:?} {open:?}")
}

/// Each name of `group` in `path`, looked up first thing after an open,
/// answers as it does after the group is listed.
fn assert_same(path: &str, group: &str, names: impl IntoIterator<Item = String>) {
    let listed = H5File::open(path).unwrap();
    let _ = listed.root_group().group(group).unwrap().link_names();
    for name in names {
        let first = answers(&H5File::open(path).unwrap(), group, &name);
        assert_eq!(
            first,
            answers(&listed, group, &name),
            "{path} {group}/{name}"
        );
    }
}

fn numbered(prefix: &str, width: usize, count: usize) -> impl Iterator<Item = String> + '_ {
    (0..count).map(move |i| format!("{prefix}{i:0width$}"))
}

#[test]
fn a_symbol_table_lookup_answers_as_after_a_listing() {
    let keys = "tests/fixtures/btree_keys.h5";
    for (group, count, width) in [
        ("k", 24, 2),
        ("w", 24, 2),
        ("deep_k", 300, 3),
        ("deep_n", 300, 3),
    ] {
        assert_same(
            keys,
            group,
            numbered("n", width, count).chain(["zz".to_string()]),
        );
    }
}

#[test]
fn a_dense_lookup_answers_as_after_a_listing() {
    let heap = "tests/fixtures/dense_heap_block.h5";
    let absent = || ["zz", "in999", "in0005"].map(String::from);
    for (group, count) in [("direct", 60), ("root", 40), ("message", 10)] {
        assert_same(heap, group, numbered("in", 3, count).chain(absent()));
    }
    #[cfg(feature = "deflate")]
    assert_same(heap, "indirect", numbered("in", 3, 150).chain(absent()));

    let node = "tests/fixtures/dense_link_index_node.h5";
    let plan = std::fs::read_to_string("tests/fixtures/dense_link_index_node.txt").unwrap();
    assert_same(
        node,
        "g",
        plan.lines()
            .map(|l| l.split_once(' ').unwrap().0.to_string()),
    );

    let collision = "tests/fixtures/dense_link_hash_collision.h5";
    let plan = std::fs::read_to_string("tests/fixtures/dense_link_hash_collision.txt").unwrap();
    for line in plan.lines() {
        let group = line.split(' ').next().unwrap();
        let filler = if group.starts_with("n0_") {
            "g0"
        } else {
            "f00"
        };
        assert_same(
            collision,
            group,
            [filler, "c498043", "c978992"].map(String::from),
        );
    }
}
