//! A dense group whose fractal heap has a block, or a link message, that
//! does not read opens and fails its listing, and a lookup fails only for a
//! name whose own link it is: `H5G__dense_lookup` reads and decodes the heap
//! object of the one index record whose hash matches, through only the
//! blocks above it. Any other name is found, or absent. Fixture from
//! `fixtures/gen_dense_heap_block.py`.

use rust_hdf5::{H5File, Hdf5Error, LinkClass};

const FILE: &str = "tests/fixtures/dense_heap_block.h5";

/// The group `name` holds links `in000`.. `count` of them, and libhdf5
/// 1.14.6 and 2.0 both fail the lookup of those in `unread` alone.
fn assert_lookups(file: &H5File, name: &str, count: usize, unread: std::ops::Range<usize>) {
    let group = file.root_group().group(name).unwrap();
    let listing = group.link_names();
    assert!(
        matches!(listing, Err(Hdf5Error::Unsupported(_))),
        "{name}: {listing:?}"
    );
    for i in 0..count {
        let leaf = format!("in{i:03}");
        match group.link_class(&leaf) {
            Ok(LinkClass::Soft { .. }) if !unread.contains(&i) => {}
            Err(Hdf5Error::Unsupported(why)) if unread.contains(&i) => {
                assert!(why.contains("cannot be read whole"), "{why}")
            }
            other => panic!("{name}/{leaf}: {other:?}"),
        }
    }
    for absent in ["zz", "in999", "in0005"] {
        let class = group.link_class(absent);
        assert!(
            matches!(class, Err(Hdf5Error::NotFound(_))),
            "{name}/{absent}: {class:?}"
        );
    }
}

#[test]
fn a_lookup_fails_only_for_a_link_in_the_block_that_did_not_read() {
    let file = H5File::open(FILE).unwrap();
    assert_lookups(&file, "direct", 60, 33..44);
    assert_lookups(&file, "root", 40, 0..40);
    let open = |path: &str| file.dataset(path).map(|_| ());
    assert!(matches!(
        open("direct/in040"),
        Err(Hdf5Error::Unsupported(_))
    ));
    let dangling = open("direct/in000");
    assert!(
        matches!(dangling, Err(Hdf5Error::DanglingLink { .. })),
        "{dangling:?}"
    );
}

/// The heap is deflated, which a build without the filter cannot read at all.
#[cfg(feature = "deflate")]
#[test]
fn a_child_indirect_block_fails_only_the_links_in_its_span() {
    let file = H5File::open(FILE).unwrap();
    assert_lookups(&file, "indirect", 150, 124..150);
    let through = file.dataset("indirect/in130/x").map(|_| ());
    assert!(matches!(through, Err(Hdf5Error::Unsupported(_))));
}

#[test]
fn a_link_message_that_does_not_decode_fails_only_its_own_lookup() {
    assert_lookups(&H5File::open(FILE).unwrap(), "message", 10, 5..6);
}
