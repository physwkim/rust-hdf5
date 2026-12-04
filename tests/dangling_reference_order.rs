//! Close gives each deleted object a reference attribute still names a block
//! of its own, in the order the attributes' values were recorded, whichever
//! objects hold them.

use rust_hdf5::{H5File, Reference};

#[test]
fn dangling_targets_take_blocks_in_the_order_their_references_were_recorded() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_dangling_reference_order_{}.h5",
        std::process::id()
    ));
    let f = H5File::create(&path).unwrap();
    f.create_group("a").unwrap();
    f.create_group("c").unwrap();
    let x = f.create_group("x").unwrap();
    let y = f.create_group("y").unwrap();
    y.set_attr_object_reference("r", "/c").unwrap();
    x.set_attr_object_reference("r", "/a").unwrap();
    drop((x, y));
    f.delete_group("a").unwrap();
    f.delete_group("c").unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let address = |holder: &str| {
        let refs = f
            .root_group()
            .group(holder)
            .unwrap()
            .attr("r")
            .unwrap()
            .read_references()
            .unwrap();
        match refs[..] {
            [Reference::Object { address, .. }] => address,
            _ => panic!("{holder}/r holds {refs:?}"),
        }
    };
    assert!(address("y") < address("x"));
    drop(f);
    std::fs::remove_file(&path).ok();
}
