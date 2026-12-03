//! Deleting one of two links to a group leaves every link inside it, as
//! libhdf5 1.14.6 and 2.0 remove only the link named (`H5L__delete_cb`,
//! H5Lint.c:1175 at eeba6ab8): here a hard link inside the group to a group
//! the root names too. Fixtures from `fixtures/gen_group_rename_by_delete.py`.

use rust_hdf5::H5File;

#[test]
fn deleting_one_link_to_a_group_keeps_every_link_inside_it() {
    for v in ["v1", "v2"] {
        for (deleted, kept) in [("in_kept2", "in_kept"), ("in_kept", "in_kept2")] {
            let path = std::env::temp_dir().join(format!(
                "rust_hdf5_group_rename_by_delete_{v}_{deleted}_{}.h5",
                std::process::id()
            ));
            std::fs::copy(
                format!("tests/fixtures/group_rename_by_delete_{v}.h5"),
                &path,
            )
            .unwrap();
            let links = |f: &H5File| {
                let mut names = f.root_group().group(kept).unwrap().link_names().unwrap();
                names.sort();
                names
            };
            let want = ["alias", "d", "kid", "soft", "sub", "t"];
            let f = H5File::open_rw(&path).unwrap();
            f.delete_link(deleted).unwrap();
            assert_eq!(links(&f), want, "{v} {deleted}, in the session");
            f.close().unwrap();
            let f = H5File::open(&path).unwrap();
            assert_eq!(links(&f), want, "{v} {deleted}");
            assert!(f.root_group().group(deleted).is_err(), "{v} {deleted}");
            assert_eq!(
                f.root_group()
                    .group(&format!("{kept}/kid"))
                    .unwrap()
                    .attr("k")
                    .unwrap()
                    .read_numeric::<i64>()
                    .unwrap(),
                1
            );
            drop(f);
            std::fs::remove_file(&path).unwrap();
        }
    }
}
