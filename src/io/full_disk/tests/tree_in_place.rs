//! The version-1 B-tree of chunks where the disk has no room for its nodes.

use super::*;

const WIDTH: u64 = 8;

/// A dataset of `had` chunks cut to `keep` with no block left on the disk
/// loses no chunk it keeps, and at no write of it.
fn cut(had: [u64; 2], keep: [u64; 2]) {
    let what = format!("{had:?} to {keep:?}");
    unlimited();
    let dir = TmpDir::new(&format!("in-place-{}-{}", had[0], keep[0]));
    let path = &dir.file();
    let elements = |chunks: [u64; 2]| [chunks[0], chunks[1] * WIDTH];
    let values = noise(5, (had[0] * had[1] * WIDTH) as usize);
    let f = H5File::options().libver(LibverBound::Earliest);
    let f = f.create(path).unwrap();
    let d = (f.new_dataset::<u8>().shape(elements(had)))
        .chunk(&[1, WIDTH])
        .max_shape(&[None, None])
        .create("d")
        .unwrap();
    d.write_raw(&values).unwrap();
    f.close().unwrap();
    let row = (had[1] * WIDTH) as usize;
    let kept: Vec<u8> = (values.chunks(row).take(keep[0] as usize))
        .flat_map(|row| &row[..(keep[1] * WIDTH) as usize])
        .copied()
        .collect();
    let shows = |what: &str| {
        let r = Hdf5Reader::open(path).unwrap_or_else(|e| panic!("{what}: {e}"));
        let got = r.read_slice("d", &[0, 0], &elements(keep)).unwrap();
        assert!(got == kept, "{what}");
    };

    let before = std::fs::read(path).unwrap();
    leave(0);
    remember();
    let f = H5File::open_rw(path).unwrap();
    let d = f.dataset_writer("d").unwrap();
    d.set_extent(&elements(keep)).unwrap();
    f.close().unwrap_or_else(|e| panic!("{what}: {e}"));
    unlimited();
    shows(&what);
    let after = std::fs::read(path).unwrap();
    assert!(after.len() <= before.len(), "{what}");
    kills(before, |n, file| {
        std::fs::write(path, file).unwrap();
        shows(&format!("{what}, {n} writes"));
    });

    // The next session finds the tree in order.
    std::fs::write(path, after).unwrap();
    let f = H5File::open_rw(path).unwrap();
    let d = f.dataset_writer("d").unwrap();
    d.set_extent(&elements(had)).unwrap();
    f.close().unwrap();
    shows(&format!("{what}, grown again"));
}

#[test]
fn a_full_disk_drops_leaves() {
    cut([300, 1], [150, 1]);
    cut([300, 1], [40, 1]);
}

#[test]
fn a_full_disk_drops_chunks_of_every_leaf() {
    cut([150, 2], [150, 1]);
}

#[test]
fn a_full_disk_drops_a_level() {
    cut([4200, 1], [4150, 1]);
    cut([4200, 1], [70, 1]);
}

/// The nodes laid for a root the file refused are given back with the next.
#[test]
fn a_refused_root_keeps_no_nodes() {
    unlimited();
    let dir = TmpDir::new("refused-root");
    let path = &dir.file();
    let f = H5File::options().libver(LibverBound::Earliest);
    let f = f.create(path).unwrap();
    let d = (f.new_dataset::<u8>().shape([1000]).chunk(&[1]))
        .max_shape(&[None])
        .create("d")
        .unwrap();
    d.write_raw(&noise(5, 1000)).unwrap();
    f.close().unwrap();
    let had = std::fs::read(path).unwrap();
    let session = |refused: Option<(usize, usize)>| {
        std::fs::write(path, &had).unwrap();
        let f = H5File::open_rw(path).unwrap();
        let d = f.dataset_writer("d").unwrap();
        d.set_extent(&[700]).unwrap();
        let mut failed = 0;
        if let Some((writes, times)) = refused {
            spoil_after(writes);
            failed = (0..times).filter(|_| d.flush().is_err()).count();
            unlimited();
        }
        f.close().unwrap();
        (failed, std::fs::metadata(path).unwrap().len())
    };
    let (_, size) = session(None);
    let mut failed = 0;
    for writes in 0..20 {
        let (refused, after) = session(Some((writes, 3)));
        failed += refused;
        assert!(after <= size, "{writes}: {after}, {size}");
    }
    assert!(failed >= 3, "{failed}");
}
