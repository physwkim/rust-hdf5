//! What a full disk refused of a block that was then given up holds no later
//! write up.

use super::*;

/// The refused first write of a contiguous dataset gives its block back.
#[test]
fn a_refused_first_write_leaves_room_for_the_next() {
    for blocks in [2, 10, 100, 200] {
        let dir = TmpDir::new("refused-first");
        unlimited();
        let w = latest(&dir.file());
        let b = w.create_dataset("b", u8_type(), &[200]).unwrap();
        w.write_dataset_raw(b, &[1; 200]).unwrap();
        w.flush_dataset(b).unwrap();
        let rows = w.create_dataset("rows", u8_type(), &[2000, 1000]).unwrap();
        let whole = w.create_dataset("whole", u8_type(), &[1_800_000]).unwrap();
        leave(blocks);
        for _ in 0..2 {
            let data = vec![7; 1_800_000];
            assert!(w.write_slice(rows, &[0, 0], &[2000, 900], &data).is_err());
            assert!(w.write_dataset_raw(whole, &data).is_err());
            let len = std::fs::metadata(dir.file()).unwrap().len();
            assert!(len < 4000, "{blocks} blocks: the file has {len} bytes");
        }
        w.write_dataset_raw(b, &[2; 200]).unwrap();
        w.flush_dataset(b).unwrap();
        leave(40);
        w.close().unwrap();
        assert_eq!(read(&dir.file(), "b"), [2; 200], "{blocks} blocks");
    }
}

/// A dataset deleted for want of room takes its unwritten bytes with it.
#[test]
fn a_deleted_dataset_has_no_write_waiting() {
    let dir = TmpDir::new("deleted");
    unlimited();
    let w = latest(&dir.file());
    let kept = w.create_dataset("kept", u8_type(), &[200]).unwrap();
    w.write_dataset_raw(kept, &[1; 200]).unwrap();
    w.close().unwrap();
    let w = Hdf5Writer::open_append(&dir.file()).unwrap();
    let kept = at(&w, "kept");
    leave(0);
    let new = w.create_dataset("new", u8_type(), &[8000]).unwrap();
    // Under `threadsafe` no write waits: this one is refused here.
    let _ = w.write_dataset_raw(new, &[7; 8000]);
    w.delete_dataset("new").unwrap();
    w.write_dataset_raw(kept, &[2; 200]).unwrap();
    w.close().unwrap();
    assert_eq!(read(&dir.file(), "kept"), [2; 200]);
}
