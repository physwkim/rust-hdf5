//! A read of 32 MiB or more faults its new buffer in before the read fills
//! it; the bytes it returns are the stored ones, at a length that ends
//! neither on a page nor on the populated range.

use rust_hdf5::H5File;

#[test]
fn read_past_populate_threshold_round_trips() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_populated_read_{}.h5",
        std::process::id()
    ));
    let n = (32 << 20) + 4097;
    let data: Vec<u8> = (0..n)
        .map(|i: usize| i.wrapping_mul(131).wrapping_add(7) as u8)
        .collect();
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<u8>()
        .shape([n as u64])
        .create("d")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert!(ds.read_raw::<u8>().unwrap() == data);
    assert!(ds.read_raw_bytes().unwrap() == data);
    assert!(ds.read_slice::<u8>(&[1], &[n as u64 - 1]).unwrap() == data[1..]);
    drop(ds);
    drop(file);
    std::fs::remove_file(&path).unwrap();
}
