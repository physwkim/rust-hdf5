//! A group delete and a read that both hold the op locks of several
//! datasets take them in one order. `g/h/a` (created first) is a virtual
//! dataset over `g/b`: its read holds both, and so does deleting `g`,
//! which the walk of `g` reaches `b` first in.

#![cfg(feature = "threadsafe")]

use std::sync::{mpsc, Barrier};
use std::time::Duration;

use rust_hdf5::{H5File, Selection};

const ROUNDS: usize = 400;

#[test]
fn a_group_delete_and_a_read_of_a_virtual_dataset_in_it_both_finish() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_delete_lock_order_{}.h5",
        std::process::id()
    ));
    let (done, rounds) = mpsc::channel();
    let p = path.clone();
    std::thread::spawn(move || {
        for _ in 0..ROUNDS {
            let file = H5File::create(&p).unwrap();
            let g = file.create_group("g").unwrap();
            let h = g.create_group("h").unwrap();
            let vds = h
                .new_dataset::<i32>()
                .shape([16])
                .virtual_mapping(Selection::All, ".", "/g/b", [16u64], Selection::All)
                .create("a")
                .unwrap();
            let b = g.new_dataset::<i32>().shape([16]).create("b").unwrap();
            b.write_raw(&[4i32; 16]).unwrap();
            assert_eq!(vds.read_raw::<i32>().unwrap(), [4; 16]);
            let barrier = Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    barrier.wait();
                    for _ in 0..50 {
                        if vds.read_raw::<i32>().is_err() {
                            break;
                        }
                    }
                });
                barrier.wait();
                file.delete_group("g").unwrap();
            });
            drop((vds, b, h, g));
            file.close().unwrap();
            done.send(()).unwrap();
        }
    });
    for _ in 0..ROUNDS {
        if rounds.recv_timeout(Duration::from_secs(30)).is_err() {
            // The two threads stay blocked; nothing else ends the test.
            eprintln!("a round did not finish in 30 s");
            std::process::exit(101);
        }
    }
    let names = H5File::open(&path).unwrap().root_group().link_names();
    assert!(names.unwrap().is_empty());
    std::fs::remove_file(&path).ok();
}
