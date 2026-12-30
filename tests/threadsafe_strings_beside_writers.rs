//! Strings read in a file open for writing while other threads write strings:
//! those go to heap collections past the end the file had when the read began.

#![cfg(feature = "threadsafe")]

use rust_hdf5::H5File;

const THREADS: usize = 4;
const WRITES: usize = 500;

/// Text of varying length, now and then more than a heap collection has.
fn text(thread: usize, write: usize) -> String {
    format!("{thread} {write} ").repeat([600, 900, 40, 700][write % 4])
}

/// Have each of the threads call `write` and then `read`, which returns what
/// it finds.
fn beside_writers(
    name: &str,
    create: impl Fn(&H5File, usize),
    write: impl Fn(&H5File, usize, &str) + Sync,
    read: impl Fn(&H5File, usize) -> String + Sync,
) {
    let path = std::env::temp_dir().join(format!("{name}_{}.h5", std::process::id()));
    let file = H5File::create(&path).unwrap();
    (0..THREADS).for_each(|thread| create(&file, thread));
    std::thread::scope(|s| {
        for thread in 0..THREADS {
            let (file, write, read) = (&file, &write, &read);
            s.spawn(move || {
                for n in 0..WRITES {
                    let text = text(thread, n);
                    write(file, thread, &text);
                    assert_eq!(read(file, thread), text);
                }
            });
        }
    });
    file.close().unwrap();
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_dataset_reads_its_strings_beside_writers() {
    let name = |thread: usize| format!("d{thread}");
    beside_writers(
        "strings_beside_writers",
        |file, thread| {
            drop(
                file.write_vlen_strings(&name(thread), &["", "kept"])
                    .unwrap(),
            )
        },
        |file, thread, text| {
            let dataset = file.dataset_writer(&name(thread)).unwrap();
            dataset.write_vlen_strings_slice(0, &[text]).unwrap();
        },
        |file, thread| {
            let texts = file.dataset(&name(thread)).unwrap().read_vlen_strings();
            let mut texts = texts.unwrap();
            assert_eq!(texts.pop().unwrap(), "kept");
            texts.pop().unwrap()
        },
    );
}

#[test]
fn a_group_reads_its_attribute_beside_writers() {
    let group = |file: &H5File, thread: usize| file.root_group().group(&format!("g{thread}"));
    beside_writers(
        "attributes_beside_writers",
        |file, thread| drop(file.create_group(&format!("g{thread}")).unwrap()),
        |file, thread, text| {
            let group = group(file, thread).unwrap();
            group.set_attr_string("a", text).unwrap();
        },
        |file, thread| group(file, thread).unwrap().attr_string("a").unwrap(),
    );
}
