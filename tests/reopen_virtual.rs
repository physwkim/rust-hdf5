//! A virtual dataset an `open_rw` finds is read, rewritten and deleted as one
//! the session created is.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

fn tmp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_reopen_virtual_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read(f: &H5File, name: &str) -> Vec<i32> {
    f.dataset(name).unwrap().read_raw::<i32>().unwrap()
}

fn add_virtual(f: &H5File, name: &str, file: &str, source: &str) {
    f.new_dataset::<i32>()
        .shape([4u64])
        .fill_value(-1i32)
        .virtual_mapping(Selection::All, file, source, [4u64], Selection::All)
        .create(name)
        .unwrap();
}

#[test]
fn a_reopened_virtual_dataset_reads_what_the_session_writes_to_its_sources() {
    let dir = tmp_dir("sources");
    let o = H5File::create(dir.join("other.h5")).unwrap();
    o.new_dataset::<i32>()
        .shape([4u64])
        .create("x")
        .unwrap()
        .write_raw(&[7, 8, 9, 10])
        .unwrap();
    o.close().unwrap();
    let path = dir.join("f.h5");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<i32>()
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    add_virtual(&f, "v", ".", "data");
    add_virtual(&f, "w", "other.h5", "/x");
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    assert_eq!(read(&f, "v"), [1, 2, 3, 4]);
    assert_eq!(read(&f, "w"), [7, 8, 9, 10]);
    f.dataset("data").unwrap().write_raw(&[5, 6, 7, 8]).unwrap();
    assert_eq!(read(&f, "v"), [5, 6, 7, 8]);
    assert!(f.dataset("v").unwrap().write_raw(&[0; 4]).is_err());
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(read(&f, "v"), [5, 6, 7, 8]);
    assert_eq!(read(&f, "w"), [7, 8, 9, 10]);
}

#[test]
fn a_reopened_printf_virtual_dataset_grows_with_the_blocks_the_session_adds() {
    let path = tmp_dir("printf").join("f.h5");
    let add_block = |f: &H5File, b: i32| {
        f.new_dataset::<i32>()
            .shape([2u64])
            .create(&format!("g/block{b}"))
            .unwrap()
            .write_raw(&[10 * b, 10 * b + 1])
            .unwrap();
    };
    let f = H5File::create(&path).unwrap();
    f.create_group("g").unwrap();
    add_block(&f, 0);
    add_block(&f, 1);
    let rows = Selection::Hyperslab {
        rank: 2,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0, 0],
            stride: vec![1, 1],
            count: vec![u64::MAX, 1],
            block: vec![1, 2],
        }),
    };
    f.new_dataset::<i32>()
        .shape([1u64, 2])
        .max_shape(&[None, Some(2)])
        .fill_value(-1i32)
        .virtual_mapping(rows, ".", "g/block%b", [2u64], Selection::All)
        .create("p")
        .unwrap();
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    let p = f.dataset("p").unwrap();
    assert_eq!(p.shape().unwrap(), [2, 2]);
    add_block(&f, 2);
    assert_eq!(p.shape().unwrap(), [3, 2]);
    assert_eq!(p.read_raw::<i32>().unwrap(), [0, 1, 10, 11, 20, 21]);
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let p = f.dataset("p").unwrap();
    assert_eq!(p.shape().unwrap(), [3, 2]);
    assert_eq!(p.read_raw::<i32>().unwrap(), [0, 1, 10, 11, 20, 21]);
}

#[test]
fn deleting_a_reopened_virtual_dataset_leaves_the_rest_of_its_heap_collection() {
    let path = tmp_dir("delete").join("f.h5");
    let f = H5File::create(&path).unwrap();
    f.write_vlen_strings("names", &["a", "bb", "ccc"]).unwrap();
    f.new_dataset::<i32>()
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[1, 2, 3, 4])
        .unwrap();
    add_virtual(&f, "v", ".", "data");
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    f.delete_dataset("v").unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert!(f.dataset("v").is_err());
    assert_eq!(
        f.dataset("names").unwrap().read_vlen_strings().unwrap(),
        ["a", "bb", "ccc"]
    );
    assert_eq!(read(&f, "data"), [1, 2, 3, 4]);
}

const PINNED_PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/h5py316/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    let found = std::env::var("RUST_HDF5_TEST_PYTHON").ok().or_else(|| {
        PINNED_PYTHONS
            .iter()
            .find(|p| Path::new(p).exists())
            .map(|p| p.to_string())
    });
    if found.is_none() {
        eprintln!("skipping h5py fixture test: no pinned python present");
    }
    found
}

fn py_run(py: &str, dir: &Path, body: &str) {
    let script = format!(
        "import h5py, numpy as np\nORIG = r'{}'\nWORK = r'{}'\n{LAYOUT}{body}\n",
        dir.join("orig.h5").display(),
        dir.join("work.h5").display(),
    );
    let status = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(&script)
        .status()
        .expect("failed to spawn python");
    assert!(status.success(), "python step failed");
}

/// The body of an object's layout message, read out of its version-2 header.
const LAYOUT: &str = "\
def layout_body(path, name):\n\
\x20   with h5py.File(path, 'r') as f:\n\
\x20       addr = h5py.h5o.get_info(f[name].id).addr\n\
\x20   data = open(path, 'rb').read()\n\
\x20   assert data[addr:addr + 4] == b'OHDR'\n\
\x20   flags = data[addr + 5]\n\
\x20   p = addr + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)\n\
\x20   n = 1 << (flags & 3)\n\
\x20   size = int.from_bytes(data[p:p + n], 'little')\n\
\x20   chunks = [(p + n, p + n + size)]\n\
\x20   while chunks:\n\
\x20       p, end = chunks.pop()\n\
\x20       while p + 4 <= end:\n\
\x20           mtype, msize = data[p], int.from_bytes(data[p + 1:p + 3], 'little')\n\
\x20           p += 4 + (2 if flags & 0x04 else 0)\n\
\x20           if mtype == 8:\n\
\x20               return data[p:p + msize]\n\
\x20           if mtype == 0x10:\n\
\x20               at = int.from_bytes(data[p:p + 8], 'little')\n\
\x20               length = int.from_bytes(data[p + 8:p + 16], 'little')\n\
\x20               chunks.append((at + 4, at + length - 4))\n\
\x20           p += msize\n\
\x20   raise AssertionError('no layout message')\n";

#[test]
fn a_header_rewrite_keeps_a_libhdf5_virtual_dataset_s_layout() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("libhdf5");
    py_run(
        &py,
        &dir,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f['data'] = np.arange(4, dtype='<i4')\n\
         \x20   lay = h5py.VirtualLayout(shape=(4,), dtype='<i4')\n\
         \x20   lay[:] = h5py.VirtualSource('.', 'data', shape=(4,))\n\
         \x20   f.create_virtual_dataset('v', lay, fillvalue=-1)\n\
         \x20   f.create_virtual_dataset('empty', h5py.VirtualLayout(shape=(4,), dtype='<i4'), \
         fillvalue=-7)\n\
         \x20   f.create_virtual_dataset('gone', h5py.VirtualLayout(shape=(4,), dtype='<i4'))\n\
         import shutil\n\
         shutil.copy(ORIG, WORK)\n",
    );

    let f = H5File::open_rw(dir.join("work.h5")).unwrap();
    assert_eq!(read(&f, "v"), [0, 1, 2, 3]);
    assert_eq!(read(&f, "empty"), [-7; 4]);
    for name in ["v", "empty"] {
        f.dataset(name)
            .unwrap()
            .new_attr::<f64>()
            .shape(())
            .create("note")
            .unwrap()
            .write_numeric(&2.5)
            .unwrap();
    }
    f.delete_dataset("gone").unwrap();
    f.close().unwrap();

    py_run(
        &py,
        &dir,
        "with h5py.File(WORK, 'r') as f:\n\
         \x20   assert 'gone' not in f\n\
         \x20   assert f['v'].is_virtual and f['empty'].is_virtual\n\
         \x20   assert list(f['v'][:]) == [0, 1, 2, 3], f['v'][:]\n\
         \x20   assert list(f['empty'][:]) == [-7] * 4, f['empty'][:]\n\
         \x20   assert f['v'].attrs['note'] == 2.5 and f['empty'].attrs['note'] == 2.5\n\
         for name in ['v', 'empty']:\n\
         \x20   assert layout_body(ORIG, name) == layout_body(WORK, name), name\n",
    );
}
