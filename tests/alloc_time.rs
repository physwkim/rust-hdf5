//! `H5Pget_alloc_time` — when a dataset's raw-data storage is allocated, as
//! distinct from `H5D_fill_time_t` ([`FillTime`], when the fill value is
//! written into that storage).
//!
//! Not user-settable in this crate (no `DatasetBuilder::alloc_time`, matching
//! upstream: `H5P__set_layout`, H5Pdcpl.c:1864-1877, picks the default from
//! the storage class alone — compact is `EARLY`, chunked and virtual are
//! `INCR`, contiguous is `LATE` — and nothing later overrides it for a
//! dataset this crate creates). [`H5Dataset::alloc_time`] exists to read that
//! declared byte back.

use rust_hdf5::{AllocTime, FillValue, H5File, Selection};

fn tmp(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_alloc_time_{}_{}_{}.h5",
        name,
        std::process::id(),
        n
    ))
}

/// A compact dataset with no fill value of its own reads back `Early`. This
/// is the finding's regression case: `build_dataset_header`'s no-fill-value,
/// non-chunked branch used to fall through to `FillValueMessage::default()`,
/// which hardcodes `alloc_time = 2` (late) — wrong for compact, only
/// coincidentally right for contiguous.
#[test]
fn compact_dataset_with_no_fill_value_is_early() {
    let path = tmp("compact_no_fill");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .compact()
            .create("d")
            .unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().alloc_time().unwrap(),
        AllocTime::Early
    );
    std::fs::remove_file(&path).ok();
}

/// A compact dataset with an explicit fill value also reads back `Early` —
/// this path already went through the correctly computed `alloc_time`
/// (the branch keyed on `m.fill_value.is_some()`), so it is the byte-
/// unchanged control for the no-fill-value case above.
#[test]
fn compact_dataset_with_fill_value_is_early() {
    let path = tmp("compact_fill");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .compact()
            .fill_value(7)
            .create("d")
            .unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().alloc_time().unwrap(),
        AllocTime::Early
    );
    std::fs::remove_file(&path).ok();
}

/// A contiguous dataset with no fill value reads back `Late` — unchanged by
/// the fix, since `FillValueMessage::default()`'s hardcoded `alloc_time = 2`
/// happened to already agree with the real default for this one layout
/// class. Pins the "byte-unchanged" half of the fix.
#[test]
fn contiguous_dataset_with_no_fill_value_is_late() {
    let path = tmp("contiguous_no_fill");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>().shape([4]).create("d").unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().alloc_time().unwrap(),
        AllocTime::Late
    );
    std::fs::remove_file(&path).ok();
}

/// A chunked dataset with no fill value reads back `Incr` — already correct
/// before this fix (the `is_chunked` branch used the computed `alloc_time`),
/// kept as a regression guard now that the no-fill-value branch was merged
/// with it.
#[test]
fn chunked_dataset_with_no_fill_value_is_incr() {
    let path = tmp("chunked_no_fill");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .chunk(&[2])
            .create("d")
            .unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().alloc_time().unwrap(),
        AllocTime::Incr
    );
    std::fs::remove_file(&path).ok();
}

/// A virtual dataset with no fill value of its own reads back `Incr` — the
/// finding's other regression case: `is_chunked()` is false for a virtual
/// layout, so this also fell through to the hardcoded `Late` before the fix.
#[test]
fn virtual_dataset_with_no_fill_value_is_incr() {
    let path = tmp("virtual_no_fill");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .virtual_mapping(Selection::All, ".", "src", [4u64], Selection::All)
            .create("vds")
            .unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("vds").unwrap().alloc_time().unwrap(),
        AllocTime::Incr
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn alloc_time_in_write_mode_matches_the_closed_file() {
    let path = tmp("write_mode");
    let file = H5File::create(&path).unwrap();
    let ds = file.new_dataset::<i32>().shape([4]).create("d").unwrap();
    let live = ds.alloc_time().unwrap();
    drop(ds);
    file.close().unwrap();
    let closed = H5File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .alloc_time()
        .unwrap();
    assert_eq!(live, closed);
    std::fs::remove_file(&path).ok();
}

/// `H5D__alloc_storage` allocates nothing for a dataset stored through an
/// external file list — "we assume that external storage is already allocated
/// by the caller, or at least will be before I/O is performed" — and the
/// `H5D__init_storage` that would tile the fill value into that storage sits
/// inside the same skipped block (H5Dint.c:2270-2274). So declaring a fill
/// value does not bring the raw data file into existence; only a write does.
///
/// Measured under libhdf5 1.14.6 and 2.0.0: with a user fill value,
/// `H5D_FILL_TIME_ALLOC` and `H5D_ALLOC_TIME_EARLY` all set, `H5Dcreate2`
/// leaves the raw data file uncreated and a read before any write fails with
/// "unable to open external raw data file" instead of reporting the fill.
#[test]
fn creating_an_external_dataset_with_a_fill_value_writes_no_raw_data_file() {
    let dir = tmp("external_fill").with_extension("");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ext.h5");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .external(&[("raw.bin", 0, 16)])
            .efile_prefix(dir.display().to_string())
            .fill_value(7i32)
            .create("d")
            .unwrap();
        file.close().unwrap();
    }
    assert!(
        !dir.join("raw.bin").exists(),
        "the fill value must not reach storage this writer never allocated"
    );

    let file = H5File::open(&path).unwrap();
    assert!(
        file.dataset_with(
            "d",
            rust_hdf5::DatasetAccess::new().efile_prefix(dir.display().to_string())
        )
        .unwrap()
        .read_raw::<i32>()
        .is_err(),
        "reading before any write fails on the missing file rather than reporting the fill"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_early_single_chunk_dataset_stays_early_across_a_reopen_rewrite() {
    let path = tmp("single_chunk_reopen");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<i32>()
        .shape([4])
        .chunk(&[4])
        .early_allocation()
        .create("d")
        .unwrap();
    f.close().unwrap();

    let f = H5File::open_rw(&path).unwrap();
    f.dataset("d")
        .unwrap()
        .new_attr::<f64>()
        .shape(())
        .create("note")
        .unwrap()
        .write_numeric(&2.5)
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let d = f.dataset("d").unwrap();
    assert_eq!(d.alloc_time().unwrap(), AllocTime::Early);
    assert_eq!(d.attr("note").unwrap().read_numeric::<f64>().unwrap(), 2.5);
    std::fs::remove_file(&path).ok();
}

const PINNED_PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/h5py316/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    let found = std::env::var("RUST_HDF5_TEST_PYTHON").ok().or_else(|| {
        PINNED_PYTHONS
            .iter()
            .find(|p| std::path::Path::new(p).exists())
            .map(|p| p.to_string())
    });
    if found.is_none() {
        eprintln!("skipping h5py fixture test: no pinned python present");
    }
    found
}

fn py_run(py: &str, dir: &std::path::Path, body: &str) {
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

/// The flags and body of an object's layout message, read out of its
/// version-2 header.
const LAYOUT: &str = "\
def layout(path, name):\n\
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
\x20           mtype, mflags = data[p], data[p + 3]\n\
\x20           msize = int.from_bytes(data[p + 1:p + 3], 'little')\n\
\x20           p += 4 + (2 if flags & 0x04 else 0)\n\
\x20           if mtype == 8:\n\
\x20               return mflags, data[p:p + msize]\n\
\x20           if mtype == 0x10:\n\
\x20               at = int.from_bytes(data[p:p + 8], 'little')\n\
\x20               length = int.from_bytes(data[p + 8:p + 16], 'little')\n\
\x20               chunks.append((at + 4, at + length - 4))\n\
\x20           p += msize\n\
\x20   raise AssertionError('no layout message')\n";

/// One dataset per chunk index that does not imply its allocation time, plus
/// contiguous storage, each declaring a time other than its class default.
#[test]
fn a_header_rewrite_keeps_a_libhdf5_dataset_s_declared_alloc_time() {
    let Some(py) = python() else { return };
    let dir = tmp("libhdf5").with_extension("");
    std::fs::create_dir_all(&dir).unwrap();
    py_run(
        &py,
        &dir,
        "from h5py import h5d, h5p, h5s, h5t\n\
         import shutil\n\
         with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   def make(name, dims, maxdims=None, chunk=None, deflate=False, \
         alloc=h5d.ALLOC_TIME_EARLY):\n\
         \x20       dcpl = h5p.create(h5p.DATASET_CREATE)\n\
         \x20       if chunk:\n\
         \x20           dcpl.set_chunk(chunk)\n\
         \x20       if deflate:\n\
         \x20           dcpl.set_deflate(4)\n\
         \x20       dcpl.set_alloc_time(alloc)\n\
         \x20       d = h5d.create(f.id, name.encode(), h5t.STD_I32LE, \
         h5s.create_simple(dims, maxdims), dcpl=dcpl)\n\
         \x20       d.write(h5s.ALL, h5s.ALL, np.arange(int(np.prod(dims)), dtype='<i4').reshape(dims))\n\
         \x20   make('contig', (8,))\n\
         \x20   make('single', (8,), chunk=(8,))\n\
         \x20   make('fa', (8,), chunk=(2,), deflate=True)\n\
         \x20   make('ea', (8,), (h5s.UNLIMITED,), (2,))\n\
         \x20   make('bt2', (4, 4), (h5s.UNLIMITED, h5s.UNLIMITED), (2, 2))\n\
         \x20   make('fa_late', (8,), chunk=(2,), alloc=h5d.ALLOC_TIME_LATE)\n\
         shutil.copy(ORIG, WORK)\n",
    );

    let early = ["contig", "single", "fa", "ea", "bt2"];
    let f = H5File::open_rw(dir.join("work.h5")).unwrap();
    for (name, want) in early
        .iter()
        .map(|&n| (n, AllocTime::Early))
        .chain([("fa_late", AllocTime::Late)])
    {
        let d = f.dataset(name).unwrap();
        d.new_attr::<f64>()
            .shape(())
            .create("note")
            .unwrap()
            .write_numeric(&2.5)
            .unwrap();
        assert_eq!(d.alloc_time().unwrap(), want, "{name}");
    }
    f.close().unwrap();

    py_run(
        &py,
        &dir,
        "def alloc(path, name):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       return f[name].id.get_create_plist().get_alloc_time()\n\
         for name in ['contig', 'single', 'fa', 'ea', 'bt2', 'fa_late']:\n\
         \x20   assert alloc(WORK, name) == alloc(ORIG, name), (name, alloc(WORK, name))\n\
         \x20   assert layout(WORK, name) == layout(ORIG, name), name\n\
         \x20   with h5py.File(WORK, 'r') as f, h5py.File(ORIG, 'r') as o:\n\
         \x20       assert (f[name][...] == o[name][...]).all(), name\n\
         \x20       assert f[name].attrs['note'] == 2.5, name\n",
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A header without the fill value message: `H5D__open_oid` reads the old
/// message's value allocated late, or no value at the layout's default time.
#[test]
fn a_dataset_without_a_fill_value_message_opens_as_libhdf5_opens_it() {
    let Some(py) = python() else { return };
    let dir = tmp("no_fill_msg").with_extension("");
    std::fs::create_dir_all(&dir).unwrap();
    py_run(
        &py,
        &dir,
        "from h5py import h5d, h5p, h5s, h5t\n\
         import shutil\n\
         with h5py.File(ORIG, 'w', libver='earliest') as f:\n\
         \x20   f.create_dataset('contig', data=np.arange(4, dtype='<i4'))\n\
         \x20   dcpl = h5p.create(h5p.DATASET_CREATE)\n\
         \x20   dcpl.set_layout(h5d.COMPACT)\n\
         \x20   h5d.create(f.id, b'compact', h5t.STD_I32LE, h5s.create_simple((4,)), dcpl=dcpl)\n\
         \x20   f.create_dataset('chunked', shape=(4,), chunks=(2,), dtype='<i4')\n\
         \x20   f.create_dataset('contig_old', shape=(4,), dtype='<i4', fillvalue=7)\n\
         \x20   f.create_dataset('chunked_old', shape=(4,), chunks=(2,), dtype='<i4', fillvalue=7)\n\
         \x20   addrs = [h5py.h5o.get_info(f[n].id).addr for n in f]\n\
         data = bytearray(open(ORIG, 'rb').read())\n\
         for addr in addrs:\n\
         \x20   assert data[addr] == 1\n\
         \x20   p = addr + 16\n\
         \x20   for _ in range(int.from_bytes(data[addr + 2:addr + 4], 'little')):\n\
         \x20       size = int.from_bytes(data[p + 2:p + 4], 'little')\n\
         \x20       if data[p:p + 2] == b'\\x05\\x00':\n\
         \x20           data[p:p + 2] = b'\\x00\\x00'\n\
         \x20       p += 8 + size\n\
         open(ORIG, 'wb').write(data)\n\
         shutil.copy(ORIG, WORK)\n",
    );

    let f = H5File::open(dir.join("orig.h5")).unwrap();
    for (name, alloc, fill) in [
        ("contig", AllocTime::Late, FillValue::Undefined),
        ("compact", AllocTime::Early, FillValue::Undefined),
        ("chunked", AllocTime::Incr, FillValue::Undefined),
        (
            "contig_old",
            AllocTime::Late,
            FillValue::UserDefined(7i32.to_le_bytes().to_vec()),
        ),
        (
            "chunked_old",
            AllocTime::Late,
            FillValue::UserDefined(7i32.to_le_bytes().to_vec()),
        ),
    ] {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.alloc_time().unwrap(), alloc, "{name}");
        assert_eq!(d.fill_value().unwrap(), fill, "{name}");
    }
    let read = |n: &str| f.dataset(n).unwrap().read_raw::<i32>();
    assert_eq!(read("contig").unwrap(), [0, 1, 2, 3]);
    assert_eq!(read("compact").unwrap(), [0; 4]);
    assert!(read("chunked").is_err());
    assert_eq!(read("contig_old").unwrap(), [7; 4]);
    assert_eq!(read("chunked_old").unwrap(), [7; 4]);
    drop(f);

    let f = H5File::open_rw(dir.join("work.h5")).unwrap();
    for name in ["contig", "compact", "chunked", "contig_old", "chunked_old"] {
        f.dataset(name)
            .unwrap()
            .new_attr::<f64>()
            .shape(())
            .create("note")
            .unwrap()
            .write_numeric(&2.5)
            .unwrap();
    }
    f.close().unwrap();

    py_run(
        &py,
        &dir,
        "def props(path, name):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       d = f[name]\n\
         \x20       pl = d.id.get_create_plist()\n\
         \x20       fill = np.zeros(1, d.dtype)\n\
         \x20       if pl.fill_value_defined():\n\
         \x20           pl.get_fill_value(fill)\n\
         \x20       try:\n\
         \x20           data = d[...].tolist()\n\
         \x20       except OSError:\n\
         \x20           data = None\n\
         \x20       return (pl.get_alloc_time(), pl.get_fill_time(), \
         pl.fill_value_defined(), fill.tolist(), data)\n\
         for name in ['contig', 'compact', 'chunked', 'contig_old', 'chunked_old']:\n\
         \x20   assert props(WORK, name) == props(ORIG, name), (name, props(WORK, name), props(ORIG, name))\n\
         \x20   with h5py.File(WORK, 'r') as f:\n\
         \x20       assert f[name].attrs['note'] == 2.5, name\n",
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// `early_allocation()` stores every chunk of the extent at create, and the
/// chunks a later extent adds, for each chunk index; chunks written before
/// an extent grows are kept.
#[test]
#[cfg(feature = "deflate")]
fn early_allocation_stores_every_chunk_of_every_index() {
    use rust_hdf5::LibverBound;
    let Some(py) = python() else { return };
    let dir = tmp("early_chunks").with_extension("");
    std::fs::create_dir_all(&dir).unwrap();
    {
        let f = H5File::create(dir.join("rust.h5")).unwrap();
        let early = |name: &str,
                     shape: &[u64],
                     max: Option<&[Option<u64>]>,
                     chunk: &[u64],
                     deflate: bool| {
            let mut b = f
                .new_dataset::<i32>()
                .shape(shape)
                .chunk(chunk)
                .early_allocation()
                .fill_value(-3);
            if let Some(max) = max {
                b = b.max_shape(max);
            }
            if deflate {
                b = b.deflate(4);
            }
            b.create(name).unwrap()
        };
        early("implicit", &[6], None, &[2], false);
        early("fa_z", &[6], None, &[2], true);
        early("single", &[4], None, &[4], false);
        early("single_z", &[4], None, &[4], true);
        early("ea", &[5], Some(&[None]), &[2], false)
            .extend(&[9])
            .unwrap();
        early("ea_z", &[5], Some(&[None]), &[2], true)
            .extend(&[9])
            .unwrap();
        early("bt2", &[3, 3], Some(&[None, None]), &[2, 2], false)
            .set_extent(&[5, 3])
            .unwrap();
        let app = early("ea_app", &[0], Some(&[None]), &[2], false);
        app.append(&[1i32, 2, 3]).unwrap();
        app.extend(&[6]).unwrap();
        let wc = early("ea_wc", &[0], Some(&[None]), &[2], false);
        wc.write_chunk(0, &[5i32, 6].map(i32::to_le_bytes).concat())
            .unwrap();
        wc.extend(&[4]).unwrap();
        f.close().unwrap();

        let f = H5File::options()
            .libver(LibverBound::V18)
            .create(dir.join("v18.h5"))
            .unwrap();
        f.new_dataset::<i32>()
            .shape([5, 4])
            .max_shape(&[None, Some(4)])
            .chunk(&[2, 2])
            .early_allocation()
            .fill_value(-3)
            .create("bt1")
            .unwrap()
            .extend(&[7, 4])
            .unwrap();
        f.close().unwrap();
    }
    py_run(
        &py,
        &dir,
        "from h5py import h5d, h5p, h5s, h5t\n\
         import shutil\n\
         with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   dcpl = h5p.create(h5p.DATASET_CREATE)\n\
         \x20   dcpl.set_chunk((2,))\n\
         \x20   dcpl.set_alloc_time(h5d.ALLOC_TIME_EARLY)\n\
         \x20   dcpl.set_fill_value(np.array(-3, dtype='<i4'))\n\
         \x20   d = h5d.create(f.id, b'ea', h5t.STD_I32LE, \
         h5s.create_simple((3,), (h5s.UNLIMITED,)), dcpl=dcpl)\n\
         \x20   d.write(h5s.ALL, h5s.ALL, np.arange(3, dtype='<i4'))\n\
         shutil.copy(ORIG, WORK)\n\
         with h5py.File(ORIG, 'a') as f:\n\
         \x20   f['ea'].resize((7,))\n",
    );
    let f = H5File::open_rw(dir.join("work.h5")).unwrap();
    f.dataset("ea").unwrap().extend(&[7]).unwrap();
    f.close().unwrap();
    let want: [(&str, &str, Vec<i32>, usize); 10] = [
        ("rust.h5", "implicit", vec![-3; 6], 3),
        ("rust.h5", "fa_z", vec![-3; 6], 3),
        ("rust.h5", "single", vec![-3; 4], 1),
        ("rust.h5", "single_z", vec![-3; 4], 1),
        ("rust.h5", "ea", vec![-3; 9], 5),
        ("rust.h5", "ea_z", vec![-3; 9], 5),
        ("rust.h5", "bt2", vec![-3; 15], 6),
        ("rust.h5", "ea_app", vec![1, 2, 3, -3, -3, -3], 3),
        ("rust.h5", "ea_wc", vec![5, 6, -3, -3], 2),
        ("v18.h5", "bt1", vec![-3; 28], 8),
    ];
    let mut check = String::from("from h5py import h5d\n");
    for (file, name, data, chunks) in &want {
        let r = H5File::open(dir.join(file)).unwrap();
        let d = r.dataset(name).unwrap();
        assert_eq!(d.alloc_time().unwrap(), AllocTime::Early, "{name}");
        assert_eq!(&d.read_raw::<i32>().unwrap(), data, "{name}");
        check += &format!(
            "with h5py.File(r'{}', 'r') as f:\n\
             \x20   d = f['{name}']\n\
             \x20   assert d.id.get_create_plist().get_alloc_time() == h5d.ALLOC_TIME_EARLY, '{name}'\n\
             \x20   assert d.id.get_num_chunks() == {chunks}, ('{name}', d.id.get_num_chunks())\n\
             \x20   assert d[...].ravel().tolist() == {data:?}, ('{name}', d[...])\n",
            dir.join(file).display()
        );
    }
    check += "with h5py.File(WORK, 'r') as f, h5py.File(ORIG, 'r') as o:\n\
              \x20   assert f['ea'].id.get_num_chunks() == o['ea'].id.get_num_chunks() == 4\n\
              \x20   assert f['ea'][...].tolist() == o['ea'][...].tolist() == [0, 1, 2, -3, -3, -3, -3]\n";
    py_run(&py, &dir, &check);
    std::fs::remove_dir_all(&dir).ok();
}
