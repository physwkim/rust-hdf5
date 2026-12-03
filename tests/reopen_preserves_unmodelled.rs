//! Reopen-rewrite parity: an object this writer cannot model must survive a
//! reopen exactly as the file already had it.
//!
//! `open_rw` rebuilds its registry by reading the file, and `close` rewrites
//! the root group — and every group — out of that registry. Anything the read
//! only half understood used to be rebuilt from the half it got: a dataset
//! whose datatype message did not decode came back as an empty *group*, and a
//! group whose links or attributes were in a fractal heap came back empty.
//! Fixtures come from h5py, as in `catalog_read_parity`.

const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

fn python() -> Option<&'static str> {
    static PY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PY.get_or_init(|| {
        let candidate = std::env::var("RUST_HDF5_TEST_PYTHON")
            .or_else(|_| std::env::var("RUST_HDF5_ORACLE_PYTHON"))
            .unwrap_or_else(|_| PINNED_PYTHON.to_string());
        if std::path::Path::new(&candidate).exists() {
            Some(candidate)
        } else {
            eprintln!("skipping h5py fixture test: {candidate} not present");
            None
        }
    })
    .as_deref()
}

/// A fresh directory per case: each holds the fixture and the copy the writer
/// reopens, so the two can be compared byte for byte afterwards.
fn tmp_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_reopen_{}_{}_{}",
        name,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("failed to create fixture directory");
    dir
}

/// Run `body` with `ORIG` and `WORK` bound to the two file paths. A failed
/// `assert` inside the script fails the test, and python's traceback reaches
/// test stderr.
fn py_run(py: &str, orig: &std::path::Path, work: &std::path::Path, body: &str) {
    let script = format!(
        "import h5py, numpy as np\nORIG = r'{}'\nWORK = r'{}'\n{}\n",
        orig.display(),
        work.display(),
        body
    );
    let status = std::process::Command::new(py)
        .arg("-c")
        .arg(&script)
        .status()
        .expect("failed to spawn python");
    assert!(status.success(), "python step failed");
}

/// The helper the comparisons share: every object named must be at the same
/// header address in both files, with the same header bytes.
const HEADER_IDENTITY: &str = "\
def header_bytes(path, name):\n\
\x20   with h5py.File(path, 'r') as f:\n\
\x20       info = h5py.h5o.get_info(f[name].id)\n\
\x20       addr, size = info.addr, info.hdr.space.total\n\
\x20   with open(path, 'rb') as fh:\n\
\x20       fh.seek(addr)\n\
\x20       return addr, fh.read(size)\n\
def assert_untouched(name):\n\
\x20   a = header_bytes(ORIG, name)\n\
\x20   b = header_bytes(WORK, name)\n\
\x20   assert a[0] == b[0], (name, 'moved', a[0], b[0])\n\
\x20   assert a[1] == b[1], (name, 'header rewritten')\n";

/// Reopen `work`, add one dataset, close. This is the whole of what a caller
/// has to do to make the rewrite happen.
fn reopen_and_add(work: &std::path::Path) {
    let file = rust_hdf5::H5File::open_rw(work).expect("open_rw");
    file.new_dataset::<i32>()
        .shape([2])
        .create("added")
        .expect("create")
        .write_raw(&[7i32, 8])
        .expect("write");
    file.close().expect("close");
}

/// Four objects this writer models as nothing: a dataset of a time type (a
/// datatype class this crate does not model), a dataset with an opaque
/// datatype, a dataset built on a committed type (its
/// datatype message is a *reference*, and decoding those bytes as a type
/// answers something else), and the committed type itself. All were rewritten
/// as empty groups, which orphaned their data and destroyed the type.
#[test]
fn an_object_the_writer_cannot_model_keeps_its_bytes_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("unmodelled");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "from h5py import h5d, h5s\n\
         with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n\
         \x20   f.create_dataset('opaque', data=np.arange(4, dtype='u1').view('V4'))\n\
         \x20   f.create_dataset('time', data=np.arange(4, dtype='<f4'))\n\
         \x20   f['t'] = np.dtype('<i4')\n\
         \x20   sid = h5s.create_simple((4,))\n\
         \x20   dsid = h5d.create(f.id, b'shared', f['t'].id, sid)\n\
         \x20   dsid.write(h5s.ALL, h5s.ALL, np.arange(4, dtype='<i4'))\n",
    );
    retype_floats_as_time(&orig, 1);
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f.keys()) == \
             ['added', 'opaque', 'plain', 'shared', 't', 'time'], sorted(f.keys())\n\
             \x20   assert isinstance(f['opaque'], h5py.Dataset), type(f['opaque'])\n\
             \x20   assert f['opaque'].dtype == np.dtype('V4'), f['opaque'].dtype\n\
             \x20   assert isinstance(f['t'], h5py.Datatype), type(f['t'])\n\
             \x20   assert f['t'].dtype == np.dtype('<i4'), f['t'].dtype\n\
             \x20   assert isinstance(f['shared'], h5py.Dataset), type(f['shared'])\n\
             \x20   assert list(f['shared'][...]) == [0, 1, 2, 3], list(f['shared'][...])\n\
             \x20   assert list(f['plain'][...]) == [0, 1, 2, 3]\n\
             \x20   assert list(f['added'][...]) == [7, 8]\n\
             for name in ('opaque', 't', 'shared', 'time'):\n\
             \x20   assert_untouched(name)\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A group with enough links moves them into a fractal heap. The rewrite once
/// emitted the group with the links it found as messages — none — and twenty
/// datasets left the file. The reopen now reads the heap back, so the group is
/// rewritten holding every child it had; what must never happen is a child
/// going missing, whichever of the two the writer does.
#[test]
fn a_group_whose_links_are_dense_keeps_its_children_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("dense_links");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   g = f.create_group('dense')\n\
         \x20   for i in range(20):\n\
         \x20       g.create_dataset('d%02d' % i, data=np.arange(2, dtype='<i4'))\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   names = sorted(f['dense'].keys())\n\
             \x20   assert names == ['d%02d' % i for i in range(20)], names\n\
             \x20   for i in range(20):\n\
             \x20       assert list(f['dense/d%02d' % i][...]) == [0, 1], i\n\
             \x20   assert list(f['added'][...]) == [7, 8]\n\
             assert_untouched('plain')\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The same for attributes: past the compact limit libhdf5 moves them into a
/// heap and writes no attribute messages at all, so a rewrite from the
/// messages alone emitted the group without them. The reopen reads the heap
/// back and writes the set out again — every name, every value.
#[test]
fn a_group_whose_attributes_are_dense_keeps_them_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("dense_attrs");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   g = f.create_group('g')\n\
         \x20   for i in range(12):\n\
         \x20       g.attrs['a%02d' % i] = np.int32(i)\n\
         \x20   g.create_dataset('inner', data=np.arange(3, dtype='<i4'))\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   names = sorted(f['g'].attrs.keys())\n\
             \x20   assert names == ['a%02d' % i for i in range(12)], names\n\
             \x20   for i in range(12):\n\
             \x20       assert f['g'].attrs['a%02d' % i] == i, i\n\
             \x20   assert list(f['g/inner'][...]) == [0, 1, 2]\n\
             \x20   assert list(f['added'][...]) == [7, 8]\n\
             assert_untouched('plain')\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Creation-order tracking writes the same attribute-info message while the
/// attributes are still messages. That is not dense storage, and treating it
/// as such would refuse a file this writer can rewrite in full.
#[test]
fn tracked_creation_order_is_not_dense_storage() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("track_order");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest', track_order=True) as f:\n\
         \x20   f.attrs['b'] = np.int32(1)\n\
         \x20   f.attrs['a'] = np.int32(2)\n\
         \x20   g = f.create_group('g')\n\
         \x20   g.attrs['z'] = np.int32(3)\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(WORK, 'r') as f:\n\
         \x20   assert sorted(f.attrs.keys()) == ['a', 'b'], sorted(f.attrs.keys())\n\
         \x20   assert sorted(f['g'].attrs.keys()) == ['z']\n\
         \x20   assert list(f['added'][...]) == [7, 8]\n",
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A root group whose attribute set does not read is modelled like any
/// other object: its links take an append while the set is carried as
/// stored, and a new attribute on it is refused, as libhdf5 1.14.6 and 2.0
/// open, append to and refuse it (H5Aint.c:302 at eeba6ab8). A session that
/// changes nothing leaves the file as it was.
///
/// What makes the set unreadable is a dense heap whose name index will not
/// read, made here by breaking the name index the attribute info message
/// points at.
#[test]
fn a_root_group_whose_attributes_do_not_read_takes_an_append() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("dense_root_attrs");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   for i in range(12):\n\
         \x20       f.attrs['r%02d' % i] = np.int32(i)\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    // The v2 B-tree header the root's attribute name index lives in. It sits
    // outside the object header, so this breaks the attribute set without
    // disturbing the checksum that guards the root's links.
    let mut raw = std::fs::read(&orig).unwrap();
    let hits: Vec<usize> = (0..raw.len() - 4)
        .filter(|&i| &raw[i..i + 4] == b"BTHD")
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "fixture must hold exactly one v2 B-tree, the attribute name index"
    );
    raw[hits[0]..hits[0] + 4].copy_from_slice(b"XXXX");
    std::fs::write(&orig, &raw).unwrap();
    std::fs::copy(&orig, &work).unwrap();

    rust_hdf5::H5File::open_rw(&work).unwrap().close().unwrap();
    assert_eq!(
        std::fs::read(&orig).unwrap(),
        std::fs::read(&work).unwrap(),
        "a session that changes nothing must not have written anything"
    );

    let file = rust_hdf5::H5File::open_rw(&work).unwrap();
    let err = file
        .root_group()
        .set_attr_numeric("new", &1i32)
        .unwrap_err()
        .to_string();
    assert!(err.contains("dense attribute storage"), "{err}");
    file.new_dataset::<i32>()
        .shape([2u64])
        .create("added")
        .unwrap()
        .write_raw(&[7i32, 8])
        .unwrap();
    file.close().unwrap();

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(WORK, 'r') as f:\n\
         \x20   assert sorted(f.keys()) == ['added', 'plain'], sorted(f.keys())\n\
         \x20   assert list(f['added'][...]) == [7, 8]\n\
         \x20   try:\n\
         \x20       list(f.attrs)\n\
         \x20       raise SystemExit('root attributes must still not read')\n\
         \x20   except Exception:\n\
         \x20       pass\n",
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The same fixture without the damage: dense root attributes are read back
/// out of the heap and written out again, so an append keeps every one of
/// them. This is the case the refusal above must *not* catch.
#[test]
fn dense_root_attributes_survive_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("dense_root_attrs_ok");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   for i in range(12):\n\
         \x20       f.attrs['r%02d' % i] = np.int32(i)\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(WORK, 'r') as f:\n\
         \x20   names = sorted(f.attrs.keys())\n\
         \x20   assert names == ['r%02d' % i for i in range(12)], names\n\
         \x20   for i in range(12):\n\
         \x20       assert f.attrs['r%02d' % i] == i, i\n\
         \x20   assert list(f['plain'][...]) == [0, 1, 2, 3]\n\
         \x20   assert list(f['added'][...]) == [7, 8]\n",
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Flip one byte of the first `sig` block in `path`, at `offset` bytes past
/// the signature. Every chunk-index block ends in a checksum over its own
/// bytes, so this is enough to make one unreadable while leaving the object
/// header — and the rest of the file — exactly as libhdf5 wrote it.
fn corrupt_block(path: &std::path::Path, sig: &[u8], offset: usize) {
    let mut data = std::fs::read(path).unwrap();
    let at = data
        .windows(sig.len())
        .position(|w| w == sig)
        .unwrap_or_else(|| panic!("{} not in fixture", String::from_utf8_lossy(sig)));
    data[at + offset] ^= 0xff;
    std::fs::write(path, data).unwrap();
}

/// A chunk index the reopen cannot read back is the same loss one message
/// down: the extensible-array index block was decoded with a fallback that
/// substituted an *empty* index, so the reopened dataset was registered
/// believing it had no chunks. Writing one chunk to it then rewrote the index
/// with that chunk alone and every chunk the file already held was stranded —
/// the blocks still in the file, nothing naming them.
#[test]
fn a_chunk_index_that_does_not_read_back_keeps_its_chunks_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("bad_chunk_index");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    // maxshape with exactly one unlimited dimension is what makes libhdf5
    // index the chunks with an extensible array.
    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f.create_dataset('ea', data=np.arange(8, dtype='<i4'), \
         maxshape=(None,), chunks=(2,))\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    corrupt_block(&orig, b"EAIB", 6);
    std::fs::copy(&orig, &work).unwrap();

    let file = rust_hdf5::H5File::open_rw(&work).expect("the rest of the file still opens");
    let why = match file.dataset_writer("ea") {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the writer must not hand out a dataset whose index it could not read"),
    };
    assert!(
        why.contains("ea") && why.contains("chunk index"),
        "the writer must say which object it kept and why: {why}"
    );
    file.new_dataset::<i32>()
        .shape([2])
        .create("added")
        .expect("create")
        .write_raw(&[7i32, 8])
        .expect("write");
    file.close().expect("close");

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             def block(path, sig, n):\n\
             \x20   data = open(path, 'rb').read()\n\
             \x20   i = data.find(sig)\n\
             \x20   assert i > 0, (path, sig)\n\
             \x20   return i, data[i:i + n]\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f.keys()) == ['added', 'ea', 'plain'], sorted(f.keys())\n\
             \x20   assert f['ea'].shape == (8,), f['ea'].shape\n\
             \x20   assert list(f['plain'][...]) == [0, 1, 2, 3]\n\
             \x20   assert list(f['added'][...]) == [7, 8]\n\
             assert_untouched('ea')\n\
             # header, then signature through the four chunk addresses.\n\
             assert block(ORIG, b'EAHD', 44) == block(WORK, b'EAHD', 44), 'array header moved'\n\
             assert block(ORIG, b'EAIB', 46) == block(WORK, b'EAIB', 46), 'index block rewritten'\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A virtual dataset whose mapping list does not decode is kept by its bytes:
/// rewritten from what did decode, it would name no sources at all.
#[test]
fn a_mapping_list_that_does_not_read_back_keeps_its_virtual_dataset_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("bad_mapping_list");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f['plain'] = np.arange(4, dtype='<i4')\n\
         \x20   lay = h5py.VirtualLayout(shape=(4,), dtype='<i4')\n\
         \x20   lay[:] = h5py.VirtualSource('.', 'plain', shape=(4,))\n\
         \x20   f.create_virtual_dataset('v', lay, fillvalue=-1)\n",
    );
    // The collection header and the object's own take 32 bytes; this is the
    // top byte of the list's entry count.
    corrupt_block(&orig, b"GCOL", 40);
    std::fs::copy(&orig, &work).unwrap();

    let file = rust_hdf5::H5File::open_rw(&work).expect("the rest of the file still opens");
    let why = match file.dataset_writer("v") {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the writer must not hand out a dataset whose mappings it could not read"),
    };
    assert!(
        why.contains("'v'") && why.contains("mapping list"),
        "the writer must say which object it kept and why: {why}"
    );
    file.new_dataset::<i32>()
        .shape([2])
        .create("added")
        .expect("create")
        .write_raw(&[7i32, 8])
        .expect("write");
    file.close().expect("close");

    py_run(
        py,
        &orig,
        &work,
        // Opening `v` loads its mapping list, so libhdf5 cannot open it
        // either: its header is found through the link instead.
        "def header(path):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       addr = f.id.links.get_info(b'v').u\n\
         \x20   data = open(path, 'rb').read()\n\
         \x20   flags = data[addr + 5]\n\
         \x20   p = addr + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)\n\
         \x20   n = 1 << (flags & 3)\n\
         \x20   return addr, data[addr:p + n + int.from_bytes(data[p:p + n], 'little') + 4]\n\
         with h5py.File(WORK, 'r') as f:\n\
         \x20   assert sorted(f.keys()) == ['added', 'plain', 'v'], sorted(f.keys())\n\
         \x20   assert list(f['plain'][...]) == [0, 1, 2, 3]\n\
         \x20   assert list(f['added'][...]) == [7, 8]\n\
         assert header(ORIG) == header(WORK), 'v moved or rewritten'\n",
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Rewrite every 4-byte float datatype message in `path` as a 32-bit
/// `H5T_TIME` type — a real libhdf5 class (H5Odtype.c:280-282 at eeba6ab8)
/// this crate names rather than models, and the only way to get an unmodelled
/// object into a fixture, since h5py cannot write one and every type it *can*
/// write decodes. The edit changes no length, the float's other property
/// bytes staying behind the time type's unread, so each version-2 object
/// header it lands in keeps its layout and needs only its checksum recomputed.
fn retype_floats_as_time(path: &std::path::Path, expected: usize) {
    let mut raw = std::fs::read(path).unwrap();
    // Version 1, class 1 (float), 4 bytes wide.
    let hits: Vec<usize> = (0..raw.len() - 8)
        .filter(|&i| {
            raw[i] == 0x11 && u32::from_le_bytes(raw[i + 4..i + 8].try_into().unwrap()) == 4
        })
        .collect();
    assert_eq!(
        hits.len(),
        expected,
        "fixture must hold exactly {expected} f32 datatype message(s)"
    );
    for at in &hits {
        raw[*at..*at + 4].copy_from_slice(&[0x12, 0, 0, 0]);
        raw[*at + 8..*at + 10].copy_from_slice(&[32, 0]);
    }
    rechecksum_headers(&mut raw, &hits);
    std::fs::write(path, &raw).unwrap();
}

/// Every version-2 object header chunk holding a byte at `edited`, given its
/// checksum again.
fn rechecksum_headers(raw: &mut [u8], edited: &[usize]) {
    let headers: Vec<usize> = (0..raw.len() - 4)
        .filter(|&i| &raw[i..i + 4] == b"OHDR")
        .collect();
    for start in headers {
        if raw[start + 4] != 2 {
            continue;
        }
        let flags = raw[start + 5];
        let mut pos = start + 6;
        if flags & 0x20 != 0 {
            pos += 16; // access/modification/change/birth times
        }
        if flags & 0x10 != 0 {
            pos += 4; // max compact / min dense
        }
        let size_len = 1usize << (flags & 0x03);
        let mut chunk0 = 0u64;
        for (i, b) in raw[pos..pos + size_len].iter().enumerate() {
            chunk0 |= (*b as u64) << (8 * i);
        }
        pos += size_len;
        let end = pos + chunk0 as usize;
        if !edited.iter().any(|&at| (pos..end).contains(&at)) {
            continue;
        }
        let cksum = rust_hdf5::format::checksum::checksum_metadata(&raw[start..end]);
        raw[end..end + 4].copy_from_slice(&cksum.to_le_bytes());
    }
}

/// Give the attribute message named `name` a version libhdf5 never wrote, so
/// it does not decode and the object it hangs on is kept by its bytes.
fn break_attribute(path: &std::path::Path, name: &[u8]) {
    let mut raw = std::fs::read(path).unwrap();
    let pos = raw.windows(name.len()).position(|w| w == name).unwrap();
    // The name follows 8 bytes of a version-1 message, 9 of a version-3 one.
    let at = if raw[pos - 8] == 1 { pos - 8 } else { pos - 9 };
    assert!(matches!(raw[at], 1 | 3), "attribute version {}", raw[at]);
    raw[at] = 9;
    rechecksum_headers(&mut raw, &[at]);
    std::fs::write(path, &raw).unwrap();
}

/// Creation-order *values*, not just the tracking flags: a group written with
/// `H5P_CRT_ORDER_TRACKED` records the index each link was created with, and
/// h5py iterating in creation order reads them back. A rewrite that re-stamps
/// them with discovery order returns the same names in a different order.
#[test]
fn link_creation_order_values_survive_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("corder_values");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    // Creation order deliberately unlike name order, so the two are telling
    // apart at all.
    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest', track_order=True) as f:\n\
         \x20   g = f.create_group('g', track_order=True)\n\
         \x20   for name in ('zeta', 'alpha', 'mid'):\n\
         \x20       g.create_dataset(name, data=np.arange(2, dtype='<i4'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(WORK, 'r') as f:\n\
         \x20   order = list(f['g'].keys())\n\
         \x20   assert sorted(order) == ['alpha', 'mid', 'zeta'], order\n\
         \x20   print('CREATION ORDER:', order)\n",
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The same for attribute creation order, on a set past the compact limit so
/// it is in dense storage. The reopen reads the set back through the hashed
/// name index — an order that has nothing to do with creation — so the index
/// each attribute carries has to come out of the file with it, not from the
/// position the walk put it in. `H5Aget_info` reports the values themselves,
/// so both the order and the numbers are checked, along with the `max_corder`
/// that must stay one past the largest of them.
#[test]
fn dense_attribute_creation_order_values_survive_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("corder_attrs");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    let created = "['a%02d' % i for i in (7, 3, 11, 0, 5, 9, 1, 8, 4, 10, 2, 6)]";
    py_run(
        py,
        &orig,
        &work,
        &format!(
            "with h5py.File(ORIG, 'w', libver='latest', track_order=True) as f:\n\
             \x20   g = f.create_group('g', track_order=True)\n\
             \x20   for i in (7, 3, 11, 0, 5, 9, 1, 8, 4, 10, 2, 6):\n\
             \x20       g.attrs['a%02d' % i] = np.int32(i)\n\
             with h5py.File(ORIG, 'r') as f:\n\
             \x20   assert list(f['g'].attrs) == {created}, list(f['g'].attrs)\n"
        ),
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "def corders(path):\n\
             \x20   with h5py.File(path, 'r') as f:\n\
             \x20       gid = f['g'].id\n\
             \x20       info = [h5py.h5a.get_info(gid, name=n.encode()) \
             for n in sorted(f['g'].attrs)]\n\
             \x20       assert all(i.corder_valid for i in info), info\n\
             \x20       return {{n: i.corder for n, i in zip(sorted(f['g'].attrs), info)}}\n\
             expect = {{'a%02d' % v: k for k, v in \
             enumerate((7, 3, 11, 0, 5, 9, 1, 8, 4, 10, 2, 6))}}\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   order = list(f['g'].attrs)\n\
             \x20   assert sorted(order) == ['a%02d' % i for i in range(12)], order\n\
             \x20   for i in range(12):\n\
             \x20       assert f['g'].attrs['a%02d' % i] == i, i\n\
             \x20   assert order == {created}, order\n\
             assert corders(ORIG) == expect, corders(ORIG)\n\
             assert corders(WORK) == expect, corders(WORK)\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A preserved object still occupies its name. Asking for it by name says
/// what it is rather than reporting it absent, and creating something of that
/// name is refused — two link messages of one name in a group is an invalid
/// file, and the preserved one is written back on every rewrite.
///
/// The unmodelled object was opaque, then virtual, until each became
/// readable; it is now a time type, a class this crate does not model.
#[test]
fn a_preserved_object_is_named_by_the_writer_rather_than_reported_absent() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("preserved_name");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f.create_dataset('opaque', data=np.arange(4, dtype='<f4'))\n",
    );
    retype_floats_as_time(&orig, 1);
    std::fs::copy(&orig, &work).unwrap();

    let file = rust_hdf5::H5File::open_rw(&work).unwrap();
    let why = match file.dataset_writer("opaque") {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the writer must not hand out a preserved object"),
    };
    assert!(
        why.contains("opaque") && why.contains("does not decode"),
        "the writer must say why it will not open the object: {why}"
    );
    let taken = match file.new_dataset::<i32>().shape([1]).create("opaque") {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a preserved name must not be creatable"),
    };
    assert!(
        taken.contains("already exists"),
        "a preserved name is taken: {taken}"
    );
    // The listing carries it, so a caller can see the name at all.
    assert!(file
        .root_group()
        .link_names()
        .unwrap()
        .contains(&"opaque".to_string()));
    file.close().unwrap();

    std::fs::remove_dir_all(&dir).ok();
}

/// A version-3 data layout indexes its chunks with a version-1 B-tree, and a
/// compact layout keeps the data inside the message. Both rebuild now, so
/// what this pins is the two halves of that: the untouched one keeps its
/// header byte for byte, and the touched one comes back through the rebuild
/// with every element intact.
///
/// The failure this stands against is the one that made the version-3 layout
/// preserve-only in the first place: the reopen registered the dataset but
/// the rebuild had no arm for its layout, so the close rewrote the header as
/// *contiguous, unallocated* — the address the rebuild never filled in — and
/// setting one attribute zeroed all 64 elements with no error anywhere.
///
/// h5py at `libver='v108'` writes exactly that layout over a version-2
/// superblock; a classic file's chunked datasets are all of this shape.
#[test]
fn a_version_3_chunked_dataset_rebuilds_and_keeps_its_data_through_a_reopen() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("layout_v3");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "from h5py import h5d, h5s, h5p, h5t\n\
         with h5py.File(ORIG, 'w', libver=('v108', 'v108')) as f:\n\
         \x20   f.create_dataset('chunky', data=np.arange(64, dtype='<i4'), chunks=(8,))\n\
         \x20   dcpl = h5p.create(h5p.DATASET_CREATE)\n\
         \x20   dcpl.set_layout(h5d.COMPACT)\n\
         \x20   sid = h5s.create_simple((4,))\n\
         \x20   did = h5d.create(f.id, b'packed', h5t.STD_I32LE, sid, dcpl)\n\
         \x20   did.write(h5s.ALL, h5s.ALL, np.arange(4, dtype='<i4'))\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i4'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();
    reopen_touch_and_add(&work);

    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f.keys()) == ['added', 'chunky', 'packed', 'plain'], \
             sorted(f.keys())\n\
             \x20   assert list(f['chunky'][...]) == list(range(64)), list(f['chunky'][...])\n\
             \x20   assert list(f['packed'][...]) == [0, 1, 2, 3], list(f['packed'][...])\n\
             \x20   assert list(f['plain'][...]) == [0, 1, 2, 3]\n\
             \x20   assert list(f['added'][...]) == [7, 8]\n\
             \x20   assert f['chunky'].attrs['tag'] == 5, dict(f['chunky'].attrs)\n\
             \x20   assert f['chunky'].chunks == (8,), f['chunky'].chunks\n\
             assert_untouched('packed')\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Reopen `work`, set an attribute on `chunky` — which is what makes its
/// header stale, and therefore rewritten — add one dataset, close.
fn reopen_touch_and_add(work: &std::path::Path) {
    let file = rust_hdf5::H5File::open_rw(work).expect("open_rw");
    assert!(
        file.dataset_names()
            .unwrap()
            .contains(&"chunky".to_string()),
        "a rebuilt dataset is in the registry, so it is listed: {:?}",
        file.dataset_names()
    );
    let chunky = file
        .dataset_writer("chunky")
        .expect("a version-3-layout dataset rebuilds, so it opens for writing");
    chunky
        .new_attr::<i32>()
        .shape(())
        .create("tag")
        .expect("create attr")
        .write_numeric(&5i32)
        .expect("write attr");
    file.new_dataset::<i32>()
        .shape([2])
        .create("added")
        .expect("create")
        .write_raw(&[7i32, 8])
        .expect("write");
    file.close().expect("close");
}

/// A writer that has just reopened a file names the committed datatypes it
/// already held, as a reader of the same file does, and a header whose count
/// did not change keeps its bytes.
#[test]
fn a_reopened_committed_datatype_is_named_in_write_mode() {
    let Some(py) = python() else { return };
    let dir = tmp_dir("named_type_reopen");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));

    py_run(
        py,
        &orig,
        &work,
        "with h5py.File(ORIG, 'w', libver='latest') as f:\n\
         \x20   f['t'] = np.dtype('<i4')\n\
         \x20   g = f.create_group('types')\n\
         \x20   g['lonely'] = np.dtype('<f8')\n\
         \x20   f.create_dataset('plain', data=np.arange(4, dtype='<i2'))\n",
    );
    std::fs::copy(&orig, &work).unwrap();

    // What a reader of the same file answers, first: the two lists must agree.
    let mut read_names = rust_hdf5::H5File::open(&orig)
        .unwrap()
        .named_datatype_names()
        .unwrap();
    read_names.sort();
    assert_eq!(
        read_names,
        vec!["t".to_string(), "types/lonely".to_string()]
    );

    let file = rust_hdf5::H5File::open_rw(&work).unwrap();
    let mut names = file.named_datatype_names().unwrap();
    names.sort();
    assert_eq!(
        names,
        vec!["t".to_string(), "types/lonely".to_string()],
        "a reopen must name the types the file already held"
    );
    // Group-scoped listings answer from the same source.
    assert_eq!(
        file.root_group().named_datatype_names().unwrap(),
        vec!["t".to_string()]
    );
    assert_eq!(
        file.root_group()
            .group("types")
            .unwrap()
            .named_datatype_names()
            .unwrap(),
        vec!["lonely".to_string()]
    );
    // A dataset is not one of them, whether or not the writer could model it.
    assert!(!names.contains(&"plain".to_string()));

    // One committed in this session joins them, in one list.
    file.commit_datatype("fresh", rust_hdf5::DatatypeMessage::u8_type())
        .unwrap();
    let mut both = file.named_datatype_names().unwrap();
    both.sort();
    assert_eq!(
        both,
        vec![
            "fresh".to_string(),
            "t".to_string(),
            "types/lonely".to_string()
        ]
    );
    file.close().unwrap();

    // And the two carried types are still exactly where they were.
    py_run(
        py,
        &orig,
        &work,
        &format!(
            "{HEADER_IDENTITY}\
             for name in ('t', 'types/lonely'):\n\
             \x20   assert_untouched(name)\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert isinstance(f['fresh'], h5py.Datatype), type(f['fresh'])\n\
             \x20   assert f['fresh'].dtype == np.dtype('u1'), f['fresh'].dtype\n"
        ),
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A dataset sharing a committed type counts in the type's reference count
/// (`H5O__shared_link_adj`), so a reopen that adds or drops a sharer, or a
/// group holding a link to the type, moves the count its header holds — in
/// either header version, for an unnamed type as for a named one.
#[test]
fn a_reopened_committed_datatype_counts_its_sharers() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir(&format!("type_count_{libver}"));
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "with h5py.File(ORIG, 'w', libver=('{libver}', 'latest')) as f:\n\
                 \x20   f['t'] = np.dtype('<i4')\n\
                 \x20   f.create_dataset('d', data=np.arange(3, dtype='<i4'), dtype=f['t'])\n\
                 \x20   f.create_group('g')['u'] = np.dtype('<f8')\n\
                 \x20   f['g/t2'] = f['t']\n\
                 \x20   f.create_dataset('v', data=np.ones(2), dtype=f['g/u'])\n\
                 \x20   f['anon'] = np.dtype('<i2')\n\
                 \x20   f.create_dataset('a', data=np.arange(2, dtype='<i2'), dtype=f['anon'])\n\
                 \x20   del f['anon']\n"
            ),
        );
        std::fs::copy(&orig, &work).unwrap();

        let file = rust_hdf5::H5File::open_rw(&work).unwrap();
        file.new_dataset::<i32>()
            .committed_type("t")
            .shape([2])
            .create("e")
            .unwrap()
            .write_raw(&[7i32, 8])
            .unwrap();
        file.delete_group("g").unwrap();
        file.close().unwrap();

        py_run(
            py,
            &orig,
            &work,
            "def type_info(path, name):\n\
             \x20   with h5py.File(path, 'r') as f:\n\
             \x20       tid = f[name].id.get_type()\n\
             \x20       assert tid.committed(), name\n\
             \x20       i = h5py.h5o.get_info(tid)\n\
             \x20       return i.addr, i.rc\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert 'g' not in f\n\
             \x20   assert f['d'][()].tolist() == [0, 1, 2]\n\
             \x20   assert f['e'][()].tolist() == [7, 8]\n\
             \x20   assert f['v'][()].tolist() == [1.0, 1.0]\n\
             \x20   assert f['a'][()].tolist() == [0, 1]\n\
             \x20   t = h5py.h5o.get_info(f['t'].id)\n\
             for name, rc in (('d', 3), ('e', 3), ('v', 1), ('a', 1)):\n\
             \x20   addr, got = type_info(WORK, name)\n\
             \x20   assert got == rc, (name, got, rc)\n\
             for name in ('d', 'v', 'a'):\n\
             \x20   assert type_info(WORK, name)[0] == type_info(ORIG, name)[0], name\n\
             assert type_info(WORK, 'e')[0] == t.addr\n",
        );

        let file = rust_hdf5::H5File::open_rw(&work).unwrap();
        for name in ["d", "e", "a"] {
            file.delete_dataset(name).unwrap();
        }
        file.close().unwrap();

        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f) == ['t', 'v'], sorted(f)\n\
             \x20   assert h5py.h5o.get_info(f['t'].id).rc == 1\n\
             \x20   assert h5py.h5o.get_info(f['v'].id.get_type()).rc == 1\n\
             \x20   assert f['v'][()].tolist() == [1.0, 1.0]\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// An attribute built on a committed type stores a pointer to it and counts in
/// its reference count (`H5O__attr_link`), compact or dense, on the root, a
/// group or a dataset, and for a type no link names. A reopen rewrites every
/// such attribute still pointing at its type, and dropping the objects that
/// hold some drops their share of the count.
#[test]
fn a_reopened_committed_datatype_counts_the_attributes_built_on_it() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir(&format!("type_attr_count_{libver}"));
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "with h5py.File(ORIG, 'w', libver=('{libver}', 'latest')) as f:\n\
                 \x20   f['t'] = np.dtype('<i4')\n\
                 \x20   t = f['t']\n\
                 \x20   f.create_dataset('d', data=np.arange(4)).attrs.create('a', [1, 2, 3], dtype=t)\n\
                 \x20   e = f.create_dataset('e', data=np.arange(4))\n\
                 \x20   for i in range(10):\n\
                 \x20       e.attrs.create(f'p{{i}}', i, dtype=t)\n\
                 \x20   f.create_group('g').attrs.create('ga', 7, dtype=t)\n\
                 \x20   f.attrs.create('ra', 9, dtype=t)\n\
                 \x20   f['anon'] = np.dtype('<i2')\n\
                 \x20   f.attrs.create('an', 5, dtype=f['anon'])\n\
                 \x20   del f['anon']\n"
            ),
        );
        std::fs::copy(&orig, &work).unwrap();

        let file = rust_hdf5::H5File::open_rw(&work).unwrap();
        file.dataset("d")
            .unwrap()
            .new_attr::<i32>()
            .shape(())
            .create("extra")
            .unwrap()
            .write_numeric(&1i32)
            .unwrap();
        file.close().unwrap();

        py_run(
            py,
            &orig,
            &work,
            "def attr_types(path):\n\
             \x20   with h5py.File(path, 'r') as f:\n\
             \x20       out = {}\n\
             \x20       for obj, name in [(f['d'], 'a'), (f['e'], 'p3'), (f['g'], 'ga'), (f, 'ra'), (f, 'an')]:\n\
             \x20           tid = obj.attrs.get_id(name).get_type()\n\
             \x20           assert tid.committed(), (obj.name, name)\n\
             \x20           i = h5py.h5o.get_info(tid)\n\
             \x20           out[name] = (i.addr, i.rc)\n\
             \x20       return out\n\
             got, want = attr_types(WORK), attr_types(ORIG)\n\
             assert got == want, (got, want)\n\
             assert got['a'][1] == 14 and got['an'][1] == 1, got\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert f['d'].attrs['a'].tolist() == [1, 2, 3]\n\
             \x20   assert [int(f['e'].attrs[f'p{i}']) for i in range(10)] == list(range(10))\n\
             \x20   assert int(f['g'].attrs['ga']) == 7 and int(f.attrs['ra']) == 9\n\
             \x20   assert int(f.attrs['an']) == 5 and int(f['d'].attrs['extra']) == 1\n",
        );

        let file = rust_hdf5::H5File::open_rw(&work).unwrap();
        file.delete_dataset("e").unwrap();
        file.delete_group("g").unwrap();
        file.close().unwrap();

        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f) == ['d', 't'], sorted(f)\n\
             \x20   assert h5py.h5o.get_info(f['t'].id).rc == 3\n\
             \x20   assert f['d'].attrs.get_id('a').get_type().committed()\n\
             \x20   assert h5py.h5o.get_info(f.attrs.get_id('an').get_type()).rc == 1\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// libhdf5 writes a UTF-8 attribute name at message version 3 even in an
/// earliest-format file, since only version 3 has the character set byte, and
/// every attribute it creates by default as ASCII.
#[test]
fn an_attribute_keeps_its_name_character_set_through_a_reopen() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir(&format!("attr_cset_{libver}"));
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "import ctypes\n\
                 lib = next(l.split()[-1] for l in open('/proc/self/maps')\n\
                 \x20          if '/libhdf5' in l and 'libhdf5_' not in l.split('/')[-1])\n\
                 h5 = ctypes.CDLL(lib)\n\
                 i64 = ctypes.c_int64\n\
                 h5.H5Pcreate.restype = h5.H5Acreate2.restype = i64\n\
                 h5.H5Pcreate.argtypes = [i64]\n\
                 h5.H5Pset_char_encoding.argtypes = [i64, ctypes.c_int]\n\
                 h5.H5Acreate2.argtypes = [i64, ctypes.c_char_p, i64, i64, i64, i64]\n\
                 h5.H5Awrite.argtypes = [i64, i64, ctypes.c_void_p]\n\
                 h5.H5Aclose.argtypes = h5.H5Pclose.argtypes = [i64]\n\
                 with h5py.File(ORIG, 'w', libver=('{libver}', 'latest')) as f:\n\
                 \x20   d = f.create_dataset('d', data=np.arange(4))\n\
                 \x20   acpl = h5.H5Pcreate(i64.in_dll(h5, 'H5P_CLS_ATTRIBUTE_CREATE_ID_g').value)\n\
                 \x20   assert h5.H5Pset_char_encoding(acpl, 1) >= 0\n\
                 \x20   t = h5py.h5t.NATIVE_INT32\n\
                 \x20   space = h5py.h5s.create(h5py.h5s.SCALAR)\n\
                 \x20   aid = h5.H5Acreate2(d.id.id, b'u', t.id, space.id, acpl, 0)\n\
                 \x20   assert aid >= 0\n\
                 \x20   assert h5.H5Awrite(aid, t.id, ctypes.byref(ctypes.c_int32(7))) >= 0\n\
                 \x20   h5.H5Aclose(aid)\n\
                 \x20   h5.H5Pclose(acpl)\n\
                 \x20   d.attrs['plain'] = np.int32(3)\n"
            ),
        );
        std::fs::copy(&orig, &work).unwrap();

        let file = rust_hdf5::H5File::open_rw(&work).unwrap();
        file.dataset("d")
            .unwrap()
            .new_attr::<i32>()
            .shape(())
            .create("extra")
            .unwrap()
            .write_numeric(&1i32)
            .unwrap();
        file.close().unwrap();

        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r') as f:\n\
             \x20   d = f['d']\n\
             \x20   got = {k: (h5py.h5a.get_info(d.id, k.encode()).cset, int(d.attrs[k])) for k in d.attrs}\n\
             assert got == {'u': (1, 7), 'plain': (0, 3), 'extra': (0, 1)}, got\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The reference count a first sharer adds does not fit the version-2 header
/// this writer gave one datatype message, so the header spills into a
/// continuation chunk. Chunk 0 is never smaller than `H5O_MIN_SIZE`, which
/// leaves room for the message naming the continuation, so the header keeps
/// its address as libhdf5 keeps it, and references to it stay good.
#[test]
fn a_committed_datatype_its_first_sharer_outgrows_keeps_its_address() {
    let dir = tmp_dir("type_outgrows_header");
    let path = dir.join("f.h5");
    let file = rust_hdf5::H5File::options()
        .libver(rust_hdf5::LibverBound::V18)
        .create(&path)
        .unwrap();
    file.commit_datatype("t", rust_hdf5::DatatypeMessage::i32_type())
        .unwrap();
    file.close().unwrap();
    let addr = python().map(|py| {
        let out = std::process::Command::new(py)
            .arg("-c")
            .arg(format!(
                "import h5py\nwith h5py.File(r'{}', 'r') as f:\n    \
                 print(h5py.h5o.get_info(f['t'].id).addr)",
                path.display()
            ))
            .output()
            .expect("failed to spawn python");
        assert!(out.status.success(), "python step failed");
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    });

    let file = rust_hdf5::H5File::open_rw(&path).unwrap();
    file.new_dataset::<i32>()
        .committed_type("t")
        .shape([2])
        .create("e")
        .unwrap()
        .write_raw(&[7i32, 8])
        .unwrap();
    file.close().unwrap();

    let file = rust_hdf5::H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<i32>().unwrap(),
        [7, 8]
    );
    drop(file);
    if let (Some(py), Some(addr)) = (python(), addr) {
        py_run(
            py,
            &path,
            &path,
            &format!(
                "with h5py.File(WORK, 'r') as f:\n\
                 \x20   t = h5py.h5o.get_info(f['t'].id)\n\
                 \x20   assert t.addr == {addr}, t.addr\n\
                 \x20   tid = f['e'].id.get_type()\n\
                 \x20   assert tid.committed()\n\
                 \x20   assert h5py.h5o.get_info(tid).addr == t.addr\n\
                 \x20   assert t.rc == 2, t.rc\n\
                 \x20   assert f['e'][()].tolist() == [7, 8]\n"
            ),
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A link a reopen kept by its bytes lives in its group's header, so deleting
/// the group takes it out of the file. It must leave every answer the writer
/// gives by path along with it: the named-type listing, the link listing of a
/// group made again under the same name, and the name it would occupy there.
#[test]
fn a_kept_link_goes_with_its_deleted_group() {
    let dir = tmp_dir("kept_link_deleted_group");
    let path = dir.join("f.h5");
    {
        let file = rust_hdf5::H5File::create(&path).unwrap();
        let types = file.root_group().create_group("types").unwrap();
        file.commit_datatype("types/lonely", rust_hdf5::DatatypeMessage::u8_type())
            .unwrap();
        types.create_soft_link("s", "/nowhere").unwrap();
        file.close().unwrap();
    }

    let file = rust_hdf5::H5File::open_rw(&path).unwrap();
    assert_eq!(
        file.named_datatype_names().unwrap(),
        vec!["types/lonely".to_string()]
    );
    file.delete_group("types").unwrap();
    assert!(file.named_datatype_names().unwrap().is_empty());

    let types = file.root_group().create_group("types").unwrap();
    assert!(types.link_names().unwrap().is_empty());
    types.create_soft_link("s", "/elsewhere").unwrap();
    file.commit_datatype("types/lonely", rust_hdf5::DatatypeMessage::u8_type())
        .unwrap();
    file.close().unwrap();

    let file = rust_hdf5::H5File::open(&path).unwrap();
    let mut links = file
        .root_group()
        .group("types")
        .unwrap()
        .link_names()
        .unwrap();
    links.sort();
    assert_eq!(links, ["lonely", "s"]);
    drop(file);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The walk never entered the root as a group it had seen, so a link back to
/// it was registered as a new group holding a copy of the root's links. That
/// copy took the root's header address and the root moved elsewhere, leaving
/// the link naming a stale root and the classic file unreadable.
#[test]
fn a_link_to_the_root_still_names_the_root_after_a_reopen() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("root_link");
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "with h5py.File(ORIG, 'w', libver='{libver}') as f:\n\
                 \x20   f['d'] = np.arange(3, dtype='<i4')\n\
                 \x20   g = f.create_group('g')\n\
                 \x20   g['up'] = f['/']\n"
            ),
        );
        std::fs::copy(&orig, &work).unwrap();
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            let up = file.root_group().group("g/up").expect("g/up");
            assert_eq!(up.dataset_names().unwrap(), vec!["d".to_string()]);
            file.new_dataset::<i32>()
                .shape([1])
                .create("added")
                .unwrap()
                .write_raw(&[7i32])
                .unwrap();
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "def addr(path, name):\n\
             \x20   with h5py.File(path, 'r') as f:\n\
             \x20       return h5py.h5o.get_info(f[name].id).addr\n\
             assert addr(WORK, '/') == addr(ORIG, '/')\n\
             assert addr(WORK, 'g/up') == addr(WORK, '/')\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert h5py.h5o.get_info(f['/'].id).rc == 2\n\
             \x20   assert sorted(f['g/up']) == ['added', 'd', 'g'], sorted(f['g/up'])\n\
             with h5py.File(WORK, 'r+') as f:\n\
             \x20   del f['g/up']\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert h5py.h5o.get_info(f['/'].id).rc == 1\n\
             \x20   assert list(f['d'][...]) == [0, 1, 2]\n\
             \x20   assert list(f['added'][...]) == [7]\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `d` and group `kid`, each also linked from inside `pres`, a group whose
/// header gets a version this crate does not read, so the reopen keeps it by
/// its bytes. Nothing reading `d` or `kid` goes through it.
fn kept_group_fixture(py: &str, dir: &std::path::Path, libver: &str) -> std::path::PathBuf {
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
    py_run(
        py,
        &orig,
        &work,
        &format!(
            "with h5py.File(ORIG, 'w', libver='{libver}') as f:\n\
             \x20   f['d'] = np.arange(3, dtype='<i4')\n\
             \x20   f.create_group('kid')\n\
             \x20   p = f.create_group('pres')\n\
             \x20   p['alias'] = f['d']\n\
             \x20   p['kid'] = f['kid']\n\
             \x20   at = h5py.h5o.get_info(p.id).addr\n\
             raw = bytearray(open(ORIG, 'rb').read())\n\
             v = at + (4 if raw[at:at + 4] == b'OHDR' else 0)\n\
             assert raw[v] in (1, 2), raw[v]\n\
             raw[v] = 9\n\
             open(ORIG, 'wb').write(raw)\n"
        ),
    );
    std::fs::copy(&orig, &work).unwrap();
    work
}

/// A header's stored count includes links inside groups the reopen keeps by
/// their bytes. Rewritten from the links it registered, a dataset or group
/// named from such a group came back counted once, so deleting its other name
/// would free an object the kept group still names.
#[test]
fn links_inside_a_group_kept_by_its_bytes_stay_counted() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("unseen_links");
        let work = kept_group_fixture(py, &dir, libver);
        let orig = dir.join("orig.h5");
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            file.dataset("d")
                .unwrap()
                .new_attr::<i32>()
                .shape(())
                .create("touched")
                .unwrap()
                .write_numeric(&5i32)
                .unwrap();
            file.root_group()
                .group("kid")
                .unwrap()
                .set_attr_string("touched", "y")
                .unwrap();
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r') as f:\n\
             \x20   assert f['d'].attrs['touched'] == 5\n\
             \x20   assert f['kid'].attrs['touched'] == b'y' or f['kid'].attrs['touched'] == 'y'\n\
             \x20   assert h5py.h5o.get_info(f['d'].id).rc == 2, h5py.h5o.get_info(f['d'].id).rc\n\
             \x20   assert h5py.h5o.get_info(f['kid'].id).rc == 2, h5py.h5o.get_info(f['kid'].id).rc\n\
             \x20   assert list(f['d'][...]) == [0, 1, 2]\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The same links hold what they name: once its last name this writer sees
/// is gone, `d` or `kid` stays where it is, counted once by the kept group's
/// link, as libhdf5's own delete leaves it (`H5O__link_oh`, H5Oint.c:836-852
/// at eeba6ab8). A delete another registered link survives is still a rename.
#[test]
fn a_delete_keeps_an_object_a_kept_group_links() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("unseen_delete");
        let work = kept_group_fixture(py, &dir, libver);
        let orig = dir.join("orig.h5");
        py_run(
            py,
            &orig,
            &work,
            "for path in (ORIG, WORK):\n\
             \x20   with h5py.File(path, 'r+') as f:\n\
             \x20       refs = [f['d'].ref, f['kid'].ref]\n\
             \x20       f.attrs.create('refs', refs, dtype=h5py.ref_dtype)\n",
        );
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            file.root_group().link("d2", "d").expect("link d2");
            file.delete_dataset("d").expect("a rename to d2");
            file.delete_dataset("d2").expect("delete d2");
            file.delete_group("kid").expect("delete kid");
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(ORIG, 'r+') as f:\n\
             \x20   f['d2'] = f['d']\n\
             \x20   del f['d']\n\
             \x20   del f['d2']\n\
             \x20   del f['kid']\n\
             def answers(path):\n\
             \x20   with h5py.File(path, 'r') as f:\n\
             \x20       d, kid = (f[r] for r in f.attrs['refs'])\n\
             \x20       infos = [h5py.h5o.get_info(o.id) for o in (d, kid)]\n\
             \x20       return sorted(f.keys()), d[...].tolist(), [(i.rc, i.addr) for i in infos]\n\
             got, want = answers(WORK), answers(ORIG)\n\
             assert got == want, (got, want)\n\
             assert want[1] == [0, 1, 2] and [rc for rc, _ in want[2]] == [1, 1], want\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Every call that names the kept group `pres`, or a path inside it, says the
/// group is kept by its bytes. The group and its links are in the file, so
/// "not found" would send the caller looking for a mistake in the name.
#[test]
fn a_path_into_a_kept_group_is_refused_as_kept_not_reported_absent() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("kept_paths");
        let work = kept_group_fixture(py, &dir, libver);
        let orig = dir.join("orig.h5");
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            let root = file.root_group();
            let calls = [
                ("create_group", file.create_group("pres/new").err()),
                (
                    "create_dataset",
                    file.new_dataset::<i32>()
                        .shape([1])
                        .create("pres/new")
                        .err(),
                ),
                ("link", root.link("alias2", "pres/alias").err()),
                ("delete_dataset", file.delete_dataset("pres/alias").err()),
                ("delete_group", file.delete_group("pres").err()),
                ("delete_group inside", file.delete_group("pres/kid").err()),
                ("delete_link", file.delete_link("pres/alias").err()),
                (
                    "object reference",
                    file.set_attr_object_reference("r", "pres/alias").err(),
                ),
            ];
            for (call, err) in calls {
                let msg = err
                    .unwrap_or_else(|| panic!("{libver} {call}: must be refused"))
                    .to_string();
                assert!(
                    msg.contains("kept exactly as it found it"),
                    "{libver} {call}: {msg}"
                );
            }
            // A read answers as a read-only open does.
            let ro = rust_hdf5::H5File::open(&orig).unwrap();
            assert_eq!(
                root.link_class("pres/alias").map_err(|e| e.to_string()),
                ro.root_group()
                    .link_class("pres/alias")
                    .map_err(|e| e.to_string()),
                "{libver} link_class"
            );
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r') as f:\n\
             \x20   assert sorted(f.keys()) == ['d', 'kid', 'pres'], list(f.keys())\n\
             \x20   assert 'r' not in f.attrs\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `H5Pset_attr_phase_change` values live in the version-2 header prefix.
/// A rewrite that dropped them put the object back on 8/6: libhdf5 then reads
/// different values from `get_attr_phase_change`, and the rewrite spilled or
/// kept attributes by thresholds the object never had.
#[test]
fn attribute_phase_change_values_survive_a_reopen() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("attr_phase_change");
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "from h5py import h5p, h5f, h5d, h5g, h5t, h5s\n\
                 fapl = h5p.create(h5p.FILE_ACCESS)\n\
                 fapl.set_libver_bounds(h5f.LIBVER_{}, h5f.LIBVER_LATEST)\n\
                 fid = h5f.create(ORIG.encode(), h5f.ACC_TRUNC, fapl=fapl)\n\
                 dcpl = h5p.create(h5p.DATASET_CREATE)\n\
                 dcpl.set_attr_phase_change(20, 10)\n\
                 dcpl.set_attr_creation_order(h5p.CRT_ORDER_TRACKED)\n\
                 h5d.create(fid, b'd', h5t.STD_I32LE, h5s.create_simple((3,)), dcpl=dcpl).close()\n\
                 gcpl = h5p.create(h5p.GROUP_CREATE)\n\
                 gcpl.set_attr_phase_change(0, 0)\n\
                 gcpl.set_attr_creation_order(h5p.CRT_ORDER_TRACKED)\n\
                 h5g.create(fid, b'g', gcpl=gcpl).close()\n\
                 fid.close()\n\
                 with h5py.File(ORIG, 'r+') as f:\n\
                 \x20   for i in range(12):\n\
                 \x20       f['d'].attrs['a%02d' % i] = np.int32(i)\n\
                 \x20   f['g'].attrs['x'] = np.int32(1)\n\
                 \x20   f['d'][...] = [0, 1, 2]\n",
                libver.to_uppercase()
            ),
        );
        std::fs::copy(&orig, &work).unwrap();
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            let d = file.dataset("d").unwrap();
            d.new_attr::<i32>()
                .shape(())
                .create("touched")
                .unwrap()
                .write_numeric(&5i32)
                .unwrap();
            let g = file.root_group().group("g").unwrap();
            g.set_attr_string("touched", "y").unwrap();
            assert_eq!(
                d.attr_storage().unwrap(),
                rust_hdf5::AttributeStorage::Compact,
                "{libver}"
            );
            assert_eq!(
                g.attr_storage().unwrap(),
                rust_hdf5::AttributeStorage::Dense,
                "{libver}"
            );
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "with h5py.File(WORK, 'r+') as f:\n\
             \x20   d, g = f['d'], f['g']\n\
             \x20   assert d.id.get_create_plist().get_attr_phase_change() == (20, 10)\n\
             \x20   assert g.id.get_create_plist().get_attr_phase_change() == (0, 0)\n\
             \x20   assert h5py.h5o.get_info(d.id).meta_size.attr.heap_size == 0\n\
             \x20   assert h5py.h5o.get_info(g.id).meta_size.attr.heap_size > 0\n\
             \x20   assert sorted(d.attrs) == ['a%02d' % i for i in range(12)] + ['touched']\n\
             \x20   assert sorted(g.attrs) == ['touched', 'x']\n\
             \x20   assert list(d[...]) == [0, 1, 2]\n\
             \x20   d.attrs['more'] = np.int32(1)\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert len(f['d'].attrs) == 14\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// A group's Group Info message holds its link phase change and its link
/// estimates. The rewrite emitted a default message in its place, so libhdf5
/// read 8/6 and 4/8 back, and the rewrite spilled or kept links by thresholds
/// the group never had. Tracking link creation order is what gives a group
/// made at the earliest bound a Group Info message at all.
#[test]
fn group_info_values_survive_a_reopen() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let dir = tmp_dir("group_info");
        let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
        py_run(
            py,
            &orig,
            &work,
            &format!(
                "import ctypes, glob, os, sys\n\
                 from h5py import h5p, h5f, h5g\n\
                 so = sorted(glob.glob(os.path.join(sys.prefix, 'lib', 'libhdf5.so.*'))) or sorted(\n\
                 \x20   glob.glob(os.path.join(os.path.dirname(h5py.__file__), '..', 'h5py.libs', 'libhdf5-*.so*')))\n\
                 if not so:\n\
                 \x20   raise SystemExit(0)\n\
                 h5 = ctypes.CDLL(so[0])\n\
                 h5.H5Pset_link_phase_change.argtypes = [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint]\n\
                 h5.H5Pset_est_link_info.argtypes = [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint]\n\
                 fapl = h5p.create(h5p.FILE_ACCESS)\n\
                 fapl.set_libver_bounds(h5f.LIBVER_{}, h5f.LIBVER_LATEST)\n\
                 fid = h5f.create(ORIG.encode(), h5f.ACC_TRUNC, fapl=fapl)\n\
                 for name, phase, est in [(b'g', (20, 10), (30, 40)), (b'h', (2, 1), (2, 3))]:\n\
                 \x20   gcpl = h5p.create(h5p.GROUP_CREATE)\n\
                 \x20   assert h5.H5Pset_link_phase_change(gcpl.id, *phase) >= 0\n\
                 \x20   assert h5.H5Pset_est_link_info(gcpl.id, *est) >= 0\n\
                 \x20   gcpl.set_link_creation_order(h5p.CRT_ORDER_TRACKED)\n\
                 \x20   h5g.create(fid, name, gcpl=gcpl).close()\n\
                 fid.close()\n\
                 with h5py.File(ORIG, 'r+') as f:\n\
                 \x20   for i in range(12):\n\
                 \x20       f['g'].create_group('c%02d' % i)\n\
                 \x20   for i in range(2):\n\
                 \x20       f['h'].create_group('c%02d' % i)\n",
                libver.to_uppercase()
            ),
        );
        if !orig.exists() {
            eprintln!(
                "skipping the libhdf5 C API check: no libhdf5 shared library in {py}'s install"
            );
            return;
        }
        std::fs::copy(&orig, &work).unwrap();
        {
            let file = rust_hdf5::H5File::open_rw(&work).expect("open_rw");
            let root = file.root_group();
            let (g, h) = (root.group("g").unwrap(), root.group("h").unwrap());
            g.create_group("added").unwrap();
            h.create_group("added").unwrap();
            assert_eq!(
                g.link_storage().unwrap(),
                rust_hdf5::LinkStorage::Compact,
                "{libver}"
            );
            assert_eq!(
                h.link_storage().unwrap(),
                rust_hdf5::LinkStorage::Dense,
                "{libver}"
            );
            file.close().unwrap();
        }
        py_run(
            py,
            &orig,
            &work,
            "import ctypes, glob, os, sys\n\
             so = sorted(glob.glob(os.path.join(sys.prefix, 'lib', 'libhdf5.so.*'))) or sorted(\n\
             \x20   glob.glob(os.path.join(os.path.dirname(h5py.__file__), '..', 'h5py.libs', 'libhdf5-*.so*')))\n\
             h5 = ctypes.CDLL(so[0])\n\
             def ginfo(g):\n\
             \x20   cp = g.id.get_create_plist()\n\
             \x20   v = [ctypes.c_uint() for _ in range(4)]\n\
             \x20   assert h5.H5Pget_link_phase_change(ctypes.c_int64(cp.id), ctypes.byref(v[0]), ctypes.byref(v[1])) >= 0\n\
             \x20   assert h5.H5Pget_est_link_info(ctypes.c_int64(cp.id), ctypes.byref(v[2]), ctypes.byref(v[3])) >= 0\n\
             \x20   return tuple(x.value for x in v)\n\
             with h5py.File(WORK, 'r+') as f:\n\
             \x20   g, h = f['g'], f['h']\n\
             \x20   assert ginfo(g) == (20, 10, 30, 40), ginfo(g)\n\
             \x20   assert ginfo(h) == (2, 1, 2, 3), ginfo(h)\n\
             \x20   assert h5py.h5o.get_info(g.id).meta_size.obj.heap_size == 0\n\
             \x20   assert h5py.h5o.get_info(h.id).meta_size.obj.heap_size > 0\n\
             \x20   assert sorted(g) == sorted(['added'] + ['c%02d' % i for i in range(12)])\n\
             \x20   assert sorted(h) == ['added', 'c00', 'c01']\n\
             \x20   g.create_group('more')\n\
             with h5py.File(WORK, 'r') as f:\n\
             \x20   assert len(f['g']) == 14\n",
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// A dataset of a time type and a second link to it, a group whose header
/// does not load and a second link to it, both in "h", a group and a dataset
/// each with an attribute that does not decode, a dataset and a committed
/// type: every way the reopen keeps an object by its bytes, and two it does
/// not.
fn kept_objects_fixture(py: &str, libver: &str) -> std::path::PathBuf {
    let dir = tmp_dir("kept_objects");
    let (orig, work) = (dir.join("orig.h5"), dir.join("work.h5"));
    py_run(
        py,
        &orig,
        &work,
        &format!(
            "with h5py.File(ORIG, 'w', libver='{libver}') as f:\n\
             \x20   f['time'] = np.arange(4, dtype='<f4')\n\
             \x20   f['time2'] = f['time']\n\
             \x20   f['d'] = np.arange(3, dtype='<i4')\n\
             \x20   f.create_group('gattr').attrs['zq_bad'] = np.int32(1)\n\
             \x20   f['dattr'] = np.arange(2, dtype='<i4')\n\
             \x20   f['dattr'].attrs['zq_bad2'] = np.int32(1)\n\
             \x20   p = f.create_group('h/pres')\n\
             \x20   f['h/pres2'] = p\n\
             \x20   f['t'] = np.dtype('<i4')\n\
             \x20   at = h5py.h5o.get_info(p.id).addr\n\
             raw = bytearray(open(ORIG, 'rb').read())\n\
             v = at + (4 if raw[at:at + 4] == b'OHDR' else 0)\n\
             raw[v] = 9\n\
             open(ORIG, 'wb').write(raw)\n"
        ),
    );
    retype_floats_as_time(&orig, 1);
    break_attribute(&orig, b"zq_bad\0");
    break_attribute(&orig, b"zq_bad2");
    std::fs::copy(&orig, &work).unwrap();
    work
}

/// A write session lists what the reopen keeps by its bytes where the reader
/// does: a dataset it cannot decode among the datasets, a group whose
/// attribute does not decode among the groups, and an object whose header
/// does not load among the names, while a listing that tells each link's
/// kind fails at it, as `H5Ovisit` does.
#[test]
fn a_write_session_lists_objects_kept_by_their_bytes() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let work = kept_objects_fixture(py, libver);
        let listing = |f: &rust_hdf5::H5File| {
            let root = f.root_group();
            let mut datasets = root.dataset_names().unwrap();
            datasets.sort();
            let h = root.group("h").unwrap();
            (
                root.link_names().unwrap(),
                root.group_names().unwrap(),
                datasets,
                root.named_datatype_names().unwrap(),
                h.link_names().unwrap(),
                h.dataset_names().is_err(),
                f.dataset_names().is_err(),
            )
        };
        let read = listing(&rust_hdf5::H5File::open(&work).unwrap());
        assert_eq!(read.1, ["gattr", "h"], "{libver}");
        assert_eq!(read.2, ["d", "dattr", "time", "time2"], "{libver}");
        assert_eq!(read.4, ["pres", "pres2"], "{libver}");
        assert!(read.5 && read.6, "{libver}");
        let rw = rust_hdf5::H5File::open_rw(&work).unwrap();
        assert_eq!(listing(&rw), read, "{libver}");
    }
}

/// Every dataset a file lists either opens or has a reason it does not, and
/// opening it fails with that reason, in a write session as in a read; so
/// does an object whose header does not load, which no listing of kinds
/// lists.
#[test]
fn a_listed_dataset_that_does_not_open_says_why() {
    let Some(py) = python() else { return };
    for libver in ["earliest", "latest"] {
        let work = kept_objects_fixture(py, libver);
        for rw in [false, true] {
            let file = if rw {
                rust_hdf5::H5File::open_rw(&work).unwrap()
            } else {
                rust_hdf5::H5File::open(&work).unwrap()
            };
            let root = file.root_group();
            let mut refused = Vec::new();
            for name in root.dataset_names().unwrap() {
                let reason = root.unreadable_reason(&name).unwrap();
                match (file.dataset(&name), &reason) {
                    (Ok(_), None) => {}
                    (Err(rust_hdf5::Hdf5Error::Unsupported(e)), Some(why)) => {
                        assert!(e.contains(why.as_str()), "{libver} rw={rw} {name}: {e}");
                        refused.push(name);
                    }
                    (opened, _) => panic!(
                        "{libver} rw={rw} {name}: opened {:?}, reason {reason:?}",
                        opened.err()
                    ),
                }
            }
            refused.sort();
            assert_eq!(refused, ["time", "time2"], "{libver} rw={rw}");
            let h = root.group("h").unwrap();
            for name in ["pres", "pres2"] {
                let why = h.unreadable_reason(name).unwrap().unwrap();
                match file.dataset(&format!("h/{name}")) {
                    Err(rust_hdf5::Hdf5Error::Unsupported(e)) => {
                        assert!(e.contains(&why), "{libver} rw={rw} {name}: {e}")
                    }
                    other => panic!("{libver} rw={rw} {name}: {:?}", other.err()),
                }
            }
            assert_eq!(root.unreadable_reason("gattr").unwrap(), None);
        }
    }
}
