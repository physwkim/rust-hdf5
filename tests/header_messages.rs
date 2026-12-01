//! libhdf5 reads the first message of each type that holds one value per
//! object (`H5O_msg_read_oh`) and never decodes a later copy, and keeps every
//! message it does not touch when it rewrites a header. Each fixture is an
//! h5py file whose version-1 header gets a message spliced into the NIL space
//! libhdf5 left at its end.

use rust_hdf5::H5File;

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

fn tmp_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_header_messages_{}_{}_{}",
        name,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn py(py: &str, body: &str) -> String {
    let out = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(format!("import h5py, numpy as np, struct\n{body}\n"))
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "python step failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// `splice(path, name, msg_type, flags, body)`: put one message into the
/// first NIL message of `name`'s version-1 header, in any chunk, that has
/// room, leaving the rest of that NIL space as a NIL message.
const SPLICE: &str = r#"
def splice(path, name, msg_type, flags, body):
    with h5py.File(path, 'r') as f:
        addr = h5py.h5o.get_info(f[name].id).addr
    body = bytes(body) + b'\0' * (-len(body) % 8)
    b = bytearray(open(path, 'rb').read())
    ver, _, nmesgs, rc, size = struct.unpack_from('<BBHII', b, addr)
    assert ver == 1
    chunks = [(addr + 16, addr + 16 + size)]
    while chunks:
        p, end = chunks.pop(0)
        while p < end:
            t, sz = struct.unpack_from('<HH', b, p)
            if t == 0x10:
                at, length = struct.unpack_from('<QQ', b, p + 8)
                chunks.append((at, at + length))
            if t == 0 and sz >= len(body) + 8:
                struct.pack_into('<HHB3x', b, p, msg_type, len(body), flags)
                b[p + 8:p + 8 + len(body)] = body
                struct.pack_into('<HHB3x', b, p + 8 + len(body), 0, sz - len(body) - 8, 0)
                b[p + 16 + len(body):p + 8 + sz] = b'\0' * (sz - len(body) - 8)
                struct.pack_into('<H', b, addr + 2, nmesgs + 1)
                open(path, 'wb').write(b)
                return
            p += 8 + sz
    raise SystemExit('no NIL message with room')
"#;

/// `messages(path, name)`: the type, flags and body of every message but NIL
/// in `name`'s version-1 header, continuation chunks included.
const MESSAGES: &str = r#"
def messages(path, name):
    with h5py.File(path, 'r') as f:
        addr = h5py.h5o.get_info(f[name].id).addr
    b = open(path, 'rb').read()
    ver, _, nmesgs, rc, size = struct.unpack_from('<BBHII', b, addr)
    assert ver == 1
    out = []
    chunks = [(addr + 16, addr + 16 + size)]
    while chunks:
        p, end = chunks.pop(0)
        while p < end:
            t, sz, fl = struct.unpack_from('<HHB', b, p)
            if t == 0x10:
                at, length = struct.unpack_from('<QQ', b, p + 8)
                chunks.append((at, at + length))
            if t != 0:
                out.append((t, fl, bytes(b[p + 8:p + 8 + sz])))
            p += 8 + sz
    return out
"#;

/// A dataset `d` of four `<i4` whose header carries, after its own datatype
/// message, a second one saying `<i2`.
fn with_second_datatype(interp: &str, path: &std::path::Path) {
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             # class 0 (fixed point), version 1, little-endian signed; size 2;\n\
             # bit offset 0, precision 16\n\
             splice(path, 'd', 0x03, 0x01, bytes([0x10, 0x08, 0, 0]) + struct.pack('<IHH', 2, 0, 16))\n",
            p = path.display()
        ),
    );
}

fn h5py_view(interp: &str, path: &std::path::Path) -> String {
    py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r') as f:\n\
             \x20   print(f['d'].dtype.str, f['d'][...].tolist())",
            path.display()
        ),
    )
}

#[test]
fn a_second_datatype_message_is_never_read() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("read");
    let path = dir.join("dup.h5");
    with_second_datatype(interp, &path);
    assert_eq!(h5py_view(interp, &path), "<i4 [1, 2, 3, 4]");
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.element_size(), 4);
    assert_eq!(d.read_raw::<i32>().unwrap(), vec![1, 2, 3, 4]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_rewrite_models_the_first_datatype_message() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("rewrite");
    let path = dir.join("dup.h5");
    with_second_datatype(interp, &path);
    {
        let file = H5File::open_rw(&path).unwrap();
        let d = file.dataset("d").unwrap();
        let a = d.new_attr::<u8>().shape(()).create("a").unwrap();
        a.write_numeric(&7u8).unwrap();
        file.close().unwrap();
    }
    assert_eq!(h5py_view(interp, &path), "<i4 [1, 2, 3, 4]");
    assert_eq!(
        py(
            interp,
            &format!(
                "{MESSAGES}\n\
                 print(sum(t == 0x03 for t, _, _ in messages(r'{}', 'd')))",
                path.display()
            )
        ),
        "1"
    );
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_second_datatype_message_that_does_not_resolve_is_never_followed() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("shared");
    let path = dir.join("dup.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             # shared pointer version 3 to a committed type past the end of the file\n\
             splice(path, 'd', 0x03, 0x03, bytes([3, 2]) + struct.pack('<Q', 0x7fff0000))\n",
            p = path.display()
        ),
    );
    assert_eq!(h5py_view(interp, &path), "<i4 [1, 2, 3, 4]");
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A group `g` holding `x` and attribute `keep`, whose version-1 header
/// carries, after its own symbol table message, a second one naming a B-tree
/// and heap past the end of the file.
fn with_second_symbol_table(interp: &str, path: &std::path::Path) {
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   g = f.create_group('g')\n\
             \x20   g.create_group('x')\n\
             \x20   g.attrs['pad'] = np.zeros(8)\n\
             \x20   g.attrs['keep'] = 1\n\
             with h5py.File(path, 'r+') as f:\n\
             \x20   del f['g'].attrs['pad']\n\
             splice(path, 'g', 0x11, 0, struct.pack('<QQ', 0x7fff0000, 0x7fff1000))\n",
            p = path.display()
        ),
    );
}

#[test]
fn a_rewrite_models_the_first_symbol_table_message() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("stab");
    let path = dir.join("dup.h5");
    with_second_symbol_table(interp, &path);
    {
        let file = H5File::open_rw(&path).unwrap();
        file.create_group("g/y").unwrap();
        file.close().unwrap();
    }
    assert_eq!(
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print(sorted(f['g']), {{k: int(v) for k, v in f['g'].attrs.items()}})",
                path.display()
            ),
        ),
        "['x', 'y'] {'keep': 1}"
    );
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.root_group().group("g").unwrap().group_names().unwrap(),
        vec!["x".to_string(), "y".to_string()]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_rewrite_keeps_the_comments_of_the_root_a_group_and_a_dataset() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("comment");
    let path = dir.join("comment.h5");
    py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'w') as f:\n\
             \x20   f.create_group('g')\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             \x20   f.id.set_comment(b'.', b'root note')\n\
             \x20   f.id.set_comment(b'g', b'group note')\n\
             \x20   f.id.set_comment(b'd', b'dataset note')\n",
            p = path.display()
        ),
    );
    {
        let file = H5File::open_rw(&path).unwrap();
        file.create_group("z").unwrap();
        file.create_group("g/y").unwrap();
        let a = file
            .dataset("d")
            .unwrap()
            .new_attr::<u8>()
            .shape(())
            .create("a")
            .unwrap();
        a.write_numeric(&7u8).unwrap();
        file.close().unwrap();
    }
    assert_eq!(
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print([f.id.get_comment(n).decode() for n in (b'.', b'g', b'd')],\n\
                 \x20         sorted(f), sorted(f['g']), int(f['d'].attrs['a']), f['d'][...].tolist())",
                path.display()
            )
        ),
        "['root note', 'group note', 'dataset note'] ['d', 'g', 'z'] ['y'] 7 [1, 2, 3, 4]"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_rewrite_keeps_a_message_type_libhdf5_does_not_know() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("unknown");
    let path = dir.join("unknown.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             splice(path, 'd', 0x7f, 0, b'carried!')\n",
            p = path.display()
        ),
    );
    {
        let file = H5File::open_rw(&path).unwrap();
        let a = file
            .dataset("d")
            .unwrap()
            .new_attr::<u8>()
            .shape(())
            .create("a")
            .unwrap();
        a.write_numeric(&7u8).unwrap();
        file.close().unwrap();
    }
    assert_eq!(
        py(
            interp,
            &format!(
                "{MESSAGES}\n\
                 path = r'{p}'\n\
                 print([(fl, body) for t, fl, body in messages(path, 'd') if t == 0x7f])\n\
                 with h5py.File(path, 'r') as f:\n\
                 \x20   print(int(f['d'].attrs['a']), f['d'][...].tolist())",
                p = path.display()
            )
        ),
        "[(0, b'carried!')]\n7 [1, 2, 3, 4]"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// libhdf5 updates the first time message of either form (`H5O_touch_oh`),
/// and a version-1 `H5Oget_info` reports an old-form one wherever it sits.
/// The rewrite writes only its own, so a second, stale one is not left for
/// libhdf5 to report.
#[test]
fn a_rewrite_writes_one_modification_time() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("mtime");
    let path = dir.join("mtime.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             splice(path, 'd', 0x12, 0, bytes([1, 0, 0, 0]) + struct.pack('<I', 1000))\n\
             splice(path, 'd', 0x0e, 0, b'19700101000000\\0\\0')\n",
            p = path.display()
        ),
    );
    {
        let file = H5File::open_rw(&path).unwrap();
        let a = file
            .dataset("d")
            .unwrap()
            .new_attr::<u8>()
            .shape(())
            .create("a")
            .unwrap();
        a.write_numeric(&7u8).unwrap();
        file.close().unwrap();
    }
    assert_eq!(
        py(
            interp,
            &format!(
                "{MESSAGES}\n\
                 path = r'{p}'\n\
                 print([t for t, _, _ in messages(path, 'd') if t in (0x0e, 0x12)])\n\
                 with h5py.File(path, 'r') as f:\n\
                 \x20   print(int(f['d'].attrs['a']), h5py.h5o.get_info(f['d'].id).ctime > 1000)",
                p = path.display()
            )
        ),
        "[18]\n7 True"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A later copy that is still a shared reference names a target nothing
/// counts it in, so its object is kept by its bytes.
#[test]
fn a_later_shared_copy_keeps_its_object_by_its_bytes() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("later_shared");
    let path = dir.join("later_shared.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   g = f.create_group('g')\n\
             \x20   g.create_group('x')\n\
             \x20   g.attrs['pad'] = np.zeros(8)\n\
             \x20   g.attrs['keep'] = 1\n\
             with h5py.File(path, 'r+') as f:\n\
             \x20   del f['g'].attrs['pad']\n\
             # deflate at level 6, then a shared reference to a heap message\n\
             splice(path, 'g', 0x0b, 0, bytes([2, 1]) + struct.pack('<HHHI', 1, 0, 1, 6))\n\
             splice(path, 'g', 0x0b, 0x02, bytes([3, 1]) + bytes(8))\n",
            p = path.display()
        ),
    );
    let before = py(
        interp,
        &format!("{MESSAGES}\nprint(messages(r'{}', 'g'))", path.display()),
    );
    {
        let file = H5File::open_rw(&path).unwrap();
        file.create_group("z").unwrap();
        assert!(file.create_group("g/y").is_err());
        file.close().unwrap();
    }
    assert_eq!(
        py(
            interp,
            &format!("{MESSAGES}\nprint(messages(r'{}', 'g'))", path.display())
        ),
        before
    );
    assert_eq!(
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print(sorted(f), sorted(f['g']), int(f['g'].attrs['keep']))",
                path.display()
            )
        ),
        "['g', 'z'] ['x'] 1"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Put one message into the first NIL message of the version-2 header at
/// `addr` (chunk 0 only) that has room, and refresh the chunk's checksum.
fn splice_v2(bytes: &mut [u8], addr: usize, msg_type: u8, flags: u8, body: &[u8]) {
    assert_eq!(&bytes[addr..addr + 4], b"OHDR");
    let hflags = bytes[addr + 5];
    let mut p = addr + 6;
    if hflags & 0x20 != 0 {
        p += 16;
    }
    if hflags & 0x10 != 0 {
        p += 4;
    }
    let width = 1usize << (hflags & 3);
    let size = (0..width).fold(0usize, |n, i| n | (usize::from(bytes[p + i]) << (8 * i)));
    p += width;
    let end = p + size;
    let hs = if hflags & 0x04 != 0 { 6 } else { 4 };
    let need = hs + body.len();
    while p + hs <= end {
        let sz = usize::from(u16::from_le_bytes([bytes[p + 1], bytes[p + 2]]));
        let rest = sz.wrapping_sub(body.len());
        if bytes[p] == 0 && sz >= body.len() && (rest == 0 || rest >= hs) {
            bytes[p] = msg_type;
            bytes[p + 1..p + 3].copy_from_slice(&(body.len() as u16).to_le_bytes());
            bytes[p + 3] = flags;
            bytes[p + hs..p + need].copy_from_slice(body);
            if rest > 0 {
                let nil = p + need;
                bytes[nil..nil + hs].fill(0);
                bytes[nil + 1..nil + 3].copy_from_slice(&((rest - hs) as u16).to_le_bytes());
                bytes[nil + hs..p + hs + sz].fill(0);
            }
            let sum = rust_hdf5::format::checksum::checksum_metadata(&bytes[addr..end]);
            bytes[end..end + 4].copy_from_slice(&sum.to_le_bytes());
            return;
        }
        p += hs + sz;
    }
    panic!("no NIL message with room");
}

/// libhdf5 decodes every reference count message as it loads a header and
/// keeps the last; a rewrite keeps the count that one records.
#[test]
fn a_rewrite_keeps_the_last_reference_count() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("refcount");
    let path = dir.join("refcount.h5");
    let addr: usize = py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'w', libver='latest') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             \x20   f['d2'] = f['d']\n\
             \x20   print(h5py.h5o.get_info(f['d'].id).addr)",
            p = path.display()
        ),
    )
    .parse()
    .unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    splice_v2(&mut bytes, addr, 0x16, 0, &[0, 5, 0, 0, 0]);
    std::fs::write(&path, &bytes).unwrap();
    let rc = || {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print(h5py.h5o.get_info(f['d'].id).rc, f['d2'][...].tolist())",
                path.display()
            ),
        )
    };
    assert_eq!(rc(), "5 [1, 2, 3, 4]");
    {
        let file = H5File::open_rw(&path).unwrap();
        let a = file
            .dataset("d")
            .unwrap()
            .new_attr::<u8>()
            .shape(())
            .create("a")
            .unwrap();
        a.write_numeric(&7u8).unwrap();
        file.close().unwrap();
    }
    assert_eq!(rc(), "5 [1, 2, 3, 4]");
    std::fs::remove_dir_all(&dir).ok();
}
