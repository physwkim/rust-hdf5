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

/// `(atime, mtime, ctime, btime)` as `H5Oget_info` reports them for each of
/// `names`, one line each.
fn h5o_times(interp: &str, path: &std::path::Path, names: &[&str]) -> String {
    py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r') as f:\n\
             \x20   for n in {names:?}:\n\
             \x20       i = h5py.h5o.get_info(f[n].id)\n\
             \x20       print((i.atime, i.mtime, i.ctime, i.btime))",
            path.display()
        ),
    )
}

/// The header at `addr`, chunk 0 only, and the version it is stored in.
fn chunk0(
    path: &std::path::Path,
    addr: usize,
) -> (
    rust_hdf5::format::object_header::ObjectHeader,
    rust_hdf5::format::ObjectFormat,
) {
    use rust_hdf5::format::object_header::ObjectHeader;
    use rust_hdf5::format::ObjectFormat;
    let bytes = std::fs::read(path).unwrap();
    let (header, _) = ObjectHeader::decode_any(&bytes[addr..]).unwrap();
    let format = if bytes[addr..].starts_with(b"OHDR") {
        ObjectFormat::Modern
    } else {
        ObjectFormat::Legacy
    };
    (header, format)
}

fn recorded_times(path: &std::path::Path, addr: usize) -> [u32; 4] {
    let (header, format) = chunk0(path, addr);
    let t = header.recorded_times(format).unwrap();
    t.map_or([0; 4], |t| [t.access, t.modification, t.change, t.birth])
}

fn times_line(t: [u32; 4]) -> String {
    format!("({}, {}, {}, {})", t[0], t[1], t[2], t[3])
}

const NEW_MTIME: [u8; 8] = [1, 0, 0, 0, 0xe8, 0x03, 0, 0];

/// A version-2 file whose dataset `d` tracks times and `e` does not, each
/// with an `H5O_MTIME` and then an `H5O_MTIME_NEW` message (time 1000)
/// spliced into chunk 0; the addresses of `d` and `e`.
fn v2_with_time_messages(interp: &str, path: &std::path::Path) -> (usize, usize) {
    let addrs = py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'w', libver='latest') as f:\n\
             \x20   for n, track in (('d', True), ('e', False)):\n\
             \x20       f.create_dataset(n, data=[1, 2, 3, 4], dtype='<i4', track_times=track)\n\
             \x20       f[n].attrs['pad'] = np.zeros(8)\n\
             \x20       del f[n].attrs['pad']\n\
             \x20       print(h5py.h5o.get_info(f[n].id).addr)",
            p = path.display()
        ),
    );
    let addrs: Vec<usize> = addrs.lines().map(|l| l.parse().unwrap()).collect();
    let mut bytes = std::fs::read(path).unwrap();
    for &addr in &addrs {
        splice_v2(&mut bytes, addr, 0x0e, 0, b"20000102030405\0\0");
        splice_v2(&mut bytes, addr, 0x12, 0, &NEW_MTIME);
    }
    std::fs::write(path, &bytes).unwrap();
    (addrs[0], addrs[1])
}

/// Version 1 reports the first `H5O_MTIME` anywhere, else the first
/// `H5O_MTIME_NEW`; version 2 reports its prefix, and a header without one
/// does not track times however many time messages it holds.
#[test]
fn the_recorded_times_are_the_ones_h5oget_info_reports() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("recorded_times");
    let v1 = dir.join("v1.h5");
    let v1_addr: usize = py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             splice(path, 'd', 0x12, 0, bytes({NEW_MTIME:?}))\n\
             splice(path, 'd', 0x0e, 0, b'20000102030405\\0\\0')\n\
             with h5py.File(path, 'r') as f:\n\
             \x20   print(h5py.h5o.get_info(f['d'].id).addr)",
            p = v1.display(),
        ),
    )
    .parse()
    .unwrap();
    assert_eq!(
        times_line(recorded_times(&v1, v1_addr)),
        h5o_times(interp, &v1, &["d"])
    );

    let v2 = dir.join("v2.h5");
    let (d, e) = v2_with_time_messages(interp, &v2);
    let mut ours = [recorded_times(&v2, d), recorded_times(&v2, e)];
    // libhdf5 2.0 lets the last time message override the prefix change
    // time as the header loads; 1.14.6 does not, and neither does the crate.
    if py(
        interp,
        "print(h5py.version.hdf5_version_tuple >= (2, 0, 0))",
    ) == "True"
    {
        ours.iter_mut().for_each(|t| t[2] = 1000);
    }
    assert_eq!(
        ours.map(times_line).join("\n"),
        h5o_times(interp, &v2, &["d", "e"])
    );
    let file = H5File::open(&v2).unwrap();
    assert!(file.object_records_times("d").unwrap());
    assert!(!file.object_records_times("e").unwrap());
    std::fs::remove_dir_all(&dir).ok();
}

/// A version-2 header keeps its times in its prefix, so libhdf5 touches only
/// the prefix of an object that tracks them and keeps the time messages of
/// both; a rewrite does the same.
#[test]
fn a_rewrite_keeps_the_time_messages_of_a_version_2_header() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("v2_mtime");
    let ours = dir.join("ours.h5");
    let theirs = dir.join("theirs.h5");
    v2_with_time_messages(interp, &ours);
    std::fs::copy(&ours, &theirs).unwrap();
    py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r+') as f:\n\
             \x20   for n in 'de':\n\
             \x20       f[n].attrs.create('a', 7, dtype='u1')",
            theirs.display()
        ),
    );
    {
        let file = H5File::open_rw(&ours).unwrap();
        for n in ["d", "e"] {
            let a = file
                .dataset(n)
                .unwrap()
                .new_attr::<u8>()
                .shape(())
                .create("a")
                .unwrap();
            a.write_numeric(&7u8).unwrap();
        }
        file.close().unwrap();
    }
    let view = |path: &std::path::Path| {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   for n in 'de':\n\
                 \x20       c = h5py.h5o.get_info(f[n].id).ctime\n\
                 \x20       print(h5py.h5o.get_info(f[n].id).addr, n, c if c in (0, 1000) else 'now',\n\
                 \x20             f[n].id.get_create_plist().get_obj_track_times(),\n\
                 \x20             int(f[n].attrs['a']), f[n][...].tolist())",
                path.display()
            ),
        )
        .lines()
        .map(|line| {
            let (addr, rest) = line.split_once(' ').unwrap();
            let (header, _) = chunk0(path, addr.parse().unwrap());
            assert!(header.messages.iter().all(|m| m.msg_type != 0x10));
            let times: Vec<u16> = header
                .messages
                .iter()
                .map(|m| m.msg_type)
                .filter(|t| matches!(t, 0x0e | 0x12))
                .collect();
            format!("{rest} {times:?}")
        })
        .collect::<Vec<_>>()
        .join("\n")
    };
    assert_eq!(view(&ours), view(&theirs));
    std::fs::remove_dir_all(&dir).ok();
}

/// `msg_flags(path, name, t)`: the flags of every type-`t` message in `name`'s
/// header, version 1 or 2, continuation chunks included.
const MSG_FLAGS: &str = r#"
def msg_flags(path, name, t):
    with h5py.File(path, 'r') as f:
        addr = h5py.h5o.get_info(f[name].id).addr
    b = open(path, 'rb').read()
    out = []
    if b[addr:addr + 4] == b'OHDR':
        hf = b[addr + 5]
        p = addr + 6 + (16 if hf & 0x20 else 0) + (4 if hf & 0x10 else 0)
        w = 1 << (hf & 3)
        size = int.from_bytes(b[p:p + w], 'little')
        chunks = [(p + w, p + w + size)]
        hs = 6 if hf & 0x04 else 4
        while chunks:
            p, end = chunks.pop(0)
            while p + hs <= end:
                tt, sz, fl = b[p], int.from_bytes(b[p + 1:p + 3], 'little'), b[p + 3]
                if tt == 0x10:
                    at, length = struct.unpack_from('<QQ', b, p + hs)
                    chunks.append((at + 4, at + length - 4))
                if tt == t:
                    out.append(hex(fl))
                p += hs + sz
        return out
    ver, _, nmesgs, rc, size = struct.unpack_from('<BBHII', b, addr)
    chunks = [(addr + 16, addr + 16 + size)]
    while chunks:
        p, end = chunks.pop(0)
        while p < end:
            tt, sz, fl = struct.unpack_from('<HHB', b, p)
            if tt == 0x10:
                at, length = struct.unpack_from('<QQ', b, p + 8)
                chunks.append((at, at + length))
            if tt == t:
                out.append(hex(fl))
            p += 8 + sz
    return out
"#;

/// Each `(header version, message type, flags)` case spliced into a dataset
/// `d` of its own file, then read, read in a file open for writing, and given
/// an attribute, by the crate and by libhdf5: the crate's line and libhdf5's
/// for each case, each followed by what libhdf5 reads back after the attribute.
fn flag_cases(interp: &str, dir: &std::path::Path, cases: &[(u8, u16, u8)]) -> Vec<[String; 2]> {
    let base = |&(v, t, fl): &(u8, u16, u8)| dir.join(format!("c{v}_{t:x}_{fl:x}.h5"));
    let mut make = String::from(SPLICE);
    for case @ &(v, t, fl) in cases {
        let body = if t == 0x0d { "b'note'" } else { "b'carried!'" };
        make += &format!(
            "\nwith h5py.File(r'{p}', 'w'{libver}) as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             \x20   print(h5py.h5o.get_info(f['d'].id).addr)\n",
            p = base(case).display(),
            libver = if v == 2 { ", libver='latest'" } else { "" },
        );
        if v == 1 {
            make += &format!(
                "splice(r'{}', 'd', {t}, {fl}, {body})\n",
                base(case).display()
            );
        }
    }
    let addrs: Vec<usize> = py(interp, &make)
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    for (case @ &(v, t, fl), &addr) in cases.iter().zip(&addrs) {
        if v == 2 {
            let mut bytes = std::fs::read(base(case)).unwrap();
            let body: &[u8] = if t == 0x0d { b"n\0" } else { b"xy" };
            splice_v2(&mut bytes, addr, t as u8, fl, body);
            std::fs::write(base(case), &bytes).unwrap();
        }
        for copy in ["lib_r", "lib_rw", "lib_mod", "r", "rw", "mod"] {
            std::fs::copy(base(case), base(case).with_extension(copy)).unwrap();
        }
    }

    type Step = Result<(), Box<dyn std::error::Error>>;
    let outcome = |r: Step| if r.is_ok() { "ok" } else { "ERR" };
    let mut ours = Vec::new();
    let mut check = String::from(MSG_FLAGS);
    check += "\n\
        def attempt(fn):\n\
        \x20   try:\n\
        \x20       fn()\n\
        \x20       return 'ok'\n\
        \x20   except Exception:\n\
        \x20       return 'ERR'\n\
        def read(p, mode):\n\
        \x20   with h5py.File(p, mode) as f:\n\
        \x20       f['d'][...]\n\
        def modify(p):\n\
        \x20   with h5py.File(p, 'r+') as f:\n\
        \x20       f['d'].attrs['a'] = np.uint8(7)\n\
        def after(p, t):\n\
        \x20   with h5py.File(p, 'r') as f:\n\
        \x20       a, data = int(f['d'].attrs['a']), f['d'][...].tolist()\n\
        \x20       note = f['/'].id.get_comment(b'd')\n\
        \x20   return f'{msg_flags(p, \"d\", t)} {a} {data} {note}'\n\
        def show(p, t):\n\
        \x20   return after(p, t) if attempt(lambda: after(p, t)) == 'ok' else '-'\n";
    for case @ &(v, t, fl) in cases {
        let at = |copy: &str| base(case).with_extension(copy);
        let r = outcome((|| -> Step {
            H5File::open(at("r"))?.dataset("d")?.read_raw::<i32>()?;
            Ok(())
        })());
        let rw = outcome((|| -> Step {
            let file = H5File::open_rw(at("rw"))?;
            file.dataset("d")?.read_raw::<i32>()?;
            file.close()?;
            Ok(())
        })());
        let modified = outcome((|| -> Step {
            let file = H5File::open_rw(at("mod"))?;
            let a = file.dataset("d")?.new_attr::<u8>().shape(()).create("a")?;
            a.write_numeric(&7u8)?;
            file.close()?;
            Ok(())
        })());
        ours.push(format!("v{v} {t:#x} {fl:#04x}: {r} {rw} {modified}"));
        check += &format!(
            "print(f'v{v} {t:#x} {fl:#04x}: ' + ' '.join(attempt(fn) for fn in (\n\
             \x20   lambda: read(r'{lr}', 'r'), lambda: read(r'{lrw}', 'r+'), lambda: modify(r'{lm}'))))\n\
             print(show(r'{lm}', {t}))\n\
             print(show(r'{m}', {t}) if {ok} else '-')\n",
            lr = at("lib_r").display(),
            lrw = at("lib_rw").display(),
            lm = at("lib_mod").display(),
            m = at("mod").display(),
            ok = if modified == "ok" { "True" } else { "False" },
        );
    }
    let out = py(interp, &check);
    let lines: Vec<&str> = out.lines().collect();
    ours.into_iter()
        .enumerate()
        .map(|(i, line)| {
            [
                format!("{line}\n{}", lines[3 * i + 2]),
                format!("{}\n{}", lines[3 * i], lines[3 * i + 1]),
            ]
        })
        .collect()
}

/// libhdf5 checks each message's flags as it loads a header
/// (`H5O__chunk_deserialize`), and a file open for writing adds the rules for
/// a message it does not know.
#[test]
fn a_header_loads_by_libhdf5s_message_flag_rules() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("flags");
    let unknown_v1 = [
        0x00, 0x01, 0x06, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80, 0x90,
    ];
    let mut cases: Vec<(u8, u16, u8)> = unknown_v1.iter().map(|&fl| (1, 0x7f, fl)).collect();
    cases.extend([0x08, 0x10, 0x80].map(|fl| (1, 0x09, fl)));
    cases.push((1, 0x103, 0x80));
    cases.extend([0x06, 0x08, 0x10, 0x20, 0x30, 0x40, 0x80].map(|fl| (1, 0x0d, fl)));
    cases.extend([0x06, 0x08, 0x10, 0x80].map(|fl| (2, 0x7f, fl)));
    cases.push((2, 0x0d, 0x40));
    let (ours, theirs): (Vec<_>, Vec<_>) = flag_cases(interp, &dir, &cases)
        .into_iter()
        .map(|[o, t]| (o, t))
        .unzip();
    assert_eq!(ours, theirs);
    std::fs::remove_dir_all(&dir).ok();
}

/// A version-1 message type is two bytes, so a type past 0xff is unknown,
/// never the class its low byte names.
#[test]
fn a_version_1_message_type_keeps_its_high_byte() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("wide_type");
    let cases = [
        (1, 0x103, 0x00),
        (1, 0x103, 0x10),
        (1, 0x10b, 0x02),
        (1, 0x110, 0x00),
    ];
    let (ours, theirs): (Vec<_>, Vec<_>) = flag_cases(interp, &dir, &cases)
        .into_iter()
        .map(|[o, t]| (o, t))
        .unzip();
    assert_eq!(ours, theirs);
    std::fs::remove_dir_all(&dir).ok();
}

/// libhdf5 decodes a reference count message as it loads the header, and
/// refuses one in a version-1 header, which keeps its count in the prefix.
#[test]
fn a_reference_count_message_loads_only_in_version_2_and_only_if_it_decodes() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("refcount_load");
    let cases = [(1, 0x16, 0x00), (2, 0x16, 0x00)];
    let (ours, theirs): (Vec<_>, Vec<_>) = flag_cases(interp, &dir, &cases)
        .into_iter()
        .map(|[o, t]| (o, t))
        .unzip();
    assert_eq!(ours, theirs);
    std::fs::remove_dir_all(&dir).ok();
}

/// A message's body is a pointer only in a class libhdf5 can share
/// (`H5O_msg_is_shared`); an unknown message or an unsharable class flagged
/// shared holds its body. libhdf5 2.0 refuses the second at load, and the
/// crate keeps 1.14.6's reading.
#[test]
fn only_a_sharable_class_flagged_shared_holds_a_pointer() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("shared_flag");
    let cases = [(1, 0x7f, 0x02), (2, 0x7f, 0x02), (1, 0x0d, 0x02)];
    let v2 = py(
        interp,
        "print(h5py.version.hdf5_version_tuple >= (2, 0, 0))",
    ) == "True";
    for (&case, [ours, theirs]) in cases.iter().zip(flag_cases(interp, &dir, &cases)) {
        if v2 && case.1 == 0x0d {
            assert_eq!(theirs, "v1 0xd 0x02: ERR ERR ERR\n-");
            assert_eq!(ours, "v1 0xd 0x02: ok ok ok\n-");
        } else {
            assert_eq!(ours, theirs);
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The flags and body of each old fill value message (type 0x04) in chunk 0
/// of `d`'s header.
fn old_fill_messages(interp: &str, path: &std::path::Path) -> Vec<(u8, Vec<u8>)> {
    let addr: usize = py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r') as f:\n\
             \x20   print(h5py.h5o.get_info(f['d'].id).addr)",
            path.display()
        ),
    )
    .parse()
    .unwrap();
    let (header, _) = chunk0(path, addr);
    header
        .messages
        .iter()
        .filter(|m| m.msg_type == 0x04)
        .map(|m| (m.flags, m.data.clone()))
        .collect()
}

/// libhdf5 writes an old fill value message only as it creates a dataset
/// below the 1.8 bound, and leaves one it finds as it is, whatever the
/// dataset's format or the new message beside it say; a rewrite does the same.
#[test]
fn a_rewrite_keeps_the_old_fill_value_message_it_found() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("fill_old");
    let spliced: (u8, Vec<u8>) = (0, vec![4, 0, 0, 0, 9, 0, 0, 0]);
    let made_by_libhdf5: (u8, Vec<u8>) = (1, vec![4, 0, 0, 0, 7, 0, 0, 0]);
    let cases = [
        ("v2", ", libver='latest'", ", fillvalue=7", Some(&spliced)),
        ("v1_default", "", "", Some(&spliced)),
        ("v1_user", "", ", fillvalue=7", None),
    ];
    for (case, libver, fill, splice) in cases {
        let base = dir.join(format!("{case}.h5"));
        let addr: usize = py(
            interp,
            &format!(
                "{SPLICE}\nwith h5py.File(r'{p}', 'w'{libver}) as f:\n\
                 \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4'{fill})\n\
                 \x20   print(h5py.h5o.get_info(f['d'].id).addr)",
                p = base.display()
            ),
        )
        .parse()
        .unwrap();
        if let Some((flags, body)) = splice {
            if libver.is_empty() {
                py(
                    interp,
                    &format!(
                        "{SPLICE}\nsplice(r'{}', 'd', 4, {flags}, bytes({body:?}))",
                        base.display()
                    ),
                );
            } else {
                let mut bytes = std::fs::read(&base).unwrap();
                splice_v2(&mut bytes, addr, 0x04, *flags, body);
                std::fs::write(&base, &bytes).unwrap();
            }
        }
        let found = old_fill_messages(interp, &base);
        let expected = vec![splice.unwrap_or(&made_by_libhdf5).clone()];
        assert_eq!(found, expected, "{case}: fixture");

        let (theirs, ours) = (base.with_extension("lib"), base.with_extension("ours"));
        std::fs::copy(&base, &theirs).unwrap();
        std::fs::copy(&base, &ours).unwrap();
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r+') as f:\n\
                 \x20   f['d'].attrs['a'] = np.uint8(7)",
                theirs.display()
            ),
        );
        {
            let file = H5File::open_rw(&ours).unwrap();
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
            old_fill_messages(interp, &theirs),
            expected,
            "{case}: libhdf5"
        );
        assert_eq!(
            old_fill_messages(interp, &ours),
            expected,
            "{case}: rewrite"
        );
        let view = |p: &std::path::Path| {
            py(
                interp,
                &format!(
                    "with h5py.File(r'{}', 'r') as f:\n\
                     \x20   print(f['d'].fillvalue, f['d'][...].tolist(), int(f['d'].attrs['a']))",
                    p.display()
                ),
            )
        };
        assert_eq!(view(&ours), view(&theirs), "{case}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `retype(path, name, old, new)`: change the type of the first `old` message
/// in `name`'s version-1 header to `new`, leaving its body as it is.
const RETYPE: &str = r#"
def retype(path, name, old, new):
    with h5py.File(path, 'r') as f:
        addr = h5py.h5o.get_info(f[name].id).addr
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
            if t == old:
                struct.pack_into('<H', b, p, new)
                open(path, 'wb').write(b)
                return
            p += 8 + sz
    raise SystemExit('no such message')
"#;

fn h5py_class(interp: &str, path: &std::path::Path, name: &str) -> String {
    py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'r') as f:\n\
             \x20   try:\n\
             \x20       o = f['{name}']\n\
             \x20       print(type(o).__name__, sorted(o) if isinstance(o, h5py.Group) else '')\n\
             \x20   except KeyError as e:\n\
             \x20       print('unknown' if 'unable to determine object type' in str(e) else e)",
            p = path.display()
        ),
    )
}

/// `H5O__obj_class_real` tries group first: a dataset header that also holds
/// a link info message is a group, in a file being read and one being
/// appended to alike.
#[test]
fn a_header_with_group_storage_is_a_group_whatever_else_it_holds() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("hybrid");
    let path = dir.join("hybrid.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_dataset('d', data=[1, 2, 3, 4], dtype='<i4')\n\
             \x20   f['d'].attrs['pad'] = np.zeros(8)\n\
             \x20   del f['d'].attrs['pad']\n\
             # link info version 0, no flags, no heap, no name index\n\
             splice(path, 'd', 0x02, 0, bytes([0, 0]) + b'\\xff' * 16)\n",
            p = path.display()
        ),
    );
    assert_eq!(h5py_class(interp, &path, "d"), "Group []");
    {
        let file = H5File::open(&path).unwrap();
        assert!(file.dataset("d").is_err());
        let root = file.root_group();
        assert_eq!(root.group_names().unwrap(), ["d"]);
        assert!(root.dataset_names().unwrap().is_empty());
        assert!(root.group("d").unwrap().link_names().unwrap().is_empty());
    }
    {
        let file = H5File::open_rw(&path).unwrap();
        assert!(file.dataset("d").is_err());
        file.create_group("d/child").unwrap();
        file.close().unwrap();
    }
    assert_eq!(h5py_class(interp, &path, "d"), "Group ['child']");
    std::fs::remove_dir_all(&dir).ok();
}

/// A header with neither group storage nor a datatype message is an object
/// libhdf5 cannot determine the type of: its link is listed, it opens as
/// nothing, and a rewrite of the file keeps it as it was.
#[test]
fn a_header_libhdf5_cannot_type_is_listed_but_opens_as_nothing() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("untyped");
    let path = dir.join("untyped.h5");
    py(
        interp,
        &format!(
            "{RETYPE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_group('g').attrs['keep'] = 1\n\
             retype(path, 'g', 0x11, 0x00)\n",
            p = path.display()
        ),
    );
    assert_eq!(h5py_class(interp, &path, "g"), "unknown");
    let check = |file: &H5File| {
        let root = file.root_group();
        assert!(root.link_names().unwrap().contains(&"g".to_string()));
        assert!(!root.group_names().unwrap().contains(&"g".to_string()));
        assert!(!root.dataset_names().unwrap().contains(&"g".to_string()));
        assert!(root.group("g").is_err());
        assert!(file.dataset("g").is_err());
    };
    check(&H5File::open(&path).unwrap());
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file);
        file.create_group("h").unwrap();
        file.close().unwrap();
    }
    assert_eq!(h5py_class(interp, &path, "g"), "unknown");
    assert_eq!(h5py_class(interp, &path, "h"), "Group []");
    check(&H5File::open(&path).unwrap());
    std::fs::remove_dir_all(&dir).ok();
}

/// `H5G__obj_iterate` reads a group's links from one store: the dense heap a
/// link info message names, else the link messages beside it, and with no
/// link info message the symbol table. A message of another store is never
/// read, in a file being read and one being appended to alike.
#[test]
fn a_group_reads_its_links_from_the_store_its_link_info_names() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("link_store");
    let path = dir.join("link_store.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n{MESSAGES}\n\
             path = r'{p}'\n\
             tracked = h5py.h5p.create(h5py.h5p.GROUP_CREATE)\n\
             tracked.set_link_creation_order(h5py.h5p.CRT_ORDER_TRACKED)\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f.create_group('old').create_dataset('a', data=[1])\n\
             \x20   h5py.h5g.create(f.id, b'cmp', gcpl=tracked)\n\
             \x20   f['cmp'].create_dataset('b', data=[2])\n\
             \x20   f.create_group('stb').create_dataset('c', data=[3])\n\
             \x20   h5py.h5g.create(f.id, b'dns', gcpl=tracked)\n\
             \x20   for i in range(9):\n\
             \x20       f['dns'].create_dataset('d%d' % i, data=[i])\n\
             \x20   for g in ['cmp', 'stb', 'dns']:\n\
             \x20       f[g].attrs['pad'] = np.zeros(8)\n\
             \x20       f[g].attrs['keep'] = 1\n\
             \x20       del f[g].attrs['pad']\n\
             \x20   a = h5py.h5o.get_info(f['old/a'].id).addr\n\
             stab = [b for t, fl, b in messages(path, 'old') if t == 0x11][0]\n\
             splice(path, 'cmp', 0x11, 0, stab)\n\
             # link version 1, a hard link named 'x' to old/a\n\
             link = bytes([1, 0, 1]) + b'x' + struct.pack('<Q', a)\n\
             splice(path, 'stb', 0x06, 0, link)\n\
             splice(path, 'dns', 0x06, 0, link)\n",
            p = path.display()
        ),
    );
    let dense: Vec<String> = (0..9).map(|i| format!("d{i}")).collect();
    let h5py_view = || {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print([sorted(f[g]) for g in ['old', 'cmp', 'stb', 'dns']], f['old/a'][...].tolist())",
                path.display()
            ),
        )
    };
    let d = dense
        .iter()
        .map(|n| format!("'{n}'"))
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(h5py_view(), format!("[['a'], ['b'], ['c'], [{d}]] [1]"));
    let check = |file: &H5File, extra: &[&str]| {
        let root = file.root_group();
        let names = |g: &str, own: Vec<String>| {
            let mut want = own;
            want.extend(extra.iter().map(|s| s.to_string()));
            want.sort();
            assert_eq!(root.group(g).unwrap().link_names().unwrap(), want, "{g}");
        };
        names("cmp", vec!["b".into()]);
        names("stb", vec!["c".into()]);
        names("dns", dense.clone());
        for p in ["cmp/a", "stb/x", "dns/x"] {
            assert!(file.dataset(p).is_err(), "{p}");
        }
    };
    check(&H5File::open(&path).unwrap(), &[]);
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file, &[]);
        for g in ["cmp", "stb", "dns"] {
            file.create_group(&format!("{g}/n")).unwrap();
        }
        file.close().unwrap();
    }
    check(&H5File::open(&path).unwrap(), &["n"]);
    assert_eq!(
        h5py_view(),
        format!("[['a'], ['b', 'n'], ['c', 'n'], [{d}, 'n']] [1]")
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// `H5O__attr_iterate_real` reads a version-2 header's attributes from the
/// heap its attribute info names, when it names one, and from the attribute
/// messages only otherwise.
#[test]
fn a_header_with_dense_attributes_reads_only_its_heap() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("attr_dense_store");
    let path = dir.join("attr_dense_store.h5");
    let addr: usize = py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'w', libver='latest') as f:\n\
             \x20   g = f.create_group('g')\n\
             \x20   for i in range(9):\n\
             \x20       g.attrs['a%d' % i] = i\n\
             \x20   print(h5py.h5o.get_info(g.id).addr)",
            p = path.display()
        ),
    )
    .parse()
    .unwrap();
    // version 3, a scalar little-endian i32 named 'x' holding 7
    let mut x = vec![3u8, 0, 2, 0, 12, 0, 4, 0, 0];
    x.extend_from_slice(b"x\0");
    x.extend_from_slice(&[0x10, 0x08, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0]);
    x.extend_from_slice(&[2, 0, 0, 0]);
    x.extend_from_slice(&7i32.to_le_bytes());
    let mut bytes = std::fs::read(&path).unwrap();
    splice_v2(&mut bytes, addr, 0x0C, 0, &x);
    std::fs::write(&path, &bytes).unwrap();
    let h5py_view = || {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print(sorted((k, int(v)) for k, v in f['g'].attrs.items()))",
                path.display()
            ),
        )
    };
    let own: Vec<String> = (0..9).map(|i| format!("a{i}")).collect();
    let listed = |extra: &[&str]| {
        let mut want: Vec<(String, i64)> = (0..9).map(|i| (format!("a{i}"), i)).collect();
        want.extend(extra.iter().map(|n| (n.to_string(), 1)));
        want.sort();
        let items: Vec<String> = want.iter().map(|(n, v)| format!("('{n}', {v})")).collect();
        format!("[{}]", items.join(", "))
    };
    assert_eq!(h5py_view(), listed(&[]));
    let check = |file: &H5File, extra: &[&str]| {
        let g = file.root_group().group("g").unwrap();
        let mut want = own.clone();
        want.extend(extra.iter().map(|s| s.to_string()));
        want.sort();
        let mut names = g.attr_names().unwrap();
        names.sort();
        assert_eq!(names, want);
        assert!(g.attr("x").is_err());
    };
    check(&H5File::open(&path).unwrap(), &[]);
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file, &[]);
        let g = file.root_group().group("g").unwrap();
        g.set_attr_numeric("b", &1i32).unwrap();
        file.close().unwrap();
    }
    check(&H5File::open(&path).unwrap(), &["b"]);
    assert_eq!(h5py_view(), listed(&["b"]));
    std::fs::remove_dir_all(&dir).ok();
}

/// `H5O__attr_iterate_real` consults attribute info only in a version-2
/// header: in version 1 the attributes are the attribute messages, whatever
/// attribute info the header also holds, and the heap that message names is
/// not this object's to free.
#[test]
fn a_version_1_header_never_reads_attribute_info() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("attr_v1_ainfo");
    let path = dir.join("attr_v1_ainfo.h5");
    py(
        interp,
        &format!(
            "{SPLICE}\n\
             path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   g = f.create_group('g')\n\
             \x20   g.attrs['keep'] = 1\n\
             \x20   g.attrs['pad'] = np.zeros(16, 'i4')\n\
             \x20   del g.attrs['pad']\n\
             \x20   s = f.create_group('src', track_order=True)\n\
             \x20   for i in range(9):\n\
             \x20       s.attrs['s%d' % i] = i\n\
             \x20   addr = h5py.h5o.get_info(s.id).addr\n\
             b = open(path, 'rb').read()\n\
             assert b[addr:addr + 4] == b'OHDR'\n\
             fl = b[addr + 5]\n\
             p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)\n\
             w = 1 << (fl & 3)\n\
             end = p + w + int.from_bytes(b[p:p + w], 'little')\n\
             p += w\n\
             hs = 6 if fl & 4 else 4\n\
             while b[p] != 0x15:\n\
             \x20   p += hs + int.from_bytes(b[p + 1:p + 3], 'little')\n\
             ainfo = b[p + hs:p + hs + int.from_bytes(b[p + 1:p + 3], 'little')]\n\
             splice(path, 'g', 0x15, 0, ainfo)\n",
            p = path.display()
        ),
    );
    let h5py_view = || {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print([sorted((k, int(v)) for k, v in f[n].attrs.items()) for n in ['g', 'src']])",
                path.display()
            ),
        )
    };
    let src = |extra: &str| {
        let mut items: Vec<String> = (0..9).map(|i| format!("('s{i}', {i})")).collect();
        if !extra.is_empty() {
            items.push(extra.to_string());
        }
        items.join(", ")
    };
    assert_eq!(h5py_view(), format!("[[('keep', 1)], [{}]]", src("")));
    let check = |file: &H5File, g_want: &[&str], src_extra: &[&str]| {
        let root = file.root_group();
        let mut g = root.group("g").unwrap().attr_names().unwrap();
        g.sort();
        assert_eq!(g, g_want);
        let mut s = root.group("src").unwrap().attr_names().unwrap();
        s.sort();
        let mut want: Vec<String> = (0..9).map(|i| format!("s{i}")).collect();
        want.extend(src_extra.iter().map(|s| s.to_string()));
        want.sort();
        assert_eq!(s, want);
    };
    check(&H5File::open(&path).unwrap(), &["keep"], &[]);
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file, &["keep"], &[]);
        let root = file.root_group();
        root.group("g")
            .unwrap()
            .set_attr_numeric("b", &1i32)
            .unwrap();
        root.group("src")
            .unwrap()
            .set_attr_numeric("t", &1i32)
            .unwrap();
        file.close().unwrap();
    }
    check(&H5File::open(&path).unwrap(), &["b", "keep"], &["t"]);
    assert_eq!(
        h5py_view(),
        format!("[[('b', 1), ('keep', 1)], [{}]]", src("('t', 1)"))
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// `H5O__attr_decode` follows an attribute's shared datatype only when the
/// attribute is read, so a pointer that does not resolve fails the attribute
/// listing but not the object: libhdf5 opens the dataset and reads its data.
#[test]
fn an_attribute_whose_committed_type_does_not_resolve_fails_only_the_attributes() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("attr_bad_committed");
    let path = dir.join("attr_bad_committed.h5");
    let view = py(
        interp,
        &format!(
            "path = r'{p}'\n\
             with h5py.File(path, 'w') as f:\n\
             \x20   f['t'] = np.dtype('<i4')\n\
             \x20   d = f.create_dataset('d', data=np.array([1, 2, 3], '<i4'))\n\
             \x20   d.attrs.create('a', 5, dtype=f['t'])\n\
             \x20   d.attrs['b'] = 6\n\
             \x20   taddr = h5py.h5o.get_info(f['t'].id).addr\n\
             \x20   daddr = h5py.h5o.get_info(d.id).addr\n\
             b = bytearray(open(path, 'rb').read())\n\
             _, _, _, _, size = struct.unpack_from('<BBHII', b, daddr)\n\
             pos, end, hits = daddr + 16, daddr + 16 + size, []\n\
             while pos < end:\n\
             \x20   t, sz = struct.unpack_from('<HH', b, pos)\n\
             \x20   body = bytes(b[pos + 8:pos + 8 + sz])\n\
             \x20   if t == 0x0C and body.find(struct.pack('<Q', taddr)) >= 0:\n\
             \x20       hits.append(pos + 8 + body.find(struct.pack('<Q', taddr)))\n\
             \x20   pos += 8 + sz\n\
             assert len(hits) == 1, hits\n\
             struct.pack_into('<Q', b, hits[0], 8)\n\
             open(path, 'wb').write(b)\n\
             with h5py.File(path, 'r') as f:\n\
             \x20   data = f['d'][...].tolist()\n\
             \x20   try:\n\
             \x20       list(f['d'].attrs)\n\
             \x20       listed = 'listed'\n\
             \x20   except Exception:\n\
             \x20       listed = 'fails'\n\
             \x20   print(data, listed)",
            p = path.display()
        ),
    );
    assert_eq!(view, "[1, 2, 3] fails");
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), [1, 2, 3]);
    let err = d.attr_names().unwrap_err().to_string();
    assert!(err.contains("cannot be read whole"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A dense attribute whose datatype is committed holds a pointer to that
/// type's header in its heap record, as a compact one does in its message.
#[test]
fn a_dense_attribute_reads_its_committed_type() {
    let Some(interp) = python() else { return };
    let dir = tmp_dir("attr_dense_committed");
    let path = dir.join("attr_dense_committed.h5");
    py(
        interp,
        &format!(
            "with h5py.File(r'{p}', 'w', libver='latest') as f:\n\
             \x20   f['t'] = np.dtype('<i4')\n\
             \x20   g = f.create_group('g')\n\
             \x20   g.attrs.create('a', 5, dtype=f['t'])\n\
             \x20   for i in range(9):\n\
             \x20       g.attrs['p%d' % i] = i\n\
             \x20   assert g.attrs.get_id('a').get_type().committed()",
            p = path.display()
        ),
    );
    let mut want: Vec<String> = (0..9).map(|i| format!("p{i}")).collect();
    want.push("a".into());
    want.sort();
    let check = |file: &H5File, extra: &[&str]| {
        let g = file.root_group().group("g").unwrap();
        let mut names = g.attr_names().unwrap();
        names.sort();
        let mut want = want.clone();
        want.extend(extra.iter().map(|s| s.to_string()));
        want.sort();
        assert_eq!(names, want);
        assert_eq!(g.attr("a").unwrap().read_numeric::<i32>().unwrap(), 5);
    };
    check(&H5File::open(&path).unwrap(), &[]);
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file, &[]);
        file.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("b", &1i32)
            .unwrap();
        file.close().unwrap();
    }
    check(&H5File::open(&path).unwrap(), &["b"]);
    assert_eq!(
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   print(len(f['g'].attrs), int(f['g'].attrs['a']), int(f['g'].attrs['b']))",
                path.display()
            ),
        ),
        "11 5 1"
    );
    std::fs::remove_dir_all(&dir).ok();
}
