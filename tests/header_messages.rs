//! libhdf5 reads the first message of each type that holds one value per
//! object (`H5O_msg_read_oh`) and never decodes a later copy. Each fixture is
//! an h5py file whose version-1 dataset header gets a second message spliced
//! into the NIL space libhdf5 left at its end.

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
