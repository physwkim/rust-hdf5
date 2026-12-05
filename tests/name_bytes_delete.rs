//! A link whose name is not UTF-8 counts toward what it names as any other
//! link does, so a delete in a write session frees an object only when its
//! count reaches zero (`H5O__link_oh`, H5Oint.c:836-852 at eeba6ab8): one
//! such a link still names survives with its count lowered, at its address,
//! and a group freed with such a link in it lowers its target's count.
//! Each case runs the same deletes through libhdf5 and compares what it
//! reads of both files. From `fixtures/gen_name_bytes_refs.py`,
//! `fixtures/gen_name_bytes_held.py` and `fixtures/gen_name_bytes_cycle.py`.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

/// What libhdf5 reads of `written` is what it reads of `fixture` after its
/// own `del` of each of `ops`: every link path the fixture holds, with the
/// count, address and value of what it names, the visit, and the name of
/// each reference.
fn libhdf5_reads_as_its_own_delete(fixture: &Path, written: &Path, ops: &[&str]) {
    let Some(py) = common::pythons("the libhdf5 check").into_iter().next() else {
        return;
    };
    let own = written.with_extension("own.h5");
    let script = "import shutil, sys, h5py\n\
         fixture, written, own, *ops = sys.argv[1:]\n\
         shutil.copy(fixture, own)\n\
         with h5py.File(own, 'r+') as f:\n\
         \x20   for op in ops:\n\
         \x20       del f[op.encode()]\n\
         def paths(f):\n\
         \x20   out = []\n\
         \x20   def walk(gid, prefix, depth):\n\
         \x20       for n in gid.__iter__():\n\
         \x20           out.append(prefix + n)\n\
         \x20           if depth < 3 and gid.links.get_info(n).type == h5py.h5l.TYPE_HARD:\n\
         \x20               o = h5py.h5o.open(gid, n)\n\
         \x20               if isinstance(o, h5py.h5g.GroupID):\n\
         \x20                   walk(o, prefix + n + b'/', depth + 1)\n\
         \x20   walk(f.id, b'', 0)\n\
         \x20   return out\n\
         with h5py.File(fixture, 'r') as f:\n\
         \x20   probes = paths(f)\n\
         def answers(path):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       seen = []\n\
         \x20       h5py.h5o.visit(f.id, lambda n: seen.append(n))\n\
         \x20       objects = []\n\
         \x20       for p in probes:\n\
         \x20           try:\n\
         \x20               info = h5py.h5o.get_info(f.id, p)\n\
         \x20           except (KeyError, RuntimeError):\n\
         \x20               objects.append((p, None))\n\
         \x20               continue\n\
         \x20           o = h5py.h5o.open(f.id, p)\n\
         \x20           value = h5py.Dataset(o)[()].tolist() if isinstance(o, h5py.h5d.DatasetID) else type(o).__name__\n\
         \x20           objects.append((p, info.rc, info.addr, value))\n\
         \x20       refs = []\n\
         \x20       for r in f.attrs.get('refs', []):\n\
         \x20           try:\n\
         \x20               refs.append(h5py.h5r.get_name(r, f.id))\n\
         \x20           except Exception as e:\n\
         \x20               refs.append(type(e).__name__)\n\
         \x20       return paths(f), seen, objects, refs\n\
         got, want = answers(written), answers(own)\n\
         assert got == want, (got, want)\n";
    common::run_python(&py, |c| {
        c.arg("-c")
            .arg(script)
            .arg(fixture)
            .arg(written)
            .arg(&own)
            .args(ops)
    });
    std::fs::remove_file(&own).ok();
}

/// Delete each of `ops` from a copy of `name` in a write session, then
/// check that the names deleted are gone, that `reads` still read
/// `[0, 1]`, and that libhdf5 reads the file as its own delete.
fn delete(name: &str, ops: &[&str], reads: &[&str]) {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_name_bytes_delete_{}_{name}_{}.h5",
        std::process::id(),
        ops.join("+").replace('/', "_")
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    for op in ops {
        rw.delete_link(op)
            .unwrap_or_else(|e| panic!("{name}: delete {op}: {e}"));
    }
    rw.close().unwrap();
    let file = H5File::open(&path).unwrap();
    for op in ops {
        assert!(
            file.dataset(op).is_err() && file.root_group().group(op).is_err(),
            "{name}: {op}"
        );
    }
    for read in reads {
        assert_eq!(
            file.dataset(read).unwrap().read_raw::<i64>().unwrap(),
            [0, 1],
            "{name} {read}"
        );
    }
    drop(file);
    libhdf5_reads_as_its_own_delete(&fixture(name), &path, ops);
    std::fs::remove_file(&path).ok();
}

const ROOTS: [&str; 3] = [
    "name_bytes_refs",
    "name_bytes_refs_latest",
    "name_bytes_refs_dense",
];

/// `a` and `zz` stay named by `y\xe9` and `b\xff`, and `e` by the link
/// inside `caf\xe9`, a group kept by its bytes.
#[test]
fn deleting_a_name_keeps_what_a_name_not_in_utf8_holds() {
    for name in ROOTS {
        delete(name, &["a"], &["zz", "g/x"]);
        delete(name, &["ze"], &["a", "zz", "g/x"]);
        delete(name, &["zz"], &["a", "g/x"]);
        delete(name, &["a", "ze", "zz"], &["g/x"]);
    }
}

#[test]
fn deleting_a_name_inside_a_group_keeps_what_a_name_not_in_utf8_holds() {
    for name in ROOTS.map(|n| n.replacen("name_bytes_refs", "name_bytes_refs_in", 1)) {
        delete(&name, &["h/a"], &["h/zz", "h/g/x"]);
        delete(&name, &["h/ze"], &["h/a", "h/zz", "h/g/x"]);
        delete(&name, &["h/a", "h/ze", "h/zz"], &["h/g/x"]);
    }
}

/// libhdf5 frees `e` with `h`, whose `caf\xe9` held its other link; this
/// writer cannot see inside `caf\xe9`, so it keeps `e`, which no name
/// reaches, and only the space differs.
#[test]
fn deleting_the_group_frees_what_only_its_links_hold() {
    for name in ROOTS.map(|n| n.replacen("name_bytes_refs", "name_bytes_refs_in", 1)) {
        delete(&name, &["h"], &[]);
        delete(&name, &["h/a", "h"], &[]);
    }
}

const HELD: [&str; 2] = ["name_bytes_held", "name_bytes_held_latest"];

/// A group freed with links not named in UTF-8 in it lowers the counts of
/// `d`, `t` and `k`, which their own names still hold.
#[test]
fn a_group_freed_lowers_the_counts_its_links_not_in_utf8_hold() {
    for name in HELD {
        delete(name, &["h"], &["d", "k/x", "m"]);
    }
}

/// `k` leaves every path with `x` inside it, which libhdf5 still reads
/// through `h/g\xe9`; `d`, `t` and `m` stay named by their other links.
#[test]
fn deleting_a_name_keeps_an_object_another_group_names_not_in_utf8() {
    for name in HELD {
        delete(name, &["k"], &["d", "m"]);
        delete(name, &["d", "t", "m"], &["k/x"]);
    }
}

const CYCLE: [&str; 2] = ["name_bytes_cycle_latest", "name_bytes_cycle"];

/// `p` and `q` outlive `a` and `b`, named by `up` and `q\xfe` from inside
/// `g` and `r`, which only links not in UTF-8 in `k` hold, and each keeps
/// its link to them: libhdf5 lowers what a group's links name only as it
/// frees the group (`H5O_link_delete`, H5Olink.c:598 at eeba6ab8).
#[test]
fn a_group_that_outlives_a_delete_keeps_its_link_to_an_unnamed_group() {
    for name in CYCLE {
        delete(name, &["a/p/z", "a"], &[]);
        delete(name, &["b/q/z", "b"], &[]);
    }
}

/// The length of a copy of `name` once a write session deletes each of
/// `ops` and then writes a dataset the size of `m`.
fn length_with_new_dataset(name: &str, ops: &[&str]) -> u64 {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_name_bytes_reuse_{}_{name}_{}.h5",
        std::process::id(),
        ops.join("+")
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    for op in ops {
        rw.delete_link(op).unwrap();
    }
    rw.new_dataset::<i64>()
        .shape([2])
        .create("n")
        .unwrap()
        .write_raw(&[0i64, 1])
        .unwrap();
    rw.close().unwrap();
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::remove_file(&path).ok();
    len
}

/// An object only a link not named in UTF-8 holds is freed with the group
/// that holds that link, and a group so freed takes what it holds along:
/// a dataset written after takes the space they give back, so the file ends
/// before where it does when the session frees only the group.
#[test]
fn an_unnamed_object_is_freed_with_the_group_holding_its_last_link() {
    for name in HELD {
        delete(name, &["m", "h2"], &["d", "k/x"]);
        delete(name, &["d", "k", "h"], &["m"]);
        assert!(
            length_with_new_dataset(name, &["m", "h2"]) < length_with_new_dataset(name, &["h2"]),
            "{name}"
        );
        assert!(
            length_with_new_dataset(name, &["k", "h"]) < length_with_new_dataset(name, &["h"]),
            "{name}"
        );
    }
}
