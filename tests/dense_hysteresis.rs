//! libhdf5 moves a group's links, or an object's attributes, out of the
//! header past `max_compact` but back only when a delete leaves fewer than
//! `min_dense` (8 and 6 by default). Each case runs one sequence of creates
//! and deletes here and in h5py, and h5py reports whether each file stores
//! the set dense (`meta_size.*.heap_size`, nonzero only for a fractal heap).

pub mod common;

use rust_hdf5::H5File;

fn python() -> Option<std::path::PathBuf> {
    common::pythons("h5py fixture test").into_iter().next()
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_dense_hysteresis_{}_{}_{}",
        name,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn py(py: &std::path::Path, body: &str) -> String {
    common::run_python(py, |c| {
        c.arg("-c")
            .arg(format!("import h5py, numpy as np\n{body}\n"))
    })
    .trim()
    .to_string()
}

/// Whether `g`'s links and its attributes are dense in the file at `path`.
fn dense(interp: &std::path::Path, path: &std::path::Path) -> (bool, bool) {
    let out = py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r') as f:\n\
             \x20   m = h5py.h5o.get_info(f['g'].id).meta_size\n\
             \x20   print(int(m.obj.heap_size > 0), int(m.attr.heap_size > 0))",
            path.display()
        ),
    );
    let flags: Vec<bool> = out.split(' ').map(|v| v == "1").collect();
    (flags[0], flags[1])
}

#[derive(Clone, Copy)]
enum Op {
    Add(usize),
    Del(usize),
    /// A soft link `long` whose message is past what a header message holds.
    AddLong,
    DelLong,
}

fn long_target() -> String {
    format!("/{}", "b".repeat(65_529))
}

fn run_ops(file: &H5File, ops: &[Op]) {
    for op in ops {
        match *op {
            Op::Add(i) => {
                file.create_group(&format!("g/c{i}")).unwrap();
            }
            Op::Del(i) => file.delete_link(&format!("g/c{i}")).unwrap(),
            Op::AddLong => file
                .root_group()
                .group("g")
                .unwrap()
                .create_soft_link("long", &long_target())
                .unwrap(),
            Op::DelLong => file.delete_link("g/long").unwrap(),
        }
    }
}

fn py_ops(ops: &[Op]) -> String {
    ops.iter()
        .map(|op| match *op {
            Op::Add(i) => format!("    f['g'].create_group('c{i}')\n"),
            Op::Del(i) => format!("    del f['g']['c{i}']\n"),
            Op::AddLong => format!("    f['g']['long'] = h5py.SoftLink('{}')\n", long_target()),
            Op::DelLong => "    del f['g']['long']\n".to_string(),
        })
        .collect()
}

fn adds(r: std::ops::Range<usize>) -> Vec<Op> {
    r.map(Op::Add).collect()
}

fn dels(r: std::ops::Range<usize>) -> Vec<Op> {
    r.map(Op::Del).collect()
}

/// One case per boundary of the rule: a delete leaving `max_compact`, leaving
/// exactly `min_dense`, leaving one fewer, leaving none, and a set that went
/// back to compact before creates brought it back above `min_dense`; and
/// links made after a delete, counted by the next, one of them too large for
/// a header message, which moves the set dense.
#[test]
fn deleted_links_go_back_to_the_header_only_below_min_dense() {
    let Some(interp) = python() else { return };
    let interp = interp.as_path();
    let cases: [(&str, Vec<Op>, bool); 7] = [
        ("left_max_compact", [adds(0..9), dels(0..1)].concat(), true),
        ("left_min_dense", [adds(0..9), dels(0..3)].concat(), true),
        ("below_min_dense", [adds(0..9), dels(0..4)].concat(), false),
        ("left_none", [adds(0..9), dels(0..9)].concat(), false),
        (
            "dip_then_rise",
            [adds(0..9), dels(0..4), adds(9..11)].concat(),
            false,
        ),
        (
            "rise_after_delete",
            [adds(0..9), dels(0..2), adds(9..11), dels(2..5)].concat(),
            true,
        ),
        (
            "long_after_delete",
            [
                adds(0..6),
                dels(0..1),
                vec![Op::AddLong],
                adds(6..8),
                dels(1..2),
                vec![Op::DelLong],
            ]
            .concat(),
            true,
        ),
    ];
    for (label, ops, expect) in cases {
        let dir = tmp_dir(label);
        let (ours, theirs) = (dir.join("ours.h5"), dir.join("theirs.h5"));
        {
            let file = H5File::create(&ours).unwrap();
            file.create_group("g").unwrap();
            run_ops(&file, &ops);
            file.close().unwrap();
        }
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'w', libver='latest') as f:\n\
                 \x20   f.create_group('g')\n{}",
                theirs.display(),
                py_ops(&ops)
            ),
        );
        assert_eq!(dense(interp, &theirs).0, expect, "{label}: libhdf5");
        assert_eq!(dense(interp, &ours).0, expect, "{label}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// A group h5py left dense at seven links keeps them dense through a create
/// and through a delete to `min_dense`, and a delete below it moves them
/// back, as libhdf5 does on the same file.
#[test]
fn a_reopened_dense_group_keeps_its_links_dense_down_to_min_dense() {
    let Some(interp) = python() else { return };
    let interp = interp.as_path();
    let cases: [(&str, Vec<Op>, bool); 3] = [
        ("create", adds(9..10), true),
        ("to_min_dense", dels(2..3), true),
        ("below_min_dense", dels(2..4), false),
    ];
    for (label, ops, expect) in cases {
        let dir = tmp_dir(label);
        let (ours, theirs) = (dir.join("ours.h5"), dir.join("theirs.h5"));
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'w', libver='latest') as f:\n\
                 \x20   g = f.create_group('g')\n\
                 \x20   for i in range(9): g.create_group(f'c{{i}}')\n\
                 \x20   for i in range(2): del g[f'c{{i}}']\n",
                ours.display()
            ),
        );
        assert!(dense(interp, &ours).0, "{label}: fixture");
        std::fs::copy(&ours, &theirs).unwrap();
        {
            let file = H5File::open_rw(&ours).unwrap();
            run_ops(&file, &ops);
            file.close().unwrap();
        }
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r+') as f:\n{}",
                theirs.display(),
                py_ops(&ops)
            ),
        );
        assert_eq!(dense(interp, &theirs).0, expect, "{label}: libhdf5");
        assert_eq!(dense(interp, &ours).0, expect, "{label}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Attributes h5py left dense at seven stay dense when one is rewritten and
/// one added, eight being still within `max_compact`.
#[test]
fn a_reopened_dense_attribute_set_stays_dense() {
    let Some(interp) = python() else { return };
    let interp = interp.as_path();
    let dir = tmp_dir("attrs");
    let (ours, theirs) = (dir.join("ours.h5"), dir.join("theirs.h5"));
    py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'w', libver='latest') as f:\n\
             \x20   g = f.create_group('g')\n\
             \x20   for i in range(10): g.attrs[f'a{{i}}'] = np.int32(i)\n\
             \x20   for i in range(3): del g.attrs[f'a{{i}}']\n",
            ours.display()
        ),
    );
    assert!(dense(interp, &ours).1, "fixture");
    std::fs::copy(&ours, &theirs).unwrap();
    {
        let file = H5File::open_rw(&ours).unwrap();
        let g = file.root_group().group("g").unwrap();
        g.set_attr_string("a5", "five").unwrap();
        g.set_attr_string("new", "y").unwrap();
        file.close().unwrap();
    }
    py(
        interp,
        &format!(
            "with h5py.File(r'{}', 'r+') as f:\n\
             \x20   f['g'].attrs['a5'] = 'five'\n\
             \x20   f['g'].attrs['new'] = 'y'\n",
            theirs.display()
        ),
    );
    assert!(dense(interp, &theirs).1, "libhdf5");
    assert!(dense(interp, &ours).1);
    let read = |p: &std::path::Path| {
        py(
            interp,
            &format!(
                "with h5py.File(r'{}', 'r') as f:\n\
                 \x20   a = f['g'].attrs\n\
                 \x20   print(sorted((k, str(a[k])) for k in a))",
                p.display()
            ),
        )
    };
    assert_eq!(read(&ours), read(&theirs));
    std::fs::remove_dir_all(&dir).ok();
}
