//! An attribute written to an object the reopen kept by its bytes reaches the
//! object's header, as libhdf5 1.14.6 and 2.0 write it (`H5O__attr_create`,
//! H5Oattribute.c:193 at eeba6ab8): into the room chunk 0 has, into a
//! continuation when it has none, by moving a set at `max_compact` to dense
//! storage, and into dense storage already there. Every listing here is the
//! one both libraries give after making the same writes themselves.
//! Fixtures from `fixtures/gen_kept_attr_writes.py`,
//! `fixtures/gen_kept_dataset_reads.py` and `fixtures/gen_kept_shared_attr.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{DatatypeMessage, H5File};

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

const LISTING: &str = r#"
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], "r")
for n in sys.argv[2:]:
    o = f[n]
    try:
        data = np.asarray(o[()]).tolist() if isinstance(o, h5py.Dataset) else sorted(o.keys())
    except Exception:
        data = "unreadable"
    attrs = sorted((a, np.asarray(o.attrs[a]).tolist()) for a in o.attrs)
    dense = h5py.h5o.get_info(o.id).meta_size.attr.index_size > 0
    print(n, data, attrs, "dense" if dense else "compact")
"#;

fn work_copy(fixture: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_attr_writes_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let work = dir.join("work.h5");
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture), &work).unwrap();
    work
}

/// Each libhdf5's listing of `objects` in `path` is `want`.
fn libhdf5_lists(path: &Path, objects: &[&str], want: &[String]) {
    libhdf5_prints(LISTING, path, objects, want);
}

/// What `script` prints for `path` and `objects` in each libhdf5 is `want`.
fn libhdf5_prints(script: &str, path: &Path, objects: &[&str], want: &[String]) {
    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", script])
            .arg(path)
            .args(objects)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let got: Vec<String> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(got, want, "{py}");
    }
}

/// The array attributes, which [`crate_attrs`] leaves out.
const ARRAYS: [&str; 2] = ["f", "big"];

/// `name`'s scalar attributes and their `i32` values, as the crate reads
/// them.
fn crate_attrs(f: &H5File, name: &str) -> Vec<(String, i32)> {
    match f.dataset(name) {
        Ok(d) => scalars(d.attr_names().unwrap(), |a| {
            d.attr(a).unwrap().read_numeric::<i32>().unwrap()
        }),
        Err(_) => {
            let g = f.root_group().group(name).unwrap();
            scalars(g.attr_names().unwrap(), |a| {
                g.attr(a).unwrap().read_numeric::<i32>().unwrap()
            })
        }
    }
}

fn scalars(names: Vec<String>, read: impl Fn(&str) -> i32) -> Vec<(String, i32)> {
    let mut out: Vec<(String, i32)> = names
        .into_iter()
        .filter(|a| !ARRAYS.contains(&a.as_str()))
        .map(|a| {
            let v = read(&a);
            (a, v)
        })
        .collect();
    out.sort();
    out
}

fn numbered(prefix: &str, values: impl IntoIterator<Item = i32>) -> Vec<(String, i32)> {
    values
        .into_iter()
        .enumerate()
        .map(|(i, v)| (format!("{prefix}{i}"), v))
        .collect()
}

fn with(mut attrs: Vec<(String, i32)>, extra: &[(&str, i32)]) -> Vec<(String, i32)> {
    attrs.extend(extra.iter().map(|&(a, v)| (a.to_string(), v)));
    attrs.sort();
    attrs
}

#[test]
fn an_attribute_reaches_a_kept_object_in_each_storage_form() {
    let work = work_copy("tests/fixtures/kept_attr_writes.h5");
    let f = H5File::open_rw(&work).unwrap();
    for (name, v) in [
        ("k/room", 11i32),
        ("k/full", 12),
        ("k/eight", 13),
        ("k/dense", 14),
    ] {
        let d = f.dataset(name).unwrap();
        let attr = d.new_attr::<i32>().shape(()).create("new").unwrap();
        attr.write_numeric(&v).unwrap();
    }
    let dense = f.dataset("k/dense").unwrap();
    dense
        .new_attr::<i32>()
        .shape(())
        .create("a3")
        .unwrap()
        .write_numeric(&33i32)
        .unwrap();
    let sub = f.root_group().group("k/sub").unwrap();
    sub.set_attr_numeric("new", &15i32).unwrap();
    sub.attr("a").unwrap().write_numeric(&55i32).unwrap();

    let want = [
        ("k/room", with(vec![], &[("a", 1), ("new", 11)])),
        ("k/full", with(vec![], &[("a", 1), ("new", 12)])),
        ("k/eight", with(numbered("a", 0..8), &[("new", 13)])),
        (
            "k/dense",
            with(
                numbered("a", [0, 1, 2, 33, 4, 5, 6, 7, 8, 9]),
                &[("new", 14)],
            ),
        ),
        ("k/sub", with(vec![], &[("a", 55), ("new", 15)])),
    ];
    for (name, attrs) in &want {
        assert_eq!(crate_attrs(&f, name), *attrs, "in the session: {name}");
    }
    drop((dense, sub));
    f.close().unwrap();

    let f = H5File::open(&work).unwrap();
    for (name, attrs) in &want {
        assert_eq!(crate_attrs(&f, name), *attrs, "reopened: {name}");
    }
    for name in ["k/room", "k/full", "k/eight", "k/dense"] {
        assert_eq!(
            f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3]
        );
    }
    assert!(f.root_group().group("k").unwrap().attr_names().is_err());

    let list = |a: &[(String, i32)]| {
        let items: Vec<String> = a.iter().map(|(n, v)| format!("('{n}', {v})")).collect();
        format!("[{}]", items.join(", "))
    };
    let full =
        list(&want[1].1).replace("('new', 12)", &format!("('f', {:?}), ('new', 12)", [0; 84]));
    libhdf5_lists(
        &work,
        &["k/room", "k/full", "k/eight", "k/dense", "k/sub", "k/sub/x"],
        &[
            format!("k/room [0, 1, 2, 3] {} compact", list(&want[0].1)),
            format!("k/full [0, 1, 2, 3] {full} compact"),
            format!("k/eight [0, 1, 2, 3] {} dense", list(&want[2].1)),
            format!("k/dense [0, 1, 2, 3] {} dense", list(&want[3].1)),
            format!("k/sub ['x'] {} compact", list(&want[4].1)),
            "k/sub/x [0, 1, 2] [] compact".to_string(),
        ],
    );
}

/// Inside a kept group, and kept for its chunk index, through each way a
/// handle writes an attribute; `in_kept2/d` is `in_kept/d` by another link.
#[test]
fn an_attribute_reaches_an_object_inside_a_kept_group_or_kept_for_its_index() {
    let work = work_copy("tests/fixtures/kept_dataset_reads.h5");
    let f = H5File::open_rw(&work).unwrap();
    let d = f.dataset("in_kept/d").unwrap();
    d.new_attr::<i32>()
        .shape(())
        .create("new")
        .unwrap()
        .write_numeric(&7i32)
        .unwrap();
    f.dataset("in_kept2/d")
        .unwrap()
        .set_attr_typed(
            "n2",
            DatatypeMessage::i32_type(),
            8i32.to_le_bytes().to_vec(),
        )
        .unwrap();
    f.dataset("ea_bad")
        .unwrap()
        .set_attr_typed(
            "new",
            DatatypeMessage::i32_type(),
            7i32.to_le_bytes().to_vec(),
        )
        .unwrap();
    let sub = f.root_group().group("in_kept/sub").unwrap();
    sub.set_attr_numeric("new", &7i32).unwrap();
    sub.attr("a").unwrap().write_numeric(&55i32).unwrap();
    for name in ["nlink_bad", "vds_bad", "unknown_w"] {
        assert!(f.dataset(name).is_err(), "{name}");
    }

    let want = [
        ("in_kept/d", with(vec![], &[("n2", 8), ("new", 7)])),
        ("ea_bad", with(vec![], &[("new", 7)])),
        ("in_kept/sub", with(vec![], &[("a", 55), ("new", 7)])),
        ("in_kept/kid", with(vec![], &[("k", 1)])),
    ];
    for (name, attrs) in &want {
        assert_eq!(crate_attrs(&f, name), *attrs, "in the session: {name}");
    }
    drop((d, sub));
    f.close().unwrap();

    let f = H5File::open(&work).unwrap();
    for (name, attrs) in &want {
        assert_eq!(crate_attrs(&f, name), *attrs, "reopened: {name}");
    }
    assert_eq!(
        f.dataset("in_kept/d").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2]
    );
    libhdf5_lists(
        &work,
        &[
            "in_kept/d",
            "ea_bad",
            "in_kept/sub",
            "in_kept/sub/x",
            "in_kept/kid",
        ],
        &[
            "in_kept/d [0, 1, 2] [('n2', 8), ('new', 7)] compact".to_string(),
            "ea_bad unreadable [('new', 7)] compact".to_string(),
            "in_kept/sub ['x'] [('a', 55), ('new', 7)] compact".to_string(),
            "in_kept/sub/x [0, 1] [] compact".to_string(),
            "in_kept/kid [] [('k', 1)] compact".to_string(),
        ],
    );
}

/// An attribute large enough for the file's shared-message index is shared
/// from the adopted header, as from every other header the close writes.
#[test]
fn an_attribute_on_a_kept_object_is_shared_as_the_file_indexes_it() {
    let work = work_copy("tests/fixtures/kept_attr_writes_sohm.h5");
    let f = H5File::open_rw(&work).unwrap();
    let ea = f.dataset("ea").unwrap();
    ea.new_attr::<i32>()
        .shape([32])
        .create("big")
        .unwrap()
        .write_array(&[5i32; 32])
        .unwrap();
    drop(ea);
    f.close().unwrap();

    let f = H5File::open(&work).unwrap();
    let ea = f.dataset("ea").unwrap();
    assert_eq!(ea.attr_names().unwrap(), ["a", "b", "big"]);
    assert_eq!(
        ea.attr("big").unwrap().read_numeric_as::<i32>().unwrap(),
        [5; 32]
    );
    libhdf5_lists(
        &work,
        &["ea", "plain"],
        &[
            format!(
                "ea unreadable [('a', 1), ('b', [1, 2, 3, 4]), ('big', {:?})] compact",
                [5; 32]
            ),
            "plain [0, 1, 2, 3] [('a', 1)] compact".to_string(),
        ],
    );
}

/// A version-1 header holds every attribute in itself, the one that does
/// not fit chunk 0 in a continuation.
#[test]
fn an_attribute_reaches_a_kept_version_1_header() {
    let work = work_copy("tests/fixtures/kept_attr_writes_v1.h5");
    let f = H5File::open_rw(&work).unwrap();
    let d = f.dataset("k/d").unwrap();
    d.new_attr::<i32>()
        .shape(())
        .create("new")
        .unwrap()
        .write_numeric(&9i32)
        .unwrap();
    d.new_attr::<i32>()
        .shape([40])
        .create("big")
        .unwrap()
        .write_array(&[2i32; 40])
        .unwrap();
    drop(d);
    f.close().unwrap();

    let f = H5File::open(&work).unwrap();
    let d = f.dataset("k/d").unwrap();
    assert_eq!(
        crate_attrs(&f, "k/d"),
        with(vec![], &[("a", 1), ("new", 9)])
    );
    assert_eq!(
        d.attr("big").unwrap().read_numeric_as::<i32>().unwrap(),
        [2; 40]
    );
    assert_eq!(d.read_raw::<i32>().unwrap(), [0, 1, 2, 3]);
    libhdf5_lists(
        &work,
        &["k/d"],
        &[format!(
            "k/d [0, 1, 2, 3] [('a', 1), ('big', {:?}), ('new', 9)] compact",
            [2; 40]
        )],
    );
}

const COMMITTED: &str = r#"
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], "r")
for n in sys.argv[2:]:
    o = f[n]
    try:
        data = o[()].tolist()
    except Exception:
        data = "unreadable"
    attrs = sorted((a, np.asarray(o.attrs[a]).tolist()) for a in o.attrs)
    print(n, data, attrs, o.id.get_type().committed())
print("t", h5py.h5o.get_info(f["t"].id).rc)
"#;

/// A kept header whose datatype message points at a committed type carries
/// the pointer as it was read: the type stays committed and its count is
/// what the file held, as libhdf5 leaves both.
#[test]
fn an_attribute_reaches_a_kept_object_whose_type_is_committed() {
    for (fixture, objects, rc) in [
        ("tests/fixtures/kept_shared_attr.h5", &["ea", "k/d"][..], 3),
        ("tests/fixtures/kept_shared_attr_v1.h5", &["k/d"], 2),
    ] {
        let work = work_copy(fixture);
        let f = H5File::open_rw(&work).unwrap();
        for n in objects {
            f.dataset(n)
                .unwrap()
                .new_attr::<i32>()
                .shape(())
                .create("new")
                .unwrap()
                .write_numeric(&7i32)
                .unwrap();
        }
        f.close().unwrap();

        let f = H5File::open(&work).unwrap();
        for n in objects {
            assert_eq!(
                crate_attrs(&f, n),
                [("new".to_string(), 7)],
                "{fixture} {n}"
            );
        }
        assert_eq!(
            f.dataset("k/d").unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2]
        );
        let mut want: Vec<String> = objects
            .iter()
            .map(|&n| match n {
                "ea" => "ea unreadable [('new', 7)] True".to_string(),
                _ => "k/d [0, 1, 2] [('new', 7)] True".to_string(),
            })
            .collect();
        want.push(format!("t {rc}"));
        libhdf5_prints(COMMITTED, &work, objects, &want);
    }
}
