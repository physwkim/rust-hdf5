//! An empty object, link or attribute name, which every libhdf5 call that
//! takes one refuses before it looks anything up (`H5VL_setup_name_args`
//! and the argument checks of H5G.c, H5D.c, H5A.c, H5L.c, H5O.c,
//! H5Tcommit.c, H5R.c): `""` is not the root group, `/` and `.` are. Each
//! line of `fixtures/empty_name.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixture from `fixtures/gen_empty_name.py`.

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/empty_name.h5";

fn temp(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_empty_name_{label}_{}.h5",
        std::process::id()
    ))
}

/// Whether `got` is the refusal of an empty name, not an absence or a
/// success.
fn refused<T>(got: rust_hdf5::Result<T>) -> bool {
    matches!(got, Err(Hdf5Error::InvalidState(m)) if m.contains("empty string"))
}

/// The crate's calls for one libhdf5 call of the plan, each `true` when it
/// refuses the empty name; `None` for a call the open mode has no
/// counterpart for.
fn calls(op: &str, file: &H5File, writer: bool) -> Option<Vec<bool>> {
    let root = file.root_group();
    let g = root.group("g").unwrap();
    let d = file.dataset("d").unwrap();
    Some(match (op, writer) {
        ("gopen_root", _) => vec![refused(root.group(""))],
        ("gopen_group", _) => vec![refused(g.group(""))],
        ("dopen", false) => vec![refused(file.dataset(""))],
        ("dopen", true) => vec![
            refused(file.dataset("")),
            refused(file.dataset_writer("")),
            refused(g.dataset_writer("")),
        ],
        ("topen", _) => vec![
            refused(file.named_datatype("")),
            refused(root.named_datatype("")),
        ],
        ("lexists", false) => {
            let reader = SwmrFileReader::open(FIXTURE).unwrap();
            vec![refused(reader.has_group(""))]
        }
        ("lget_info", _) => vec![refused(root.link_class("")), refused(g.link_class(""))],
        ("aopen_root", _) => vec![
            refused(file.attr("")),
            refused(file.attr_string("")),
            refused(file.attr_unreadable_reason("")),
        ],
        ("aopen_group", _) => vec![refused(g.attr("")), refused(g.attr_unreadable_reason(""))],
        ("aopen_dataset", _) => vec![refused(d.attr("")), refused(d.attr_unreadable_reason(""))],
        ("aopen_by_name_obj", false) => {
            let mut reader = SwmrFileReader::open(FIXTURE).unwrap();
            vec![
                refused(reader.group_attr_names("")),
                refused(reader.group_attr_string("", "r")),
            ]
        }
        ("oget_info_by_name", false) => vec![refused(file.object_message_flags(""))],
        ("gcreate", true) => vec![refused(file.create_group("")), refused(g.create_group(""))],
        ("dcreate", true) => vec![
            refused(file.new_dataset::<i32>().shape([1]).create("")),
            refused(g.new_dataset::<i32>().shape([1]).create("")),
            refused(file.write_vlen_strings("", &["a"])),
        ],
        ("tcommit", true) => vec![refused(
            file.commit_datatype("", DatatypeMessage::i32_type()),
        )],
        ("ldelete", true) => vec![
            refused(file.delete_link("")),
            refused(file.delete_dataset("")),
            refused(file.delete_group("")),
        ],
        ("lcreate_soft_name", true) => vec![refused(file.create_soft_link("", "/g"))],
        ("lcreate_soft_target", true) => vec![file.create_soft_link("s", "").is_err()],
        ("lcreate_hard_cur", true) => vec![refused(root.link("h", ""))],
        ("lcreate_ext_obj", true) => vec![file.create_external_link("e", "x.h5", "").is_err()],
        ("acreate_group", true) => vec![refused(g.set_attr_numeric("", &1i32))],
        ("acreate_root", true) => vec![refused(file.set_attr_string("", "v"))],
        ("acreate_dataset", true) => {
            let d = file.dataset_writer("d").unwrap();
            vec![
                refused(d.set_attr_typed("", DatatypeMessage::i32_type(), vec![0; 4])),
                refused(d.new_attr::<i32>().shape(()).create("")),
            ]
        }
        ("acreate_by_name_obj", true) => {
            let path = temp("swmr");
            let mut swmr = SwmrFileWriter::create(&path).unwrap();
            let got = vec![
                refused(swmr.set_group_attr_string("", "k", "v")),
                refused(swmr.create_group("", "g")),
                refused(swmr.create_hard_link("", "h", "/")),
                refused(swmr.write_string_dataset("", &["a"])),
            ];
            swmr.close().unwrap();
            std::fs::remove_file(&path).ok();
            got
        }
        ("rcreate_object", true) => vec![refused(file.set_attr_object_reference("r2", ""))],
        _ => return None,
    })
}

fn check(file: &H5File, writer: bool) -> Vec<String> {
    let plan = std::fs::read_to_string("tests/fixtures/empty_name.txt").unwrap();
    let mut wrong = Vec::new();
    for line in plan.lines() {
        let (op, answer) = line.split_once(' ').unwrap();
        assert_eq!(answer, "ERR", "{line}");
        if let Some(got) = calls(op, file, writer) {
            if got.contains(&false) {
                wrong.push(format!("{op}: {got:?}"));
            }
        }
    }
    wrong
}

#[test]
fn an_empty_name_is_refused_read_only() {
    let wrong = check(&H5File::open(FIXTURE).unwrap(), false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn an_empty_name_is_refused_read_write() {
    let path = temp("rw");
    std::fs::copy(FIXTURE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let wrong = check(&file, true);
    // An attribute reference names its attribute as `H5Rcreate_attr` takes
    // it, which refuses an empty one (H5R.c:293-294 at eeba6ab8).
    let refs = file
        .new_dataset::<u64>()
        .std_region_references()
        .shape([1])
        .create("refs")
        .unwrap();
    let attr_ref = refused(refs.write_attribute_references(&[("/g", "")]));
    drop((refs, file));
    std::fs::remove_file(&path).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(attr_ref);
}
