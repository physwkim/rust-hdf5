//! Which virtual dataset mappings libhdf5 takes: `H5Pset_virtual` checks
//! each against the virtual and source dataspaces it is given
//! (`H5D_virtual_check_mapping_pre` and `_post`, H5Dvirtual.c:192-322 at
//! eeba6ab8), and `H5Dcreate` the virtual selections against the dataset's
//! extent (`H5D_virtual_check_min_dims`, :391-421). Each line of
//! `fixtures/virtual_mapping_checks-<version>.txt` is one mapping and the
//! answer of that libhdf5 (1.14.6 and 2.0.0 agree, reasons included);
//! fixtures from `fixtures/gen_virtual_mapping_checks.py`.

use rust_hdf5::format::selection::UNLIMITED;
use rust_hdf5::{H5File, Hyperslab, PointSelection, RegularHyperslab, Selection};

const ANSWERS: [&str; 2] = [
    "tests/fixtures/virtual_mapping_checks-1.14.6.txt",
    "tests/fixtures/virtual_mapping_checks-2.0.0.txt",
];
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_virtual_mapping_checks_{tag}_{}.h5",
        std::process::id()
    )))
}

/// One fixture line: the case's fields, and `None` where libhdf5 took it or
/// the reason it refused it.
struct Case {
    name: String,
    fields: Vec<String>,
    refused: Option<String>,
}

fn cases(path: &str) -> Vec<Case> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| {
            let mut words = line.split(' ');
            let fields: Vec<String> = words.by_ref().take(8).map(str::to_owned).collect();
            let answer: Vec<&str> = words.collect();
            let refused = match answer[0] {
                "ok" => None,
                "ERR" => Some(answer[1..].join(" ")),
                other => panic!("{path}: answer {other}"),
            };
            Case {
                name: fields[0].clone(),
                fields,
                refused,
            }
        })
        .collect()
}

/// `None` for "-", a scalar extent or no maximum.
fn extent(field: &str) -> Option<Vec<u64>> {
    (field != "-").then(|| {
        field
            .split('x')
            .map(|d| {
                if d == "U" {
                    UNLIMITED
                } else {
                    d.parse().unwrap()
                }
            })
            .collect()
    })
}

fn selection(field: &str, rank: usize) -> Selection {
    match field {
        "all" => Selection::All,
        "none" => Selection::None,
        "points" => Selection::Points(PointSelection {
            rank,
            points: vec![vec![0; rank]],
        }),
        h => {
            let parts: Vec<Vec<u64>> = h["h:".len()..]
                .split(';')
                .map(|p| {
                    p.split(',')
                        .map(|v| {
                            if v == "U" {
                                UNLIMITED
                            } else {
                                v.parse().unwrap()
                            }
                        })
                        .collect()
                })
                .collect();
            Selection::Hyperslab {
                rank: parts[0].len(),
                form: Hyperslab::Regular(RegularHyperslab {
                    start: parts[0].clone(),
                    stride: parts[1].clone(),
                    count: parts[2].clone(),
                    block: parts[3].clone(),
                }),
            }
        }
    }
}

/// The crate's create of `case` in `file`, under the case's name.
fn create(file: &H5File, case: &Case) -> rust_hdf5::Result<()> {
    let [_, vsel, sfile, sdset, sdims, ssel, dims, maxdims] = &case.fields[..] else {
        panic!("{}: fields", case.name)
    };
    let dims = extent(dims);
    let source_dims = extent(sdims).unwrap_or_default();
    let builder = file.new_dataset::<i32>();
    let builder = match &dims {
        Some(d) => builder.shape(d),
        None => builder.scalar(),
    };
    let builder = match extent(maxdims) {
        Some(max) => builder.max_shape(
            &max.iter()
                .map(|&m| (m != UNLIMITED).then_some(m))
                .collect::<Vec<_>>(),
        ),
        None => builder,
    };
    builder
        .virtual_mapping(
            selection(vsel, dims.as_ref().map_or(0, Vec::len)),
            sfile,
            sdset,
            &source_dims,
            selection(ssel, source_dims.len()),
        )
        .create(&case.name)
        .map(|_| ())
}

#[test]
fn a_mapping_is_taken_or_refused_as_libhdf5_does() {
    let reference = cases(ANSWERS[0]);
    for answers in ANSWERS {
        let cases = cases(answers);
        assert_eq!(
            cases.iter().map(|c| &c.fields).collect::<Vec<_>>(),
            reference.iter().map(|c| &c.fields).collect::<Vec<_>>(),
            "{answers}: another case list"
        );
        let ours = scratch("twin");
        let file = H5File::create(&ours.0).unwrap();
        for case in &cases {
            match (create(&file, case), &case.refused) {
                (Ok(()), None) => {}
                (Err(e), Some(reason)) => assert!(
                    e.to_string().contains(reason.as_str()),
                    "{answers} {}: refused with {e}, libhdf5 says {reason}",
                    case.name
                ),
                (Ok(()), Some(reason)) => {
                    panic!("{answers} {}: taken, libhdf5 says {reason}", case.name)
                }
                (Err(e), None) => panic!("{answers} {}: refused with {e}", case.name),
            }
        }
        file.close().unwrap();
    }
}

/// Every mapping the crate takes makes a dataset each libhdf5 opens, which
/// runs `H5D_virtual_check_min_dims` again (H5Dvirtual.c:2723).
#[test]
fn every_dataset_the_crate_takes_opens_in_libhdf5() {
    let ours = scratch("opens");
    let file = H5File::create(&ours.0).unwrap();
    let taken: Vec<String> = cases(ANSWERS[0])
        .iter()
        .filter(|case| create(&file, case).is_ok())
        .map(|case| case.name.clone())
        .collect();
    file.close().unwrap();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args([
                "-I",
                "-c",
                "import sys, h5py\n\
                 f = h5py.File(sys.argv[1], 'r')\n\
                 for name in sys.argv[2:]:\n\
                 \x20   f[name].shape\n",
            ])
            .arg(&ours.0)
            .args(&taken)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// A source selection is made in its source dataspace, so the two have one
/// rank in libhdf5; the crate, given them apart, refuses two.
#[test]
fn a_source_selection_of_another_rank_than_its_shape_is_refused() {
    let ours = scratch("rank");
    let file = H5File::create(&ours.0).unwrap();
    let err = file
        .new_dataset::<i32>()
        .shape([4])
        .virtual_mapping(
            Selection::All,
            "src.h5",
            "s",
            [4u64],
            selection("h:0,0;1,1;1,1;2,2", 2),
        )
        .create("v")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(err.contains("rank 2"), "{err}");
    file.close().unwrap();
}
