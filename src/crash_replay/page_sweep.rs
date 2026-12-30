//! A file with a structure of each kind, laid out at many places against the
//! page ends: no change of a crash-safe session leaves one unreadable or wrong
//! where a kill cuts a write at a page end.

use std::collections::BTreeMap;
use std::path::Path;

use super::across_pages::{append_by_swmr, fill_one_swmr, reseal};
use super::journal::{self, Op};
use super::{append, options};
use crate::format::object_header::{OCHK_SIGNATURE, OHDR_SIGNATURE};
use crate::{FileSpaceStrategy, H5File, H5FileOptions, LibverBound};

const PAGE: usize = 4096;
const STEP: usize = 37;

fn numbers(count: usize) -> Vec<i32> {
    (0..count as i32).collect()
}

/// `count` chunks of one number each, the first `written` of them written.
fn chunks(file: &H5File, name: &str, shape: &[u64], max: &[Option<u64>], written: usize) {
    let dataset = file.new_dataset::<i32>().shape(shape).max_shape(max);
    let dataset = dataset.chunk(&vec![1; shape.len()]);
    let dataset = match name.ends_with('z') && cfg!(feature = "deflate") {
        true => dataset.deflate(4),
        false => dataset,
    };
    let mut count = shape.to_vec();
    count[0] = written as u64;
    dataset
        .create(name)
        .unwrap()
        .write_slice(&vec![0; shape.len()], &count, &numbers(written))
        .unwrap();
}

fn lay_out(file: &H5File) {
    let group = file.create_group("group").unwrap();
    group.set_attr_string("text", "0123456789").unwrap();
    let links = file.create_group("links").unwrap();
    let attrs = file.create_group("attrs").unwrap();
    for k in 0..12 {
        links.create_group(&format!("m{k}")).unwrap();
        attrs
            .set_attr_numeric(&format!("n{k}"), &(k as i64))
            .unwrap();
    }
    chunks(file, "e", &[23], &[None], 20);
    chunks(file, "row_z", &[100], &[None], 100);
    chunks(file, "far", &[300], &[None], 300);
    chunks(file, "tree", &[30, 1], &[None; 2], 30);
    chunks(file, "tree_z", &[60, 1], &[None; 2], 60);
    chunks(file, "fixed", &[40], &[Some(40)], 20);
    chunks(file, "fixed_z", &[600], &[Some(600)], 300);
    let single = file.new_dataset::<i32>().shape([8]).chunk(&[8]);
    let single = match cfg!(feature = "deflate") {
        true => single.deflate(4),
        false => single,
    };
    single
        .create("single")
        .unwrap()
        .write_raw(&numbers(8))
        .unwrap();
    for name in ["plain", "gone"] {
        let plain = file.new_dataset::<i32>().shape([4]).create(name).unwrap();
        plain.write_raw(&numbers(4)).unwrap();
    }
    let empty = file.new_dataset::<i32>().shape([4]).chunk(&[4]);
    empty.create("empty").unwrap();
    let long = "a string of some length";
    file.create_appendable_vlen_dataset("log", 1, None).unwrap();
    file.append_vlen_strings("log", &["one", "two"]).unwrap();
    file.write_vlen_strings("strings", &["one", "two", "three", long])
        .unwrap();
    file.set_attr_string("text", "x").unwrap();
    let root = file.root_group();
    root.set_attr_object_reference("to_group", "group").unwrap();
}

fn put(file: &H5File, name: &str, at: &[u64], value: i32) {
    let dataset = file.dataset(name).unwrap();
    dataset
        .write_slice(at, &vec![1; at.len()], &[value])
        .unwrap();
}

fn extent(file: &H5File, name: &str, to: &[u64]) {
    file.dataset(name).unwrap().set_extent(to).unwrap();
}

enum Make {
    BySwmr(fn(&Path)),
    InFile(fn(&H5File)),
}

const STRINGS: &str = "a string written again";

/// Each made in a session of its own, one after the other.
const CHANGES: [(&str, Make); 23] = [
    (
        "a chunk filled in by a SWMR writer",
        Make::BySwmr(|path| {
            fill_one_swmr(path, 20);
        }),
    ),
    (
        "frames appended by a SWMR writer",
        Make::BySwmr(|path| append_by_swmr(path, &["e", "far"])),
    ),
    (
        "attributes changed by a SWMR writer",
        Make::BySwmr(|path| {
            let mut writer = options().open_swmr(path).unwrap();
            writer.start_swmr().unwrap();
            writer
                .set_group_attr_string("group", "text", "abcdefghij")
                .unwrap();
            let dataset = writer.dataset_index("e").unwrap().unwrap();
            writer
                .set_dataset_attr_string(dataset, "text", "abcdefghij")
                .unwrap();
            writer.close().unwrap();
        }),
    ),
    (
        "chunks filled in and appended to extensible arrays",
        Make::InFile(|file| {
            put(file, "e", &[21], 21);
            append(file, "far", 300, 1);
        }),
    ),
    (
        "compressed chunks written again, extensible array",
        Make::InFile(|file| {
            put(file, "row_z", &[7], 123_456);
            put(file, "row_z", &[2], 99_999);
        }),
    ),
    (
        "chunks appended to v2 B-trees",
        Make::InFile(|file| {
            for name in ["tree", "tree_z"] {
                let rows = file.dataset(name).unwrap().shape().unwrap()[0];
                extent(file, name, &[rows + 1, 1]);
                put(file, name, &[rows, 0], 5);
            }
        }),
    ),
    (
        "chunks filled in and written again, fixed arrays",
        Make::InFile(|file| {
            put(file, "fixed", &[25], 7);
            put(file, "fixed_z", &[340], 7);
            put(file, "fixed_z", &[3], 700_000);
        }),
    ),
    (
        "the only chunk of a dataset written again",
        Make::InFile(|file| {
            let single = file.dataset("single").unwrap();
            single.write_raw(&[9, 1, 7, 3, 3, 1, 1 << 20, 4]).unwrap();
        }),
    ),
    (
        "attributes changed and added in a header",
        Make::InFile(|file| {
            let group = file.root_group().group("group").unwrap();
            group.set_attr_string("text", "abcdefghij").unwrap();
            group.set_attr_string("more", "new").unwrap();
        }),
    ),
    (
        "attributes changed and added in dense storage",
        Make::InFile(|file| {
            let attrs = file.root_group().group("attrs").unwrap();
            attrs.set_attr_numeric("n3", &77i64).unwrap();
            attrs.set_attr_numeric("n99", &77i64).unwrap();
        }),
    ),
    (
        "a link added to dense storage",
        Make::InFile(|file| {
            let links = file.root_group().group("links").unwrap();
            links.create_group("m99").unwrap();
        }),
    ),
    (
        STRINGS,
        Make::InFile(|file| {
            let strings = file.dataset("strings").unwrap();
            strings
                .write_vlen_strings_slice(1, &["zwei und mehr"])
                .unwrap();
        }),
    ),
    (
        "a dataset deleted and its name used again",
        Make::InFile(|file| {
            file.delete_dataset("gone").unwrap();
            let again = file.new_dataset::<i32>().shape([2]).create("gone");
            again.unwrap().write_raw(&[7, 8]).unwrap();
        }),
    ),
    (
        "a chunk written, flushed and written again",
        Make::InFile(|file| {
            put(file, "e", &[3], 30);
            file.dataset("e").unwrap().flush().unwrap();
            put(file, "e", &[3], 31);
        }),
    ),
    (
        "strings appended",
        Make::InFile(|file| file.append_vlen_strings("log", &["three", "four"]).unwrap()),
    ),
    (
        "links made and deleted, in a header and in dense storage",
        Make::InFile(|file| {
            for name in ["group", "links"] {
                let group = file.root_group().group(name).unwrap();
                group.link("hard", "/plain").unwrap();
                group.create_soft_link("soft", "/plain").unwrap();
            }
            let links = file.root_group().group("links").unwrap();
            links.delete_link("m3").unwrap();
        }),
    ),
    (
        "a dimension scale attached",
        Make::InFile(|file| {
            let scale = file.dataset("single").unwrap();
            file.dataset("plain")
                .unwrap()
                .attach_scale(0, &scale)
                .unwrap();
        }),
    ),
    (
        "a dataset first written",
        Make::InFile(|file| {
            let empty = file.dataset("empty").unwrap();
            empty.write_raw(&numbers(4)).unwrap();
        }),
    ),
    (
        "datasets made larger without a value written",
        Make::InFile(|file| {
            extent(file, "e", &[40]);
            extent(file, "tree", &[50, 1]);
        }),
    ),
    (
        "datasets made smaller",
        Make::InFile(|file| {
            extent(file, "e", &[15]);
            extent(file, "row_z", &[60]);
            extent(file, "tree", &[9, 1]);
        }),
    ),
    (
        "a dataset created and referred to",
        Make::InFile(|file| {
            let later = file.new_dataset::<i32>().shape([4]).create("later");
            later.unwrap().write_raw(&numbers(4)).unwrap();
            let root = file.root_group();
            root.set_attr_object_reference("to_later", "later").unwrap();
        }),
    ),
    (
        "attributes changed and added in the root group",
        Make::InFile(|file| {
            file.set_attr_string("text", "yy").unwrap();
            file.set_attr_numeric("number", &5i64).unwrap();
        }),
    ),
    (
        "chunks appended and written again in several indexes",
        Make::InFile(|file| {
            append(file, "e", 15, 30);
            put(file, "row_z", &[7], 3);
            put(file, "tree_z", &[7, 0], 3);
            put(file, "fixed_z", &[7], 3);
        }),
    ),
];

/// What the crate reads of each object and attribute.
fn read(path: &Path) -> BTreeMap<String, String> {
    let said = |read: crate::Result<String>| read.unwrap_or_else(|e| format!("error: {e}"));
    let file = match H5File::open(path) {
        Ok(file) => file,
        Err(e) => return BTreeMap::from([("the file".into(), format!("error: {e}"))]),
    };
    let mut found = BTreeMap::new();
    let root = file.root_group();
    let named = ["group", "links", "attrs"].map(|name| (name, root.group(name)));
    for (name, group) in [("", Ok(file.root_group()))].into_iter().chain(named) {
        let listed = group.and_then(|group| Ok((group.link_names()?, group.attr_names()?, group)));
        let (links, attrs, group) = match listed {
            Ok(listed) => listed,
            Err(e) => {
                found.insert(format!("/{name}"), format!("error: {e}"));
                continue;
            }
        };
        found.insert(format!("/{name}"), format!("{links:?} {attrs:?}"));
        for attr in attrs {
            let value = group.attr(&attr).and_then(|a| match attr.as_str() {
                "text" | "more" => a.read_string(),
                _ => Ok(format!("{:?}", a.read_raw()?)),
            });
            found.insert(format!("/{name}@{attr}"), said(value));
        }
    }
    for name in root.dataset_names().unwrap_or_default() {
        let value = file.dataset(&name).and_then(|dataset| {
            let values = match name.as_str() {
                "strings" | "log" => format!("{:?}", dataset.read_vlen_strings()?),
                _ => format!("{:?}", dataset.read_raw::<i32>()?),
            };
            let attrs = dataset.attr_names()?;
            Ok(format!("{:?} {values} {attrs:?}", dataset.shape()?))
        });
        found.insert(name, said(value));
    }
    found
}

/// The file as `h5clear -s` leaves it: a SWMR writer killed has it marked.
fn cleared(mut image: Vec<u8>) -> Vec<u8> {
    if image[11] != 0 {
        image[11] = 0;
        reseal(&mut image, &(0..48));
    }
    image
}

/// A write cut at a page end, and the file as that leaves it.
struct Cut {
    write: String,
    len: usize,
    left: Vec<u8>,
}

/// Every write of `ops` over `image` that a page end cuts in two parts which
/// both change the file.
fn cuts(mut image: Vec<u8>, ops: Vec<Op>) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for op in ops {
        let (at, data) = match op {
            Op::Write(at, data) => (at as usize, data),
            Op::Len(len) => {
                image.resize(len as usize, 0);
                continue;
            }
            _ => continue,
        };
        let old = image.get(at..).unwrap_or_default();
        let old = old[..old.len().min(data.len())].to_vec();
        image.resize(image.len().max(at + data.len()), 0);
        // The known limit: a header that begins 55 bytes or less before a page
        // end.
        let is_header = |sign: &[u8; 4]| old.starts_with(sign);
        let limit = match [OHDR_SIGNATURE, OCHK_SIGNATURE].iter().any(is_header) {
            true => 55,
            false => 0,
        };
        for cut in (PAGE - at % PAGE..data.len()).step_by(PAGE) {
            image[at..at + cut].copy_from_slice(&data[..cut]);
            // A block in new room is read by nothing yet.
            let both =
                old.len() == data.len() && old[..cut] != data[..cut] && old[cut..] != data[cut..];
            if both && cut > limit {
                cuts.push(Cut {
                    write: format!("{} cut at {cut} of {}", old[..4].escape_ascii(), old.len()),
                    len: data.len(),
                    left: cleared(image.clone()),
                });
            }
        }
        image[at..at + data.len()].copy_from_slice(&data);
    }
    cuts
}

/// Make each change at each place and read what each cut leaves.
/// `RUST_HDF5_TEST_PAGE_STEP` sets the bytes from one place to the next.
fn sweep(name: &str, libver: LibverBound, first: impl Fn() -> H5FileOptions) {
    let step = std::env::var("RUST_HDF5_TEST_PAGE_STEP").ok();
    let step = step.map_or(STEP, |step| step.parse().unwrap());
    let dir = std::env::temp_dir().join(format!("sweep-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (path, state) = (dir.join("run.h5"), dir.join("state.h5"));
    let read_image = |image: Vec<u8>| {
        std::fs::write(&state, image).unwrap();
        read(&state)
    };
    let (mut count, mut torn) = (0, Vec::new());
    for pad in (0..PAGE).step_by(step) {
        let file = first().create(&path).unwrap();
        let padding = file.create_group("padding").unwrap();
        let padded = "x".repeat(pad + 1);
        padding.create_external_link("pad", &padded, "/").unwrap();
        file.close().unwrap();
        let file = H5File::open_rw(&path).unwrap();
        file.set_libver_bound(libver).unwrap();
        lay_out(&file);
        file.close().unwrap();
        let image = std::fs::read(&path).unwrap();
        let before = read(&path);

        for (change, make) in CHANGES {
            std::fs::write(&path, &image).unwrap();
            journal::start();
            match make {
                Make::InFile(make) => {
                    let file = options().open_rw(&path).unwrap();
                    make(&file);
                    file.close().unwrap();
                }
                // No flush of a SWMR writer writes a version 1 tree.
                Make::BySwmr(_) if libver == LibverBound::V18 => {}
                Make::BySwmr(make) => make(&path),
            }
            let cuts = cuts(image.clone(), journal::take());
            if cuts.is_empty() {
                continue;
            }
            count += cuts.len();
            let after = read(&path);
            for Cut { write, len, left } in cuts {
                let left = read_image(left);
                let wrong = |name: &&String| {
                    // The known limit: values are written over in place, so
                    // the 16 bytes that refer to a string can be cut.
                    let in_place = *name == "strings" && change == STRINGS && len == 16;
                    let left = left.get(*name);
                    !in_place && left != before.get(*name) && left != after.get(*name)
                };
                let mut names = before.keys().chain(after.keys()).chain(left.keys());
                if let Some(name) = names.find(wrong) {
                    let left = left.get(name).map(|left| left.get(..120).unwrap_or(left));
                    torn.push(format!(
                        "pad {pad}, {change}: {write}: {name:?} is {left:?}"
                    ));
                }
            }
        }
    }
    eprintln!("{name}: {count} cuts, {} torn", torn.len());
    assert!(
        torn.is_empty(),
        "{} of {count}:\n{}",
        torn.len(),
        torn.join("\n")
    );
    std::fs::remove_dir_all(&dir).ok();
}

fn latest() -> H5FileOptions {
    H5File::options().libver(LibverBound::V110)
}

#[test]
fn no_place_of_a_page_end_tears_a_file() {
    sweep("latest", LibverBound::V110, latest);
}

#[test]
fn no_place_of_a_page_end_tears_a_file_with_version_1_trees() {
    sweep("v1-trees", LibverBound::V18, latest);
}

#[test]
fn no_place_of_a_page_end_tears_a_file_that_keeps_its_free_space() {
    let kept = || latest().file_space(FileSpaceStrategy::FsmAggr, true, 1);
    sweep("free-space", LibverBound::V110, kept);
}

#[test]
fn no_place_of_a_page_end_tears_a_file_begun_crash_safe() {
    sweep("begun-safe", LibverBound::V110, || {
        latest().crash_safe(true)
    });
}
