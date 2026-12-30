//! A file with a structure of each kind, laid out at many places against the
//! page ends: no change of a crash-safe session leaves one unreadable or wrong
//! where a kill cuts a write at a page end, or, at one place, between two
//! writes.

use std::collections::BTreeMap;
use std::path::Path;

use super::across_pages::{append_by_swmr, fill_one_swmr, reseal, set_attr};
use super::journal::{self, Op};
use super::{append, cleared, is_marked, options, PAGE};
use crate::dataset::DatasetBuilder;
use crate::format::checksum::checksum_metadata;
use crate::format::object_header::OHDR_SIGNATURE;
use crate::{FileSpaceStrategy, H5File, H5FileOptions, LibverBound};

const STEP: usize = 37;

fn numbers(count: usize) -> Vec<i32> {
    (0..count as i32).collect()
}

/// A filter in every build: chunks without one are written over in place.
fn filtered(dataset: DatasetBuilder<i32>) -> DatasetBuilder<i32> {
    match cfg!(feature = "deflate") {
        true => dataset.deflate(4),
        false => dataset.shuffle(),
    }
}

/// `count` chunks of one number each, the first `written` of them written.
fn chunks(file: &H5File, name: &str, shape: &[u64], max: &[Option<u64>], written: usize) {
    let dataset = file.new_dataset::<i32>().shape(shape).max_shape(max);
    let dataset = dataset.chunk(&vec![1; shape.len()]);
    let dataset = match name.ends_with('z') {
        true => filtered(dataset),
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
    filtered(single)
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

/// The value of an attribute added in a session of its own, which goes to a
/// block beside its object's header.
const LATE: [i64; 40] = [7; 40];

/// A header with room left is in one block, and no header is as old as now:
/// have two in more than one, and all of them old.
fn add_and_age(path: &Path, libver: LibverBound) {
    let file = H5File::open_rw(path).unwrap();
    file.set_libver_bound(libver).unwrap();
    file.set_track_times(true).unwrap();
    for name in ["/group", "e"] {
        set_attr(&file, name, "late", &LATE);
    }
    file.close().unwrap();
    let mut image = std::fs::read(path).unwrap();
    let mut from = 0;
    while let Some(at) = image[from..].windows(4).position(|w| w == OHDR_SIGNATURE) {
        let at = from + at;
        from = at + 4;
        if let Some(end) = timed(&image[at..]) {
            image[at + TIMES.start..at + TIMES.end].fill(1);
            reseal(&mut image, &(at..at + end));
        }
    }
    std::fs::write(path, image).unwrap();
}

/// Where a version 2 header has its times.
const TIMES: std::ops::Range<usize> = 6..22;

/// The length of the version 2 header block `image` begins with, if it has
/// times.
fn timed(image: &[u8]) -> Option<usize> {
    let flags = image[5];
    let at = TIMES.end + if flags & 0x10 != 0 { 4 } else { 0 };
    let width = 1 << (flags & 3);
    let size = image[at..at + width].iter().rev();
    let size = size.fold(0, |size, &byte| size << 8 | usize::from(byte));
    let end = at + width + size + 4;
    (flags & 0x20 != 0 && image[end - 4..end] == checksum_metadata(&image[..end - 4]).to_le_bytes())
        .then_some(end)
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
const AGAIN: &str = "a chunk written, flushed and written again";

/// Each made in a session of its own, one after the other.
const CHANGES: [(&str, Make); 24] = [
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
            let late = LATE.map(|v| v << 32 | 0x5a5a);
            writer
                .set_group_attr_array("group", "late", &[40], &late)
                .unwrap();
            let dataset = writer.dataset_index("e").unwrap().unwrap();
            writer
                .set_dataset_attr_array(dataset, "late", &[40], &late)
                .unwrap();
            writer.flush().unwrap();
            writer
                .set_dataset_attr_string(dataset, "text", "abcdefghij")
                .unwrap();
            writer.close().unwrap();
        }),
    ),
    (
        "the only chunk of a dataset moved by a SWMR writer",
        Make::BySwmr(|path| {
            let mut writer = options().open_swmr(path).unwrap();
            writer.start_swmr().unwrap();
            let dataset = writer.dataset_index("single").unwrap().unwrap();
            let values: Vec<u8> = (1..=32u8).map(|k| k.wrapping_mul(151)).collect();
            writer.write_chunks_at(dataset, &[(&[0], &values)]).unwrap();
            writer.flush().unwrap();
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
        AGAIN,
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
            let mut attrs = dataset.attr_names()?;
            for attr in &mut attrs {
                if attr == "late" {
                    *attr += &format!("{:?}", dataset.attr(attr)?.read_raw()?);
                }
            }
            Ok(format!("{:?} {values} {attrs:?}", dataset.shape()?))
        });
        found.insert(name, said(value));
    }
    found
}

/// The names of each object below the root group and the groups in it, by the
/// address of its header.
fn objects(image: &[u8], path: &Path) -> BTreeMap<u64, Vec<String>> {
    let reader = crate::io::Hdf5Reader::open(path).unwrap();
    // Where a version 2 or 3 superblock names the root group.
    let root = u64::from_le_bytes(image[36..44].try_into().unwrap());
    let mut found = BTreeMap::from([(root, vec!["/".to_string()])]);
    let mut groups = vec![(root, String::new())];
    while let Some((group, path)) = groups.pop() {
        for (name, at) in reader.search_visit(group).unwrap().unwrap().links {
            let name = format!("{path}/{}", String::from_utf8(name).unwrap());
            if path.is_empty() && ["/group", "/links", "/attrs"].contains(&name.as_str()) {
                groups.push((at, name.clone()));
            }
            found.entry(at).or_default().push(name);
        }
    }
    found
}

/// What a file says: each object and attribute, and the names of each header.
struct Said {
    values: BTreeMap<String, String>,
    names: BTreeMap<u64, Vec<String>>,
}

/// [`read`] of a file every part of which can be read.
fn read_whole(path: &Path) -> Said {
    let values = read(path);
    for (name, value) in &values {
        assert!(!value.contains("error: "), "{name:?} is {value}");
    }
    assert!(values.len() > 20, "{values:?}");
    let names = objects(&std::fs::read(path).unwrap(), path);
    Said { values, names }
}

/// Whether the object with its header at `at` is another in `new` than in
/// `old`: what it says, or where its links lead.
fn is_changed(at: u64, old: &Said, new: &Said) -> bool {
    let Some(names) = old.names.get(&at) else {
        return true;
    };
    let value = |said: &Said, name: &str| -> Vec<String> {
        let of = |key: &str| key.split('@').next().unwrap().trim_start_matches('/') == &name[1..];
        let values = said.values.iter().filter(|(key, _)| of(key));
        let values = values.map(|(key, value)| key.clone() + value);
        let within =
            |link: &&String| link.rsplit_once('/').unwrap().0 == name.trim_end_matches('/');
        let links = said.names.iter().flat_map(|(at, links)| {
            let links = links.iter().filter(within).filter(|link| *link != "/");
            links.map(move |link| format!("{link} at {at}"))
        });
        values.chain(links).collect()
    };
    new.names.get(&at) != Some(names) || value(old, &names[0]) != value(new, &names[0])
}

/// The file as a kill leaves it, in or after a write.
struct State {
    write: String,
    /// The header a page end cuts in its first 55 bytes.
    header: Option<u64>,
    len: usize,
    whole: bool,
    /// Whether a SWMR writer had it.
    marked: bool,
    left: Vec<u8>,
}

/// Of the writes `ops` over `image` every one that a page end cuts in two
/// parts which both change the file; and with `whole`, each of them made. And
/// how many of the writes a page end is in.
fn states(mut image: Vec<u8>, ops: Vec<Op>, whole: bool) -> (Vec<State>, usize) {
    let mut met = 0;
    let mut states = Vec::new();
    let mut left = |write: String, header, len, whole, image: &[u8]| {
        states.push(State {
            write,
            header,
            len,
            whole,
            marked: is_marked(image),
            left: cleared(image.to_vec()),
        })
    };
    for op in ops {
        let (at, data) = match op {
            Op::Write(at, data) => (at as usize, data),
            Op::Len(len) => {
                image.resize(len as usize, 0);
                if whole {
                    left(format!("length {len}"), None, 0, true, &image);
                }
                continue;
            }
            _ => continue,
        };
        let old = image.get(at..).unwrap_or_default();
        let old = old[..old.len().min(data.len())].to_vec();
        image.resize(image.len().max(at + data.len()), 0);
        let same_len = old.len() == data.len();
        for cut in (PAGE - at % PAGE..data.len()).step_by(PAGE) {
            met += 1;
            image[at..at + cut].copy_from_slice(&data[..cut]);
            // A block in new room is read by nothing yet.
            let both = same_len && old[..cut] != data[..cut] && old[cut..] != data[cut..];
            if both {
                let write = format!("{} cut at {cut} of {}", old[..4].escape_ascii(), old.len());
                let header = (cut <= 55 && old.starts_with(&OHDR_SIGNATURE)).then_some(at as u64);
                left(write, header, data.len(), false, &image);
            }
        }
        image[at..at + data.len()].copy_from_slice(&data);
        if whole {
            let sign = data[..data.len().min(4)].escape_ascii();
            left(format!("{sign} at {at}"), None, data.len(), true, &image);
        }
    }
    (states, met)
}

/// Whether every value `left` lists is the one `old` or `new` has there.
fn is_mix(left: Option<&String>, old: Option<&String>, new: Option<&String>) -> bool {
    let (Some(left), Some(old), Some(new)) = (left, old, new) else {
        return false;
    };
    let [left, old, new] = [left, old, new].map(|said| said.split(", ").collect::<Vec<_>>());
    let mut each = left.iter().zip(&old).zip(&new);
    left.len() == old.len()
        && left.len() == new.len()
        && each.all(|((left, old), new)| left == old || left == new)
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
    let (mut count, mut places, mut met, mut torn) = (0, 0, 0, Vec::new());
    // Of each change: the sessions that wrote, and the states read, between
    // two writes and of a file a SWMR writer had.
    let mut judged = CHANGES.map(|_| (0, 0, 0));
    for pad in (0..PAGE).step_by(step) {
        let file = first().create(&path).unwrap();
        let padding = file.create_group("padding").unwrap();
        let padded = "x".repeat(pad + 1);
        padding.create_external_link("pad", &padded, "/").unwrap();
        file.close().unwrap();
        let file = H5File::open_rw(&path).unwrap();
        file.set_libver_bound(libver).unwrap();
        file.set_track_times(true).unwrap();
        lay_out(&file);
        file.close().unwrap();
        add_and_age(&path, libver);
        places += 1;
        let image = std::fs::read(&path).unwrap();
        let before = read_whole(&path);

        for ((change, make), judged) in CHANGES.into_iter().zip(&mut judged) {
            std::fs::write(&path, &image).unwrap();
            journal::start();
            match make {
                Make::InFile(make) => {
                    let file = options().open_rw(&path).unwrap();
                    make(&file);
                    file.close().unwrap();
                }
                // No flush of a SWMR writer writes a version 1 tree.
                Make::BySwmr(_) if libver == LibverBound::V18 => {
                    judged.0 += 1;
                    continue;
                }
                Make::BySwmr(make) => make(&path),
            }
            let ops = journal::take();
            judged.0 += usize::from(ops.iter().any(|op| matches!(op, Op::Write(..))));
            let (states, ends) = states(image.clone(), ops, pad == 0);
            met += ends;
            if states.is_empty() {
                continue;
            }
            let after = read_whole(&path);
            for state in states {
                let State {
                    write,
                    header,
                    len,
                    whole,
                    ..
                } = state;
                // The known limit: a header the session changes that begins
                // 55 bytes or less before a page end.
                if header.is_some_and(|at| is_changed(at, &before, &after)) {
                    continue;
                }
                count += usize::from(!whole);
                judged.1 += usize::from(whole);
                judged.2 += usize::from(state.marked);
                let left = read_image(state.left);
                let wrong = |name: &&String| {
                    // The known limit: values are written over in place, so
                    // the 16 bytes that refer to a string can be cut.
                    let in_place = *name == "strings" && change == STRINGS && len == 16;
                    // Flushed, it is neither what was nor what will be.
                    let between = *name == "e" && change == AGAIN && whole;
                    let [left, before, after] =
                        [&left, &before.values, &after.values].map(|said| said.get(*name));
                    // Two chunks were written again, each beside.
                    let some = whole && name.ends_with("_z") && is_mix(left, before, after);
                    !in_place && !between && !some && left != before && left != after
                };
                let mut names = (before.values.keys())
                    .chain(after.values.keys())
                    .chain(left.keys());
                if let Some(name) = names.find(wrong) {
                    let left = left.get(name).map(|left| left.get(..120).unwrap_or(left));
                    torn.push(format!(
                        "pad {pad}, {change}: {write}: {name:?} is {left:?}"
                    ));
                }
            }
        }
    }
    eprintln!(
        "{name}: a page end in {met} writes, {count} cuts, {} torn",
        torn.len()
    );
    assert!(
        torn.is_empty(),
        "{} of {count}:\n{}",
        torn.len(),
        torn.join("\n")
    );
    assert!(met > 0, "no write with a page end in it");
    for ((change, make), (wrote, whole, marked)) in CHANGES.iter().zip(judged) {
        assert_eq!(wrote, places, "sessions that wrote: {change}");
        if libver != LibverBound::V18 || matches!(make, Make::InFile(_)) {
            assert!(whole > 0, "no state read: {change}");
            let by_swmr = matches!(make, Make::BySwmr(_));
            assert_eq!(
                marked > 0,
                by_swmr,
                "{marked} read of a SWMR writer: {change}"
            );
        }
    }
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
