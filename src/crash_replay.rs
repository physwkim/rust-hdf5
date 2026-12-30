//! What `H5FileOptions::crash_safe` promises, checked by replaying every write
//! a workload makes and reading the file with libhdf5 after each one.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::format::messages::filter::FilterPipeline;
use crate::format::messages::MSG_ATTRIBUTE;
use crate::format::sohm::type_flag;
use crate::io::file_handle::journal::{self, Op};
use crate::{H5File, H5FileOptions};

mod across_pages;
mod page_sweep;

const PAGE: usize = 4096;

thread_local! {
    static POWER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn options() -> H5FileOptions {
    H5File::options().crash_safe(true).sync_ordered(POWER.get())
}

fn commit() {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    journal::record(|| Op::Commit(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
}

/// Run `workload` on a new path and hold each state it went through to the
/// promise. The workload calls [`commit`] after each call that commits.
fn replay(name: &str, workload: impl FnOnce(&Path)) {
    let pythons = crate::test_python::pythons(name);
    if pythons.is_empty() {
        return;
    }
    let dir: PathBuf = std::env::temp_dir().join(format!("crash-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    journal::start();
    workload(&dir.join("run.h5"));
    let log = dir.join("journal");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&log).unwrap());
    let ops = journal::take();
    for op in &ops {
        match op {
            Op::Write(at, data) => {
                let hex: String = data.iter().map(|b| format!("{b:02x}")).collect();
                writeln!(out, "W {at} {hex}").unwrap();
            }
            Op::Len(len) => writeln!(out, "L {len}").unwrap(),
            Op::Commit(n) => writeln!(out, "C {n}").unwrap(),
            Op::Sync => writeln!(out, "S 0").unwrap(),
        }
    }
    out.flush().unwrap();
    let again = dir.join("again");
    std::fs::create_dir_all(&again).unwrap();
    let judged = written_again(&ops, &again);
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/crash_replay.py");
    for py in pythons {
        let run = std::process::Command::new(&py)
            .arg("-I")
            .args([&script, &log, &dir.join("state.h5"), &again])
            .args(POWER.get().then_some("power"))
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&run.stdout);
        eprintln!("{name}: {said}");
        assert!(
            run.status.success() && said.trim_end().ends_with(&format!("{judged} broken 0")),
            "{said}not {judged}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The file as `h5clear -s` leaves it: a SWMR writer killed has it marked.
fn cleared(mut image: Vec<u8>) -> Vec<u8> {
    if is_marked(&image) {
        image[11] = 0;
        across_pages::reseal(&mut image, &(0..48));
    }
    image
}

fn is_marked(image: &[u8]) -> bool {
    image[8] >= 2 && image[11] != 0
}

/// Take each state a kill after the first commit can leave, and write to it in
/// two more sessions, as the next writer of the file does. How many states of
/// each kind the script has to have read.
fn written_again(ops: &[Op], dir: &Path) -> String {
    let mut image = Vec::new();
    let mut committed = false;
    let (mut states, mut marked, mut opened, mut again) = (0, 0, 0, 0);
    let (mut power, mut pending) = (0, 0);
    for (k, op) in ops.iter().enumerate() {
        match op {
            Op::Write(at, data) => {
                let (at, end) = (*at as usize, *at as usize + data.len());
                if committed {
                    let cuts = (PAGE - at % PAGE..data.len()).step_by(PAGE).count();
                    states += cuts;
                    marked += cuts * usize::from(is_marked(&image));
                }
                if image.len() < end {
                    image.resize(end, 0);
                }
                image[at..end].copy_from_slice(data);
            }
            Op::Len(len) => image.resize(*len as usize, 0),
            Op::Commit(_) => {
                committed = true;
                continue;
            }
            Op::Sync => {
                power += 2 * std::mem::take(&mut pending) * usize::from(committed);
                continue;
            }
        }
        pending += 1;
        if !committed {
            continue;
        }
        states += 1;
        let path = dir.join(format!("{k}.written again.h5"));
        if is_marked(&image) {
            marked += 1;
            opened += 1;
            std::fs::write(dir.join(format!("{k}.cleared.h5")), cleared(image.clone())).unwrap();
        }
        again += 1;
        std::fs::write(&path, cleared(image.clone())).unwrap();
        for session in 0..2 {
            let write = || -> crate::Result<()> {
                let file = options().open_rw(&path)?;
                let root = file.root_group();
                root.set_attr_numeric("after_kill", &(session as i64))?;
                root.create_group(&format!("after_kill{session}"))?
                    .new_dataset::<i64>()
                    .shape([600])
                    .create("fill")?
                    .write_raw(&[-1i64; 600])?;
                file.close()
            };
            if let Err(e) = write() {
                // The script counts it broken.
                std::fs::write(dir.join(format!("{k}.failed")), e.to_string()).unwrap();
                break;
            }
        }
    }
    power += 2 * pending * usize::from(committed);
    let power = if POWER.get() { power } else { 0 };
    format!(
        "whole or cut {states}, marked {marked}, cleared {opened}, written again {again}, \
         power cuts {power}"
    )
}

/// Create the file, commit, then `sessions` reopenings that each commit.
fn sessions(
    path: &Path,
    first: impl FnOnce(&H5File),
    sessions: usize,
    then: impl Fn(&H5File, usize),
) {
    let file = options().create(path).unwrap();
    commit();
    first(&file);
    file.close().unwrap();
    commit();
    for n in 0..sessions {
        let file = options().open_rw(path).unwrap();
        then(&file, n);
        file.close().unwrap();
        commit();
    }
}

fn appended(file: &H5File, name: &str, pipeline: Option<FilterPipeline>) {
    let builder = file.new_dataset::<i32>().shape([0]).chunk(&[8]).resizable();
    let builder = match pipeline {
        Some(_) => builder.deflate(4),
        None => builder,
    };
    builder.create(name).unwrap();
}

fn append(file: &H5File, name: &str, from: usize, count: usize) {
    let values: Vec<i32> = (from as i32..(from + count) as i32).collect();
    file.dataset(name).unwrap().append(&values).unwrap();
}

#[test]
fn appends_survive_a_kill_anywhere() {
    replay("appends", |path| {
        sessions(
            path,
            |file| appended(file, "seq", None),
            40,
            |file, n| append(file, "seq", n * 3, 3),
        )
    });
}

#[test]
#[cfg(feature = "deflate")]
fn compressed_chunks_survive_a_kill_anywhere() {
    replay("compressed", |path| {
        sessions(
            path,
            |file| appended(file, "z", Some(FilterPipeline::deflate(4))),
            40,
            |file, n| append(file, "z", n * 3, 3),
        )
    });
}

#[test]
fn variable_length_strings_survive_a_kill_anywhere() {
    replay("strings", |path| {
        sessions(
            path,
            |file| {
                file.create_appendable_vlen_dataset("label", 8, None)
                    .unwrap();
            },
            40,
            |file, n| {
                file.append_vlen_strings("label", &[&format!("row {n}"), "x"])
                    .unwrap();
            },
        )
    });
}

/// A string goes in beside others only where a kill cannot tear those.
#[test]
fn rewritten_strings_survive_a_kill_anywhere() {
    let text = |session: usize, i: usize| {
        let letter = char::from(b'a' + ((session * 7 + i) % 26) as u8);
        letter
            .to_string()
            .repeat(700 + (session * 5 + i * 3) % 8 * 90)
    };
    let rewrite = |options: H5FileOptions, path: &Path, session: usize, i: usize| {
        let file = options.open_rw(path).unwrap();
        file.dataset_writer("label")
            .unwrap()
            .write_vlen_strings_slice(i as u64, &[&text(session, i)])
            .unwrap();
        file.close().unwrap();
    };
    for (name, first) in [
        ("rewritten", options()),
        ("rewritten-mixed", H5File::options()),
    ] {
        replay(name, |path| {
            let file = first.clone().create(path).unwrap();
            file.create_appendable_vlen_dataset("label", 4, None)
                .unwrap();
            let all: Vec<String> = (0..12).map(|i| text(0, i)).collect();
            let all: Vec<&str> = all.iter().map(String::as_str).collect();
            file.append_vlen_strings("label", &all).unwrap();
            file.close().unwrap();
            for i in [0, 3, 6] {
                rewrite(first.clone(), path, 1, i);
            }
            commit();
            for n in 0..12 {
                rewrite(options(), path, n + 2, n * 5 % 12);
                commit();
            }
        });
    }
}

#[test]
fn attributes_added_and_grown_survive_a_kill_anywhere() {
    replay("attributes", |path| {
        sessions(
            path,
            |file| appended(file, "seq", None),
            40,
            |file, n| {
                let root = file.root_group();
                root.set_attr_string("grown", &"ab".repeat(n * 20)).unwrap();
                root.set_attr_numeric("count", &(n as i64)).unwrap();
                root.set_attr_string(&format!("mark{n}"), &format!("value {n}"))
                    .unwrap();
                let data = file.dataset("seq").unwrap();
                data.new_attr::<crate::types::VarLenUnicode>()
                    .shape(())
                    .create(&format!("note{n}"))
                    .unwrap()
                    .write_string(&format!("note {n}"))
                    .unwrap();
                append(file, "seq", n, 1);
            },
        )
    });
}

#[test]
fn many_groups_survive_a_kill_anywhere() {
    replay("groups", |path| {
        sessions(
            path,
            |file| {
                file.create_group("g").unwrap();
            },
            30,
            |file, n| {
                let group = file.root_group().group("g").unwrap();
                for k in 0..4 {
                    let child = group.create_group(&format!("run{n}_{k}")).unwrap();
                    child.set_attr_string("kind", "image").unwrap();
                    child
                        .new_dataset::<i32>()
                        .shape([3])
                        .create("d")
                        .unwrap()
                        .write_raw(&[n as i32, k, 7])
                        .unwrap();
                }
            },
        )
    });
}

#[test]
fn a_swmr_writer_survives_a_kill_anywhere() {
    replay("swmr", |path| {
        let mut writer = options().create_swmr(path).unwrap();
        commit();
        let plain = writer
            .create_streaming_dataset::<u16>("frames", &[16])
            .unwrap();
        let text = writer.write_string_dataset("kinds", &["a", "b"]).unwrap();
        let _ = text;
        writer.start_swmr().unwrap();
        commit();
        for n in 0..60u16 {
            let frame: Vec<u8> = (n..n + 16).flat_map(u16::to_le_bytes).collect();
            writer.append_frame(plain, &frame).unwrap();
            if n % 3 == 0 {
                writer.flush().unwrap();
                commit();
            }
        }
        writer.close().unwrap();
        commit();
    });
}

#[test]
fn a_header_larger_than_a_page_survives_a_kill_anywhere() {
    replay("big-header", |path| {
        sessions(
            path,
            |file| {
                appended(file, "seq", None);
                let data = file.dataset("seq").unwrap();
                for k in 0..7 {
                    data.new_attr::<crate::types::VarLenUnicode>()
                        .shape([100])
                        .create(&format!("wide{k}"))
                        .unwrap()
                        .write_string_array(&["x"; 100])
                        .unwrap();
                }
            },
            20,
            |file, n| {
                append(file, "seq", n, 1);
                file.root_group()
                    .set_attr_numeric("count", &(n as i64))
                    .unwrap();
            },
        )
    });
}

#[test]
fn dense_attributes_and_links_survive_a_kill_anywhere() {
    replay("dense", |path| {
        let make = || options().libver(crate::format::LibverBound::V200);
        let file = make().create(path).unwrap();
        commit();
        appended(&file, "seq", None);
        file.close().unwrap();
        commit();
        for n in 0..40 {
            let file = options().open_rw(path).unwrap();
            let root = file.root_group();
            root.set_attr_string(&format!("mark{n}"), &format!("value {n}"))
                .unwrap();
            root.set_attr_string("grown", &"ab".repeat(n * 5)).unwrap();
            root.create_group(&format!("group{n}")).unwrap();
            append(&file, "seq", n, 1);
            file.close().unwrap();
            commit();
        }
    });
}

#[test]
fn many_chunks_survive_a_kill_anywhere() {
    replay("chunks", |path| {
        sessions(
            path,
            |file| {
                for (name, z) in [("raw", false), ("z", true)] {
                    let builder = file.new_dataset::<i32>().shape([0]).chunk(&[1]).resizable();
                    let builder = match z {
                        false => builder,
                        true if cfg!(feature = "deflate") => builder.deflate(4),
                        true => builder.shuffle(),
                    };
                    builder.create(name).unwrap();
                    append(file, name, 0, 1500);
                }
            },
            12,
            |file, n| {
                append(file, "raw", 1500 + n * 40, 40);
                append(file, "z", 1500 + n * 40, 40);
            },
        )
    });
}

/// Count what `path` holds as the replay's first commit, and journal only what
/// follows: for a workload whose start is too long to replay.
fn replay_from_here(path: &Path) {
    let image = std::fs::read(path).unwrap();
    journal::start();
    journal::record(|| Op::Write(0, image));
    // A closed file is on disk as far as this replay is concerned.
    journal::record(|| Op::Sync);
    commit();
}

fn chunk_per_value(file: &H5File, name: &str, values: usize) {
    file.new_dataset::<i32>()
        .shape([0])
        .chunk(&[1])
        .resizable()
        .create(name)
        .unwrap();
    append(file, name, 0, values);
}

/// A dataset of each kind of chunk index, all of 100 values, then a session
/// that shrinks each: the entries leave the index in place, so the shorter
/// extent has to be in the header first.
fn shrinks(path: &Path) {
    let values: Vec<i32> = (0..100).collect();
    let file = options().create(path).unwrap();
    chunk_per_value(&file, "extensible", 100);
    appended(&file, "straddled", None);
    append(&file, "straddled", 0, 100);
    let new = || file.new_dataset::<i32>();
    new()
        .shape([100])
        .chunk(&[1])
        .max_shape(&[Some(100)])
        .create("fixed")
        .unwrap()
        .write_raw(&values)
        .unwrap();
    new()
        .shape([100])
        .chunk(&[8])
        .max_shape(&[Some(100)])
        .early_allocation()
        .create("implicit")
        .unwrap()
        .write_raw(&values)
        .unwrap();
    new()
        .shape([20, 5])
        .chunk(&[1, 1])
        .max_shape(&[None, None])
        .create("tree")
        .unwrap()
        .write_raw(&values)
        .unwrap();
    file.create_appendable_vlen_dataset("words", 8, None)
        .unwrap();
    let words: Vec<String> = (0..100).map(|n| format!("row {n}")).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    file.append_vlen_strings("words", &words).unwrap();
    file.close().unwrap();
    replay_from_here(path);
    let file = options().open_rw(path).unwrap();
    for name in ["extensible", "straddled", "fixed", "implicit", "words"] {
        file.dataset(name).unwrap().set_extent(&[50]).unwrap();
    }
    file.dataset("tree").unwrap().set_extent(&[10, 3]).unwrap();
    file.close().unwrap();
    commit();
}

#[test]
fn a_shrink_survives_a_kill_anywhere() {
    replay("shrink", shrinks);
}

#[test]
fn a_shrink_survives_a_power_cut_with_ordered_syncs() {
    POWER.set(true);
    replay("shrink-power", shrinks);
}

#[test]
fn a_swmr_shrink_survives_a_kill_anywhere() {
    replay("swmr-shrink", |path| {
        let mut writer = options().create_swmr(path).unwrap();
        let frames = writer
            .create_streaming_dataset::<u16>("frames", &[1])
            .unwrap();
        writer.start_swmr().unwrap();
        for n in 0..100u16 {
            writer.append_frame(frames, &n.to_le_bytes()).unwrap();
        }
        writer.flush().unwrap();
        replay_from_here(path);
        writer.set_extent(frames, &[50, 1]).unwrap();
        writer.close().unwrap();
        commit();
    });
}

/// A session on a disk that runs out after `room` blocks, its closes refused
/// and then either given up or retried with room. A kill may come anywhere in
/// all of it.
#[cfg(all(unix, feature = "deflate"))]
fn full_disk_session(path: &Path, room: usize, n: usize) {
    use crate::io::full_disk::{leave, unlimited};
    let file = options().open_rw(path).unwrap();
    leave(room);
    // Refused, any of these is left as far as it got.
    let values: Vec<i32> = (n as i32 * 20..n as i32 * 20 + 20).collect();
    for name in ["seq", "packed"] {
        let _ = file.dataset(name).unwrap().append(&values);
    }
    let _ = file.append_vlen_strings("words", &["refused", "or not"]);
    let _ = file
        .root_group()
        .set_attr_numeric(&format!("a{n}"), &(n as i64));
    let _ = file
        .new_dataset::<i64>()
        .shape([40])
        .create(&format!("new{n}"))
        .and_then(|d| d.write_raw(&[n as i64; 40]));
    let _ = file.flush();
    let mut closed = file.try_close().is_ok();
    for more in [room / 2 + 1, room] {
        if !closed {
            leave(more);
            closed = file.try_close().is_ok();
        }
    }
    // Every other refused close is given up with the disk still full.
    if !closed && n.is_multiple_of(2) {
        leave(1 << 20);
        file.try_close().unwrap();
    }
    drop(file);
    unlimited();
    commit();
}

#[cfg(all(unix, feature = "deflate"))]
fn full_disk(path: &Path) {
    let file = options().create(path).unwrap();
    commit();
    appended(&file, "seq", None);
    appended(&file, "packed", Some(FilterPipeline::deflate(4)));
    file.create_appendable_vlen_dataset("words", 4, None)
        .unwrap();
    file.close().unwrap();
    commit();
    let rooms = [0, 2, 4, 8, 16, 32, 64, 96];
    for (n, room) in rooms.into_iter().enumerate() {
        full_disk_session(path, room, n);
    }
}

#[cfg(all(unix, feature = "deflate"))]
#[test]
fn a_full_disk_survives_a_kill_anywhere() {
    replay("full-disk", full_disk);
}

#[cfg(all(unix, feature = "deflate"))]
#[test]
fn a_full_disk_survives_a_power_cut_with_ordered_syncs() {
    POWER.set(true);
    replay("full-disk-power", full_disk);
}

/// Past 8180 raw chunks a data block is larger than a page, so no write over
/// it is safe from a kill: appends and the step into the next block.
#[test]
fn a_data_block_larger_than_a_page_survives_a_kill_anywhere() {
    replay("large-block", |path| {
        let file = options().create(path).unwrap();
        appended(&file, "other", None);
        append(&file, "other", 0, 8);
        chunk_per_value(&file, "many", 8680);
        file.close().unwrap();
        replay_from_here(path);
        for n in 0..5 {
            let file = options().open_rw(path).unwrap();
            append(&file, "many", 8680 + n * 6, 6);
            file.close().unwrap();
            commit();
        }
    });
}

/// A shrink writes to blocks that have moved, and a delete gives them up.
#[test]
fn moved_index_blocks_are_shrunk_and_deleted() {
    let dir = std::env::temp_dir().join(format!("crash-moved-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("run.h5");
    let file = options().create(&path).unwrap();
    chunk_per_value(&file, "kept", 8600);
    chunk_per_value(&file, "gone", 8600);
    file.close().unwrap();
    let file = options().open_rw(&path).unwrap();
    for name in ["kept", "gone"] {
        append(&file, name, 8600, 10);
    }
    file.flush().unwrap();
    for name in ["kept", "gone"] {
        append(&file, name, 8610, 10);
    }
    let kept = file.dataset("kept").unwrap();
    kept.set_extent(&[8400]).unwrap();
    kept.set_extent(&[8620]).unwrap();
    file.delete_dataset("gone").unwrap();
    file.close().unwrap();
    let file = options().open_rw(&path).unwrap();
    let values: Vec<i32> = file.dataset("kept").unwrap().read_raw().unwrap();
    let expected: Vec<i32> = (0..8620).map(|n| if n < 8400 { n } else { 0 }).collect();
    assert_eq!(values, expected);
    assert!(file.dataset("gone").is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// The dataset's header itself names its one chunk, which goes elsewhere when
/// it no longer fits its place: the superblock covers it by then.
#[test]
fn a_single_chunk_a_swmr_writer_moves_survives_a_kill_anywhere() {
    replay("swmr-single-chunk", |path| {
        let file = options()
            .libver(crate::LibverBound::V110)
            .create(path)
            .unwrap();
        for name in ["first", "again"] {
            let dataset = file.new_dataset::<i32>().shape([512]).chunk(&[512]);
            let dataset = match cfg!(feature = "deflate") {
                true => dataset.deflate(4),
                false => dataset,
            };
            let dataset = dataset.create(name).unwrap();
            if name == "again" {
                dataset.write_raw(&[1; 512]).unwrap();
            }
        }
        file.close().unwrap();
        let mut writer = options().open_swmr(path).unwrap();
        writer.start_swmr().unwrap();
        commit();
        for n in 1..5i32 {
            let values = (0..512).flat_map(|i| (i % (n * 90) * 40_503 * n).to_le_bytes());
            let values: Vec<u8> = values.collect();
            for name in ["first", "again"] {
                let dataset = writer.dataset_index(name).unwrap().unwrap();
                writer.write_chunks_at(dataset, &[(&[0], &values)]).unwrap();
                writer.flush().unwrap();
                commit();
            }
        }
        writer.close().unwrap();
        commit();
    });
}

#[test]
fn a_swmr_writer_past_a_page_of_index_survives_a_kill_anywhere() {
    replay("large-swmr", |path| {
        let mut writer = options().create_swmr(path).unwrap();
        let frames = writer
            .create_streaming_dataset::<u16>("frames", &[1])
            .unwrap();
        writer.start_swmr().unwrap();
        for n in 0..8300u16 {
            writer.append_frame(frames, &n.to_le_bytes()).unwrap();
        }
        writer.flush().unwrap();
        replay_from_here(path);
        for n in 8300..8330u16 {
            writer.append_frame(frames, &n.to_le_bytes()).unwrap();
            if n % 3 == 0 {
                writer.flush().unwrap();
                commit();
            }
        }
        writer.close().unwrap();
        commit();
    });
}

/// Past 131,060 raw chunks a data block is paged, and it moves with every page
/// it has.
#[test]
fn a_paged_data_block_survives_a_kill_anywhere() {
    replay("paged-block", |path| {
        let file = options().create(path).unwrap();
        chunk_per_value(&file, "many", 132_000);
        file.close().unwrap();
        replay_from_here(path);
        for n in 0..2 {
            let file = options().open_rw(path).unwrap();
            append(&file, "many", 132_000 + n * 6, 6);
            file.close().unwrap();
            commit();
        }
    });
}

/// A fixed shape keeps one data block for all its chunks, here one unpaged and
/// one paged, both larger than a page.
#[test]
fn a_fixed_array_larger_than_a_page_survives_a_kill_anywhere() {
    replay("large-fixed", |path| {
        let file = options().create(path).unwrap();
        for (name, chunks) in [("flat", 900), ("paged", 2500)] {
            let dataset = file
                .new_dataset::<i32>()
                .shape([chunks])
                .chunk(&[1])
                .create(name)
                .unwrap();
            for n in 0..chunks / 2 {
                dataset.write_chunk(n, &1i32.to_le_bytes()).unwrap();
            }
        }
        file.close().unwrap();
        replay_from_here(path);
        for n in 0..5usize {
            let file = options().open_rw(path).unwrap();
            for (name, chunks) in [("flat", 900), ("paged", 2500)] {
                let dataset = file.dataset(name).unwrap();
                for at in [chunks / 2 + n, chunks - 1 - n] {
                    dataset.write_chunk(at as u64, &2i32.to_le_bytes()).unwrap();
                }
            }
            file.close().unwrap();
            commit();
        }
    });
}

#[test]
fn a_file_first_written_without_the_option_survives_a_kill_anywhere() {
    replay("reopened", |path| {
        let file = H5File::create(path).unwrap();
        appended(&file, "seq", None);
        file.create_appendable_vlen_dataset("label", 8, None)
            .unwrap();
        file.root_group().set_attr_string("mark", "a").unwrap();
        file.close().unwrap();
        // The replay starts from an empty file, so this write is in it.
        commit();
        for n in 0..30 {
            let file = options().open_rw(path).unwrap();
            append(&file, "seq", n * 3, 3);
            file.append_vlen_strings("label", &[&format!("row {n}")])
                .unwrap();
            file.root_group()
                .set_attr_string("mark", &"a".repeat(n + 2))
                .unwrap();
            file.create_group(&format!("g{n}")).unwrap();
            file.close().unwrap();
            commit();
        }
    });
}

/// A power cut keeps what was synced and any part of what was not: with
/// ordered syncs, those states read as one commit or the next, too.
#[test]
fn appends_survive_a_power_cut_with_ordered_syncs() {
    POWER.set(true);
    replay("power", |path| {
        sessions(
            path,
            |file| {
                appended(file, "seq", None);
                file.create_appendable_vlen_dataset("label", 8, None)
                    .unwrap();
            },
            20,
            |file, n| {
                append(file, "seq", n * 3, 3);
                file.append_vlen_strings("label", &[&format!("row {n}")])
                    .unwrap();
                file.root_group()
                    .set_attr_string("mark", &"a".repeat(n + 1))
                    .unwrap();
            },
        )
    });
}

/// The indexes of several columns are synced together, ahead of the headers.
#[test]
fn columns_survive_a_power_cut_with_ordered_syncs() {
    POWER.set(true);
    let columns = ["a", "b", "c", "d", "e", "f"];
    replay("power-columns", |path| {
        sessions(
            path,
            |file| columns.iter().for_each(|c| appended(file, c, None)),
            8,
            |file, n| columns.iter().for_each(|c| append(file, c, n * 3, 3)),
        )
    });
}

#[test]
fn filtered_datasets_with_unfiltered_edges_are_refused() {
    let path = std::env::temp_dir().join(format!("edges-{}", std::process::id()));
    let create = |file: &H5File| {
        let builder = file
            .new_dataset::<i32>()
            .shape([10])
            .chunk(&[8])
            .resizable();
        builder
            .shuffle()
            .dont_filter_partial_chunks()
            .create("edges")
    };
    let refused = |result: crate::Result<()>| {
        let said = result.unwrap_err().to_string();
        assert!(
            said.contains("with dont_filter_partial_chunks:") && said.ends_with("edges"),
            "{said}"
        );
    };

    let file = options().create(&path).unwrap();
    refused(create(&file).map(drop));
    file.close().unwrap();

    let file = H5File::create(&path).unwrap();
    create(&file).unwrap();
    file.close().unwrap();
    let before = std::fs::read(&path).unwrap();
    refused(options().open_rw(&path).map(drop));
    assert!(std::fs::read(&path).unwrap() == before);
    std::fs::remove_file(&path).ok();
}

/// An old-style group stands in a file with a version 2 superblock too: the
/// file space strategy or a shared message asks for that one.
#[test]
fn files_with_a_table_written_over_in_place_are_refused_and_left_as_they_are() {
    let dir = std::env::temp_dir().join(format!("old-style-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("run.h5");
    // A link a symbol table cannot hold makes its group a new-style one.
    let made = |new_style: &[&str]| {
        let file = H5File::options()
            .libver(crate::LibverBound::Earliest)
            .file_space(crate::FileSpaceStrategy::FsmAggr, true, 1)
            .create(&path)
            .unwrap();
        file.create_group("a").unwrap();
        file.create_group("a/b").unwrap();
        appended(&file, "gone", None);
        append(&file, "gone", 0, 20);
        file.delete_dataset("gone").unwrap();
        for group in new_style {
            file.create_external_link(&format!("{group}x"), "x.h5", "/")
                .unwrap();
        }
        file.close().unwrap();
    };
    let opened: [fn(&Path) -> crate::Result<()>; 3] = [
        |path| options().open_rw(path).map(drop),
        |path| options().open_swmr(path).map(drop),
        |path| H5File::options().sync_ordered(true).open_rw(path).map(drop),
    ];
    let refused = || {
        let before = std::fs::read(&path).unwrap();
        let said = opened.map(|open| {
            journal::start();
            let said = open(&path).unwrap_err().to_string();
            let written = |op: &Op| matches!(op, Op::Write(..) | Op::Len(_));
            assert!(!journal::take().iter().any(written), "written: {said}");
            said
        });
        assert!(std::fs::read(&path).unwrap() == before);
        said
    };
    let refused_for = |group: &str| {
        for said in refused() {
            assert!(
                said.contains(&format!("the old-style group {group},"))
                    && said.ends_with("without the option"),
                "{said}"
            );
        }
        let file = H5File::open_rw(&path).unwrap();
        let new = format!("{}/new", group.trim_end_matches('/'));
        file.create_group(&new).unwrap();
        file.close().unwrap();
        let file = H5File::open(&path).unwrap();
        file.root_group().group(&new).unwrap();
    };

    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    made(&[]);
    refused_for("/");
    made(&["", "a/"]);
    refused_for("/a/b");
    made(&["", "a/", "a/b/"]);
    for open in opened {
        open(&path).unwrap();
    }
    for by_libhdf5 in ["fsm_persist.h5", "sohm_nested.h5"] {
        std::fs::copy(fixtures.join(by_libhdf5), &path).unwrap();
        refused_for("/");
    }
    std::fs::copy(fixtures.join("fsm_persist_page.h5"), &path).unwrap();
    refused();

    let shared = |options: H5FileOptions| {
        let options = options.libver(crate::LibverBound::V110);
        let attributes = type_flag(MSG_ATTRIBUTE).unwrap();
        options.shared_messages(&[(attributes, 0)], 50, 40)
    };
    let for_its_table = |said: String| {
        assert!(
            said.contains("the shared-message table") && said.ends_with("without the option"),
            "{said}"
        );
    };
    let created = shared(options()).create(&path).map(drop);
    for_its_table(created.unwrap_err().to_string());
    shared(H5File::options()).create(&path).unwrap();
    refused().into_iter().for_each(for_its_table);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_swmr_writer_survives_a_power_cut_with_ordered_syncs() {
    POWER.set(true);
    replay("power-swmr", |path| {
        let mut writer = options().create_swmr(path).unwrap();
        commit();
        let plain = writer
            .create_streaming_dataset::<u16>("frames", &[16])
            .unwrap();
        writer.start_swmr().unwrap();
        commit();
        for n in 0..40u16 {
            let frame: Vec<u8> = (n..n + 16).flat_map(u16::to_le_bytes).collect();
            writer.append_frame(plain, &frame).unwrap();
            if n % 3 == 0 {
                writer.flush().unwrap();
                commit();
            }
        }
        writer.close().unwrap();
        commit();
    });
}
