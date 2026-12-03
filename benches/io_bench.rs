use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rust_hdf5::H5File;

fn bench_contiguous_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("contiguous_write");
    for &n in &[1_000, 10_000, 100_000, 1_000_000] {
        group.throughput(Throughput::Bytes(n * 8));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
            b.iter(|| {
                let path = std::env::temp_dir().join("bench_write.h5");
                let file = H5File::create(&path).unwrap();
                let ds = file.new_dataset::<f64>().shape([n]).create("data").unwrap();
                ds.write_raw(&data).unwrap();
                file.close().unwrap();
                std::fs::remove_file(&path).ok();
            });
        });
    }
    group.finish();
}

fn bench_contiguous_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("contiguous_read");
    for &n in &[1_000, 10_000, 100_000, 1_000_000] {
        // Prepare file
        let path = std::env::temp_dir().join(format!("bench_read_{}.h5", n));
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f64>().shape([n]).create("data").unwrap();
            let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }

        group.throughput(Throughput::Bytes(n * 8));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let file = H5File::open(&path).unwrap();
                let ds = file.dataset("data").unwrap();
                let _data = ds.read_raw::<f64>().unwrap();
            });
        });

        std::fs::remove_file(&path).ok();
    }
    group.finish();
}

fn bench_chunked_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("chunked_write");
    for &nframes in &[10, 100, 1000] {
        let ncols = 100;
        let total_bytes = nframes * ncols * 8;
        group.throughput(Throughput::Bytes(total_bytes));
        group.bench_with_input(
            BenchmarkId::from_parameter(nframes),
            &nframes,
            |b, &nframes| {
                b.iter(|| {
                    let path = std::env::temp_dir().join("bench_chunked.h5");
                    let file = H5File::create(&path).unwrap();
                    let ds = file
                        .new_dataset::<f64>()
                        .shape([0, ncols])
                        .chunk(&[1, ncols])
                        .max_shape(&[None, Some(ncols)])
                        .create("stream")
                        .unwrap();
                    for frame in 0..nframes {
                        let vals: Vec<f64> =
                            (0..ncols).map(|i| (frame * ncols + i) as f64).collect();
                        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        ds.write_chunk(frame, &raw).unwrap();
                    }
                    ds.extend(&[nframes, ncols]).unwrap();
                    file.close().unwrap();
                    std::fs::remove_file(&path).ok();
                });
            },
        );
    }
    group.finish();
}

fn bench_compressed_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("compressed_write");
    for &nframes in &[10, 100] {
        let ncols = 100;
        let total_bytes = nframes * ncols * 8;
        group.throughput(Throughput::Bytes(total_bytes));
        group.bench_with_input(
            BenchmarkId::from_parameter(nframes),
            &nframes,
            |b, &nframes| {
                b.iter(|| {
                    let path = std::env::temp_dir().join("bench_compressed.h5");
                    let file = H5File::create(&path).unwrap();
                    let ds = file
                        .new_dataset::<f64>()
                        .shape([0, ncols])
                        .chunk(&[1, ncols])
                        .max_shape(&[None, Some(ncols)])
                        .deflate(6)
                        .create("stream")
                        .unwrap();
                    for frame in 0..nframes {
                        let vals: Vec<f64> =
                            (0..ncols).map(|i| (frame * ncols + i) as f64).collect();
                        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        ds.write_chunk(frame, &raw).unwrap();
                    }
                    ds.extend(&[nframes, ncols]).unwrap();
                    file.close().unwrap();
                    std::fs::remove_file(&path).ok();
                });
            },
        );
    }
    group.finish();
}

// Read back a many-chunk deflate-compressed dataset. This is the path where
// per-chunk decompression (and, potentially, per-chunk disk reads) can be
// parallelized: compare `--features parallel` against the default to see the
// effect. Higher chunk count + wider chunks make the decompression cost, rather
// than fixed overhead, dominate.
fn bench_compressed_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("compressed_read");
    for &nframes in &[100usize, 1000] {
        let ncols = 1000usize;
        let total_bytes = nframes * ncols * 8;

        // Prepare a file with `nframes` chunks, one row (1000 f64) per chunk.
        let path = std::env::temp_dir().join(format!("bench_compressed_read_{}.h5", nframes));
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([0, ncols as u64])
                .chunk(&[1, ncols as u64])
                .max_shape(&[None, Some(ncols as u64)])
                .deflate(6)
                .create("stream")
                .unwrap();
            for frame in 0..nframes {
                let vals: Vec<f64> = (0..ncols).map(|i| (frame * ncols + i) as f64).collect();
                let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                ds.write_chunk(frame as u64, &raw).unwrap();
            }
            ds.extend(&[nframes as u64, ncols as u64]).unwrap();
            file.close().unwrap();
        }

        group.throughput(Throughput::Bytes(total_bytes as u64));
        group.bench_with_input(BenchmarkId::from_parameter(nframes), &nframes, |b, _| {
            b.iter(|| {
                let file = H5File::open(&path).unwrap();
                let ds = file.dataset("stream").unwrap();
                let _data = ds.read_raw::<f64>().unwrap();
            });
        });

        std::fs::remove_file(&path).ok();
    }
    group.finish();
}

// write_raw a whole many-chunk deflate-compressed extensible-array dataset.
// This drives write_full_image_chunked's windowed batch path, where the filter
// pipeline compresses chunks in parallel under `--features parallel`.
fn bench_compressed_write_raw(c: &mut Criterion) {
    let mut group = c.benchmark_group("compressed_write_raw");
    for &nframes in &[100usize, 1000] {
        let ncols = 1000usize;
        let total_bytes = nframes * ncols * 8;
        let data: Vec<f64> = (0..nframes * ncols).map(|i| i as f64).collect();
        group.throughput(Throughput::Bytes(total_bytes as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(nframes),
            &nframes,
            |b, &nframes| {
                b.iter(|| {
                    let path = std::env::temp_dir().join("bench_compressed_write_raw.h5");
                    let file = H5File::create(&path).unwrap();
                    let ds = file
                        .new_dataset::<f64>()
                        .shape([nframes as u64, ncols as u64])
                        .chunk(&[1, ncols as u64])
                        .max_shape(&[None, Some(ncols as u64)])
                        .deflate(6)
                        .create("stream")
                        .unwrap();
                    ds.write_raw(&data).unwrap();
                    file.close().unwrap();
                    std::fs::remove_file(&path).ok();
                });
            },
        );
    }
    group.finish();
}

// write_raw a whole many-chunk deflate-compressed fixed-array dataset (bounded
// shape, no unlimited dimension). This drives the fixed-array batch path, where
// the filter pipeline compresses chunks in parallel under `--features parallel`.
fn bench_compressed_write_raw_fixed(c: &mut Criterion) {
    let mut group = c.benchmark_group("compressed_write_raw_fixed");
    for &nframes in &[100usize, 1000] {
        let ncols = 1000usize;
        let total_bytes = nframes * ncols * 8;
        let data: Vec<f64> = (0..nframes * ncols).map(|i| i as f64).collect();
        group.throughput(Throughput::Bytes(total_bytes as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(nframes),
            &nframes,
            |b, &nframes| {
                b.iter(|| {
                    let path = std::env::temp_dir().join("bench_compressed_write_raw_fixed.h5");
                    let file = H5File::create(&path).unwrap();
                    // No max_shape -> no unlimited dim -> fixed-array index.
                    let ds = file
                        .new_dataset::<f64>()
                        .shape([nframes as u64, ncols as u64])
                        .chunk(&[1, ncols as u64])
                        .deflate(6)
                        .create("grid")
                        .unwrap();
                    ds.write_raw(&data).unwrap();
                    file.close().unwrap();
                    std::fs::remove_file(&path).ok();
                });
            },
        );
    }
    group.finish();
}

// A live reader's step: refresh, then read the newest frame, raw or decoded.
// The chunk lookup reads only the index blocks on that frame's path, so the
// cost should not grow from 1k frames to 30k.
fn bench_swmr_latest_frame(c: &mut Criterion) {
    use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
    use rust_hdf5::FileLocking;

    let mut group = c.benchmark_group("swmr_latest_frame");
    for &n in &[1_000u64, 30_000] {
        let path = std::env::temp_dir().join(format!("bench_swmr_latest_{n}.h5"));
        {
            let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
            let ds = w.create_streaming_dataset::<u8>("frames", &[64]).unwrap();
            w.start_swmr().unwrap();
            for i in 0..n {
                w.append_frame(ds, &[i as u8; 64]).unwrap();
            }
            w.close().unwrap();
        }
        let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
        group.bench_with_input(BenchmarkId::new("raw", n), &n, |b, &n| {
            b.iter(|| {
                r.refresh().unwrap();
                r.read_chunk_raw("frames", &[n - 1, 0]).unwrap().unwrap()
            });
        });
        group.bench_with_input(BenchmarkId::new("slice", n), &n, |b, &n| {
            b.iter(|| {
                r.refresh().unwrap();
                r.read_slice_raw("frames", &[n - 1, 0], &[1, 64]).unwrap()
            });
        });
        std::fs::remove_file(&path).ok();
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_contiguous_write,
    bench_contiguous_read,
    bench_chunked_write,
    bench_compressed_write,
    bench_compressed_read,
    bench_compressed_write_raw,
    bench_compressed_write_raw_fixed,
    bench_swmr_latest_frame,
);
criterion_main!(benches);
