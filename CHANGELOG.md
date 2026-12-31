# Changelog

## Unreleased

### Fixed

- With `sync_ordered`, a sync the writer made for another reason, as in a
  close or a flush, did not count for the order of what followed. A block new
  since the last ordered sync could then be rewritten while a write made
  before the rewrite was not yet on disk, so that a power cut could have kept
  the rewrite without that write. No file damaged by it was seen. A rewrite of
  an older block after such a sync synced the file once more with nothing left
  to sync.
- With two threads flushing one file at once and the disk failing, one flush
  could report success though what it was to put on disk was lost: the system
  tells of the error once, and the other thread had it. Syncs of a file now
  take turns, those that wait share the next one, and once one has failed
  every later one fails too. On Linux a write waits for a running sync only
  with `sync_ordered`, as before. One that makes a `crash_safe` or reopened
  file longer also waits while the file cannot be opened a second time (no
  `/proc`, no descriptor free, no right to write it any more), after the file
  refused a synced byte at its end (a full disk, an old kernel), and on other
  systems.

## 0.8.9

### Fixed

- A file reopened many times grew with each session that rewrote strings one
  by one. A new string now goes where the ones before it left room. After 400
  sessions 100 compressed strings of 300 bytes leave 50 KiB (3,261 with
  0.8.8), six of 1,000 bytes 16 KiB (1,612) and six of 50 KB 392 KiB (39,388),
  with `crash_safe` 638 KiB (117,381).
- A `crash_safe` session stored a compressed chunk again and again for room it
  gets only at the close: 80,000 rewrites of 300 bytes leave 28 MB, not 41.
- A process killed in a `crash_safe` session that rewrote strings could leave
  all strings of a block unreadable, and libhdf5 reading it without end, where
  a session without the option had written that block across a page boundary.
- A process killed while it rewrote a compressed chunk could leave the chunk
  unreadable, or, where one of the two was stored without its filters, with
  wrong values and no error: the new bytes went over the old ones before the
  index had their length. They go to other space first now, of images too.
- What a `crash_safe` session changed in a dataset or group was lost, and its
  close reported nothing, where the object's header lies across a page
  boundary: the header moved, and links and references still led to the old
  one. It keeps its place now. A close in such a file could also be refused
  with "this session freed overlapping blocks".
- A process killed while a `crash_safe` session rewrote a compressed chunk
  could leave the dataset unreadable, with a wrong checksum: one of fixed shape
  from about 290 chunks on, and one of fewer chunks or with several unlimited
  dimensions where a session without the option had put the chunk's record and
  the checksum over it on two pages.
- A process killed while a `crash_safe` session changed a dataset with one
  unlimited dimension could leave it unreadable where a session without the
  option, or another library, had put the header or the index block of its chunk
  index, or a data block naming any of chunks 4 to 243, across a page boundary.
  The first change writes such an index anew, once, 8 to 20 bytes a chunk.
- The same kill could leave a dataset of fixed shape, or with several unlimited
  dimensions, unreadable where the header of its chunk index lies across a page
  boundary. That header takes a new place now.
- The same kill could leave chunks that read as other values without an error
  where the root of a version 1 B-tree lies across a page boundary: that node
  has no checksum. It takes a new place now.
- A process killed while a `crash_safe` SWMR writer appended to a dataset could
  leave it unreadable where a session without the option, or another library, had
  put its header across a page boundary.
- A process killed while a SWMR writer wrote the only chunk of a dataset, with
  `crash_safe` or without, could leave it unreadable, with "addr overflow": the
  file named the chunk before its end of file covered it. To rescue such a file,
  copy it and run `h5clear -s --increment=0 FILE` as one command; `h5clear -s`
  alone cuts the file at the old end and destroys the chunk for good.
- With the `threadsafe` feature, reading strings while another thread wrote
  some could fail with "actual len exceeds EOA".

### Changed

- A string rewritten in a call of its own takes 35 % fewer to 16 % more
  instructions than with 0.8.8, one of 5 KB among a hundred 24 to 50 % more.
- `crash_safe` and `sync_ordered` refuse a file that holds a shared-message
  table, and to create one: a kill while the table changed could take every
  object from the file. h5py makes one only where asked to.
- `crash_safe` and `sync_ordered` refuse a file that holds an old-style group,
  one kept in a symbol table, and leave it as it was: a kill while such a group
  changed could lose its names, or leave a file libhdf5 reads without end. h5py
  files made with `fs_strategy` and without `libver` hold them, as does one made
  with `libver='latest'` that h5py on HDF5 2.0.0 or 2.2.0 added a group to in
  plain `r+`. They opened with the option until now; open them without it.

### Known limits

- A kill can still leave one object unreadable, with a wrong checksum, after a
  `crash_safe` session changed it: where a page ends in the first 31 bytes of
  its header, 55 at most. Only a session without the option, or another
  library, puts a header there. 0.8.8 lost the change without a kill. Under a
  SWMR writer the chunk index of such a dataset can be torn as well.
- Strings rewritten at widely different lengths still grow the file, more
  slowly: 20 compressed ones of 100 bytes to 19 KB leave 827 KiB after 320
  sessions, 6,252 with 0.8.8 and 1,723 with libhdf5 1.14.6. A few such
  strings can leave a file larger than 0.8.8 did: 47 KiB where that left 30
  was the most seen.
- A compressed chunk rewritten at another length needs free space for its new
  bytes while the old ones stand. On a full disk that write fails, a shorter
  chunk's too, and the file stays as it was.
- Worse than with 0.8.8: in a file with paged file space and `persist` false
  every session that rewrites a compressed chunk at another length leaves one
  stored copy of it for good, now also where the chunk only got shorter. One
  chunk of 64 KB that only gets shorter leaves 13 MiB after 400 sessions, where
  0.8.8 stayed at 60 KiB, and one of mixed lengths 6.0 MiB after 200, 3.1 with
  0.8.8. With `persist` true the growth is bounded, and files without paged
  file space do not grow this way.

## 0.8.8

### Added

- `H5FileOptions::crash_safe`: the file opens in libhdf5 wherever the process
  is killed or the disk fills, with what was committed before. Off by default,
  and off the bytes written are those without it. A chunk index block larger
  than a page is written beside the old one and then switched to, and a
  shrink writes the shorter extent before it takes chunks out of the index.
  The limits are in its docs.
- `H5FileOptions::sync_ordered`: the same through a power cut, at a sync for
  nearly every block rewritten in place.
- `H5FileOptions::create_swmr` and `open_swmr`.
- `H5File::try_close` and `SwmrFileWriter::try_close`: a close that a full
  disk refuses keeps the file open, so it can be finished once there is
  room.

### Fixed

- A SWMR writer killed between the two writes of an array index block left
  every chunk the block indexes unreadable.
- A write refused by a full disk, or for a chunk too large for memory, kept
  the file space it had taken, and a close gave up at the first dataset it
  could not write. The space is given back, a close writes every dataset it
  can and returns the first error, and what the file held before a refused
  close can still be read.
- Growing a dataset again after a shrink showed the old data, not the fill
  value, with an implicit chunk index or a single chunk.
- Shrinking a dataset whose file stores no maximum shape, as releases up to
  0.4.1 wrote it, mixed up its chunks.
- A SWMR writer killed inside a flush could lose values flushed before, where
  their chunk was rewritten: the index named its new place before the
  superblock stated an end past it.
- A file closed while another thread was starting a child process could stay
  locked until the child ran its program, and the next open was refused.

### Changed

- Instructions per frame against 0.8.7, with the kernel's part in brackets.
  At 2 KiB a frame `append` and `write_slice` take 85 to 88 % fewer (82 to
  87 %), banded SWMR append 25 to 28 % (21 to 23 %), a dataset grown by
  `extend` and `write_chunk_at` 5 to 7 % (4 to 5 %); SWMR append takes 4 to
  6 % more (2 to 3 %), with a flush after every frame 5 to 6 % (13 %),
  `write_chunk` into a fixed shape 11 % (2 to 6 %), a contiguous write 4 to
  5 % (-1 to 1 %). At 1 MiB a frame banded SWMR append takes 99 % fewer (85
  to 87 %); `append`, `write_slice`, contiguous writes and SWMR append take
  4 to 6 % more, with a flush after every frame 7 to 8 %, `write_chunk` 11 %
  (each -1.3 to 0.4 %).
- On a reopened file a synced close makes up to three more fdatasyncs, one for
  each longer end it states, and, those aside, up to 13 in all after a synced
  flush of a dataset whose chunks move.
- Before the superblock states a longer file, a synced close syncs it, and
  an open session other than a SWMR one makes it that long by one byte
  written with a sync (Linux; fdatasync elsewhere and where the file system
  refuses it), so that a power cut does not leave it shorter than stated. An
  append makes such a byte only where a dataset is flushed. A session that
  rewrites compressed chunks at another length made 12 at most, whatever the
  number of chunks, and makes one for each 16 MiB the file grows.
- A string append takes 12 % more instructions, a string rewritten in a
  contiguous dataset 6 %, and a session that opens a file, rewrites 8 of 24
  compressed chunks and closes it 5 to 12 %. A partial rewrite of a
  compressed chunk takes 3 % more with 64 KiB chunks and up to 36 % more
  with 200-byte ones: its index record is now corrected in the file at once.
- A whole compressed chunk rewritten to another length has a page of its
  index read, checked and written at once too: with 256-byte chunks up to
  3 times the instructions in a fixed array, 2 times in a B-tree and 1.3
  times in an extensible array. With 4 KiB chunks it is 40 % more in a
  fixed array, 18 and 15 % in a B-tree of version 1 and 2 and 5 % in an
  extensible array, with 64 KiB chunks at most 4 % more. In time, on tmpfs
  with a fixed array and deflate, 64 KiB chunks take 6 % longer with noisy
  data and 26 % where they compress to 1.7 KiB, 4 KiB chunks 8 %.
- A shrink takes about twice the instructions, since it checks every chunk
  before it drops one. The next write after it writes the chunk index.
- A session that rewrites compressed chunks or flushes datasets keeps the
  file longer than what it holds from the fourth new end on, by 512 KiB to
  32 MiB of sparse end. A close cuts it; a killed process leaves it.
- A close moves chunks from the end of the file into holes below, at most
  8 bytes for each byte it saves, or 64 KiB.

### Known limits

- With `dont_filter_partial_chunks`, each chunk that an append crosses on a
  reopened file takes its unfiltered size once: 1000 sessions appending
  640 KB in all leave 347 KiB with an extensible array, 275 KiB with 0.8.7.
  Rewriting a chunk adds nothing.
- With `dont_filter_partial_chunks`, a refused close of a session that gave an
  edge chunk its other form leaves the dataset as before the session, also
  what a dataset flush had written. 0.8.7 kept all of it in 33 of 198 such
  closes, and left 117 of the files unreadable.
- Deleting a dataset frees its blocks at once, so after a refused close the
  old name may read data written later.
- A band of a SWMR append refused half-way may leave its bytes past the
  extent, where a later grow without a write shows them.
- If the disk refuses a write of a block of strings half-way with an I/O
  error, the calls and the close can still report success and the file be
  unreadable, as before: 60 of 2,405 refused writes, 115 of 1,780 with
  0.8.7.
- On a full disk a dataset with a version-2 B-tree index needs a few KiB
  free before a shrink gives its room back.
- A chunk rewritten at its old length goes straight over the old bytes, as
  before, so a refused write can tear it in a sparse or reflinked file. On
  a copy-on-write file system, putting back the old bytes of a chunk that
  changed length can be refused too.
- On a full copy-on-write file system (btrfs, ZFS, or xfs with a reflinked
  file, which a plain `cp` makes) an index block or a header written over in
  place can be refused, as with libhdf5. A session can then lose chunks,
  attributes, strings and whole datasets it did not touch, or leave a file
  that does not open: 20 of 1,409 refused closes on xfs, 239 of 1,504 with
  0.8.7.
- A power cut can still lose chunks, as with 0.8.7: in 22 % of simulated
  cuts in sessions that rewrite compressed chunks, 43 % with 0.8.7. The file
  opened after each of those, and after each in sessions that append or add
  datasets and attributes, but for 2 % with a version-1 B-tree (12 % with
  0.8.7). A close that rewrites a header in several blocks, or gives up the
  one at the end of the file, can leave a file that does not open, less often
  than before. That a file opens rests on a synced write making its length
  durable; btrfs without `no-holes` may not.
- A SWMR flush does not sync, as before, so a power cut can leave the file
  shorter than its superblock states: 12 % of simulated cuts, 14 % with
  0.8.7. A SWMR reader opens it, libhdf5 without `swmr` calls it truncated.
- Under `threadsafe` a kill between the two writes of an array index block
  leaves its dataset unreadable, as before: 2 of 57 kills in sessions that
  cut and refill compressed strings, 34 of 49 with 0.8.7.
- A process that opens a file without a lock while another closes it can be
  told that it is truncated more often than with 0.8.7: 2 % of opens against
  0.2 % with compressed chunks rewritten in 350 sessions a second, 1.5 %
  against 0.9 % with appends.
- On xfs, appends flushed on a reopened file lie in more extents: 8 to 17
  after 25 flushes, 5 with 0.8.7.
- A file reopened many times grows with each session that rewrites strings
  of 8 KB and more: the new string is now written before the old one is
  freed, so a killed process no longer loses it. `h5repack` gives the room
  back. Six strings, with six rewrites at random in each of 400 sessions,
  leave 2,211 KiB at 12 KB a string (919 with 0.8.7, 151 with libhdf5
  2.0.0), 5,034 KiB at 30 KB (207 and 15,282) and 10,560 KiB at 50 KB (836
  and 35,827). In compressed chunks it is more, where each session rewrites
  all six: 39,388 KiB at 50 KB where each keeps its length (295 with 0.8.7)
  and 31,669 KiB where it does not (3,678). One that rewrites 50
  compressed strings of 750 bytes and appends 50 more leaves 3,089 KiB
  after 40 sessions, 1,600 with 0.8.7.
- Shorter strings grow it too, by about 8 KB a session, where each is
  rewritten in a call of its own: after 400 sessions 100 strings of 300
  bytes leave 3,261 KiB (61 with 0.8.7, 68 with libhdf5 1.14.6), 20 of
  1,500 bytes 3,248 KiB (43 and 38) and six of 1,000 bytes 1,612 KiB (8 and
  10). Rewritten in one call they do not. Where each session also adds a
  dataset it is up to 16 KB: six of 600 bytes leave 1,677 KiB (77 and 835)
  and six of 8,000 bytes 6,376 KiB (120 and 894).
- A compressed string dataset cut inside a chunk and filled again by each
  session with strings of other lengths grows as well: 96 strings of about
  9 KB cut to 95 leave 1,634 KiB after 400 sessions, 919 with 0.8.7, and of
  about 20 KB 3,668 KiB, 1,941 with 0.8.7.
- So does a file with a string dataset of `dont_filter_partial_chunks`, as
  libhdf5 can make one, that each session cuts and fills again: 20 MB after
  400 sessions with 100 strings of 500 bytes, 54 KiB with 0.8.7. `h5repack`
  gives the room back.
- Within one session that growth stops: six 50 KB strings take up to
  1,873 KiB while the file is open and 581 KiB after the close, 456 and
  334 KiB with 0.8.7.
- On xfs an unsynced close may first write out what the system still holds,
  after a session that rewrote compressed chunks and lengthened the file:
  a few seconds with 4 GiB.
- While chunks of a dataset closed on a full disk wait for room, a shrink of
  another dataset is refused too, so it cannot make that room.
- Compressed chunks rewritten at changing lengths still grow the file with
  every session, as with libhdf5: with 128 KiB chunks to 185 MB after 2,000
  of them, 240 MB with 0.8.7.
- A file whose attributes are rewritten in every session settles 10 KiB
  larger than with 0.8.7.
- Under a file-size limit, where the file cannot grow at all, a file may
  not open after a refused close, as before.

## 0.8.7

### Fixed

- A SWMR flush failed with "header grew; cannot rewrite in place" when a
  dataset header outgrew the blocks it was read from: a first hard link
  added during SWMR, or a libhdf5 file whose header spans more than two
  chunks. The header now keeps chunk 0 and continues in a new block written
  before it, as `H5O__alloc_chunk` does.
- `cargo doc --document-private-items` refused nine intra-doc links; they
  now resolve.

## 0.8.6

### Fixed

- `SwmrFileWriter::flush` wrote back every dataset's chunk cache, index and
  header on each call, so idle datasets cost as much as the one written and
  had their header times renewed. It now visits only datasets that changed,
  as `H5Fflush` does: an NDFileHDF5 SWMR file with `data`, `data_white` and
  `data_dark` had flushed each frame at twice the cost of a one-dataset file.

## 0.8.5

### Fixed

- A mandatory Blosc filter was offered only the chunk's size, so a chunk it
  could not compress (noise, a chunk under 128 bytes, clevel 0) failed the
  write. Where that room fails it now stores Blosc's memcpy'd frame, which
  rust-hdf5 and HDF5 with hdf5plugin read back bit-exact; a chunk C
  compresses keeps C's bytes.

### Changed

- `SwmrWriter::flush` writes only the fixed-array index pages and band rows
  that changed, and no longer fdatasyncs, as `H5Dflush` does not; close
  still syncs. A bounded NDFileHDF5 stream had taken about 300 ms a frame
  to flush.

## 0.8.4

### Changed

- The optional `zstd` filter uses rust-zstd 0.5, which runs on
  fearless_simd 1.3, so a build with it no longer carries fearless_simd
  0.3 next to the 1.x of the `simd` feature. Frames and speed are
  unchanged.

## 0.8.3

### Changed

- Opening a file reads no groups. A path reads the groups it crosses
  when it first reaches them, finding each name in its group's
  symbol-table B-tree or dense name index, as libhdf5's `H5G_traverse`
  and `H5G__obj_lookup` do; listings, whole-file walks and
  reference-name lookups still read what they cover. Opening a
  10,000-group file and reading one dataset takes 24 µs instead of
  67 ms.
- A SWMR reader reads a dataset's header when a path first reaches it,
  so a dataset first opened after the writer extended it reports the
  extended shape without `refresh`, as `H5Dopen` does; 0.8.2 reported
  the shape the file had when it was opened.
- Raw data of 2048 bytes or more starts past the file's first 2048-byte
  metadata block, where libhdf5's metadata aggregator leaves it, instead
  of right after the superblock, and a 512 MiB contiguous write is 5%
  faster there. New files are laid out differently from 0.8.2's; both
  versions and libhdf5 read either.
- Deleting a group or dataset updates its parent's link count instead
  of listing the parent again: deleting 10,000 groups takes 0.17 s
  instead of 21 s.
- A chunked, filtered `write_raw` or `write_slice` encodes the chunks
  it leaves cached in the same parallel wave as the ones it evicts, so
  its last chunk no longer encodes alone: 16 threads write 8 MiB
  shuffle+deflate chunks in 259 ms instead of 365 ms.
- On Linux, a read of 32 MiB or more into fresh memory faults its pages
  in before the read fills them, which cuts a 512 MiB contiguous read
  by 12%.
- zstd chunks (the zstd, bitshuffle-zstd and Blosc zstd filters) decode
  with rust-zstd 0.4.2's `Decompressor::decompress_to_slice`, which
  writes the output directly rather than through the decoder's window,
  so a one-core zstd read is 7% faster. rust-zstd 0.4.2 is now the
  minimum.

### Fixed

- Deleting a group no longer drops a link of a subgroup that stays
  reachable through a link not named in UTF-8, and closing such a file
  in the earliest format no longer loops forever. libhdf5 removes a
  group's links only when it frees that group (`H5O_link_delete`).

## 0.8.2

### Added

- `BloscCompressCtx`, `blosc_compress_ctx` with c-blosc's `blocksize`
  argument, and `FilterPipeline::blosc_with_blocksize`, the blosc filter
  writing each chunk with that block size. A forced size is clamped,
  split-enlarged, cut to the buffer and rounded to whole elements as
  c-blosc 1.21.6's `compute_blocksize` treats it; 0 keeps the size it
  chooses, so frames written without one are unchanged. The filter keeps
  the size in cd slot 7, which hdf5plugin's filter preserves and never
  reads.
- `SwmrFileWriter::close_no_sync`, closing as `H5File::close_no_sync`
  does: the file is finalized whole, without the closing fsync.

## 0.8.1

### Added

- `blosc_compress_ctx` and `blosc_decompress_ctx`, c-blosc's functions of
  the same name: the caller chooses the destination size, so an
  incompressible or short frame comes back stored uncompressed at
  `nbytes + 16` where the blosc filter, sized to the chunk, refuses it,
  and `numinternalthreads` decides who runs the blocks, 1 inline and N
  at most N tasks on the pool.
- `H5Dataset::write_chunks_at` and `SwmrFileWriter::write_chunks_at`
  write a batch of chunks, filtering them in parallel on the pool and
  storing them in order; `append_frame`'s tiles and `write_chunks_batch`
  go through the same path, so `write_chunks_batch` now checks each
  chunk's size.

### Fixed

- A zstd chunk decodes straight into the read's output instead of a
  buffer of its own and a copy out of it, and the decoder's window is
  capped at the output, so a frame declaring more content than fits is
  refused at its header before anything is allocated; a frame that
  states no content size and declares a larger window is refused, as
  the HDF5 zstd plugin refuses it.

## 0.8.0

### Breaking changes

- Dimensions are `u64`: `shape`, `chunk_dims`, `max_shape`,
  `total_elements`, `AttrShape` and every dims, start, count, stride and
  chunk-index argument.
- `H5Dataset::{shape, ndims, total_elements}`,
  `H5File::{dataset_names, named_datatype_names}`,
  `SwmrFileReader::{dataset_names, group_paths, has_group}` and
  `SwmrFileWriter::dataset_index` return `Result`.
- Typed writes (`write_raw`, `write_slice`, `append`, fill values) convert
  into the stored type; a pair libhdf5 cannot convert is refused.
- An opened attribute handle keeps the stored type, shape and committed
  type and converts the value: fixed-length strings are cut to their
  length, an integer into an h5py bool is refused (write `HBool`), and a
  value whose element count differs from the attribute's is refused.
- `virtual_mapping` takes the source dataspace, and create refuses the
  mappings `H5Pset_virtual` refuses.
- Relative paths in `H5Group::link`, `set_attr_object_reference(s)`, a
  group attribute handle's `write_object_references` and
  `DatasetBuilder::committed_type` start at the group, not the root. A
  reference created from a dataset refuses a relative name, and `.` names
  the dataset itself.
- `H5Type` is an `unsafe trait`: an impl outside the crate must be
  `unsafe impl` and vouch that any `size_of::<Self>()` bytes form a valid
  `Self` and that every byte `hdf5_type()` describes is initialized.
- Creating a dataset whose pipeline needs a codec this build leaves out
  fails with an error naming the cargo feature, even for an optional
  filter.
- `bshuf()` and `bshuf_lz4()` no longer take `element_size`; `Filter`
  gains `name`; `ByteOrder` gains `Vax`; `DataspaceClass` gains
  `Unknown(u8)`.
- `DataLayoutMessage::Contiguous` and `::Compact` carry a `version` field,
  and `contiguous`, `contiguous_unallocated` and `compact` take it first.
- `extend` keeps a dimension asked to shrink instead of failing, as
  `H5Dextend` does.

### Added

- Under `threadsafe`, reads take the file lock shared, so threads reading
  one `H5File` run in parallel instead of queueing on it.
- A file opened with `open_rw` reads back its datasets, groups and
  attributes, including what the session has written so far.
- `H5Attribute::shape` and `H5Attribute::read_strings` (scalar or array,
  fixed- or variable-length); `H5Dataset::read_strings_slice` and
  `write_vlen_strings_slice_nd` read and write part of an N-D string
  dataset; `H5Dataset::name` and `H5Dataset::file`; `delete_link` on
  `H5File` and `H5Group` for any kind of link.
- The Blosc2 filter (32026) and bitshuffle with zstd, with
  `FilterPipeline::blosc`, `FilterPipeline::blosc2` and
  `FilterPipeline::bshuf_zstd`, which append what hdf5plugin's
  `Blosc`, `Blosc2` and `Bitshuffle` do; the type size and chunk bytes are
  filled in when the dataset is created. Blosc's BloscLZ, LZ4 and LZ4HC
  streams are byte-identical to hdf5plugin 6.0.0's.
- Chunks are held in a cache, as `H5D__chunk_lock` does, and
  `dont_filter_partial_chunks` stores edge chunks unfiltered.

### Performance

- A Blosc2 chunk decodes straight into the read's output, without a
  buffer of its own and the copy out of it: a 1 MiB one-block chunk reads
  in 0.32 ms instead of 1.39 ms.
- Deleting a group or writing an attribute no longer recounts every
  committed datatype over the whole file, and a group delete finds what
  it frees from the freed groups alone: 10,000 groups that each hold a
  reference attribute are created in 35 ms instead of 1.6 s and deleted
  in 13 ms instead of 3.0 s.

### Fixed

- Reads, writes and read-write sessions match libhdf5 1.14.6 and 2.0,
  each change checked against both: variable-length strings are written
  with the base type libhdf5 reads, `delete_dataset` finds a root dataset
  named with a leading slash, a read of zero elements touches no file
  bytes, and `group("/")` is the root group, among the reference,
  virtual-dataset, typed read/write and header-rewrite defects fixed since
  0.7.16.

## 0.7.16

### Added

- `H5File::write_vlen_strings_nd` and `H5Group::write_vlen_strings_nd`
  write a variable-length UTF-8 string dataset of any shape; an empty
  shape is a scalar holding one string. The scalar h5py makes for
  `g['title'] = 'T'`, the NeXus NXdata title, can now be written, and
  h5py reads it back with the shape, dtype, charset and padding of the
  one silx `save_NXdata` writes. A string count that does not fill the
  shape is refused before anything is written.

## 0.7.15

### Performance

- A numeric read of data stored as the requested type — `read_numeric_as`,
  `read_numeric_slice_as` or `H5Attribute::read_numeric_as` of a
  little-endian `u16` as `u16` — lands in the vector it returns, as
  `read_raw` does, instead of passing through a byte buffer converted
  element by element: a contiguous 310 MiB `u16` image stack reads in
  0.17–0.27 s, the time `read_raw` takes, where it took 1.4 s.

## 0.7.14

### Fixed

- Integers stored with fewer significant bits than their width, or at a
  bit offset, read as their values: a dataset written with
  `H5Tset_precision` (NDFileHDF5's N-bit compression) used to be refused
  as `TypeMismatch`. Unsigned values and bit fields are masked, signed
  values sign-extended from their precision, on every dataset read,
  `SwmrFileReader::read_slice` and `H5Attribute::read_numeric_as`. An enum
  over such an integer reads through its base, as `H5T__conv_enum_numeric`
  does.
- A virtual dataset converts each source from the source's own datatype,
  where it used to copy the stored bytes as if they were the virtual
  dataset's: a source of another precision, offset, byte order or size
  read back wrong, or panicked when the element sizes differed.
- An N-bit chunk of a class the filter passes through (an enum, a bit
  field, a string) is no longer refused as too short; `H5Z__set_local_nbit`
  stores only three parameters for it.

### Changed

- Every I/O-layer error reaches the caller as its public variant, so a
  checksum mismatch on a torn SWMR read is
  `Hdf5Error::Format(FormatError::ChecksumMismatch { .. })` instead of an
  opaque `IoLayer`. `IoLayer` is no longer produced and goes in 0.8.
- A fixed-point datatype whose offset plus precision exceeds its width,
  or whose precision is zero, is refused as `FormatError::InvalidData`;
  it used to pass through.

## 0.7.13

### Fixed

- A SWMR reader no longer finds an index entry in the file ahead of the
  chunk or block it names. Once `start_swmr` publishes the file, the
  writer stops staging small writes in its metadata accumulator, as
  `H5F__start_swmr_write` does: a staged write used to reach the file
  after wider or lower-addressed writes issued later, so a fixed-array
  data block of 3000 entries could name a chunk the file did not hold
  yet. An object header's continuation chunk is now written before the
  chunk that names it. Each small write after `start_swmr` is its own
  system call, about 0.7 µs more per chunk write.
- A v2 B-tree chunk index moves every node a flush changes to a fresh
  block, as libhdf5's `H5B2__shadow_leaf` does, where it used to rewrite
  the node in place: a SWMR reader still on the previous header could
  read a leaf shifted under an unchanged record count and miss a chunk.
  Under SWMR the replaced nodes stay allocated, since a reader may still
  be following them.
- After `start_swmr` the writer's own loads of chunk-index, free-space
  and heap metadata retry a checksum failure, up to libhdf5's 100 SWMR
  read attempts, where the first failure used to fail the append.
- A paged file's contiguous storage starts on an eight-byte boundary, so
  `read_mapped` views it in place. A byte dataset of odd length before it
  used to push it off the boundary, and the view was refused.
- A file-space page size that is not a power of two keeps large blocks on
  the page grid. 0.7.12 placed them off it, and libhdf5's page buffer then
  failed their metadata checksums.

### Changed

- A new extensible-array data block, page or super block is written once,
  whole, at the flush that publishes it. A data block or page used to be
  written at creation with every entry undefined and again by its first
  entry, and a new super block twice.

## 0.7.12

### Added

- `SwmrFileReader::dataset_filters` returns a dataset's filter pipeline in
  application order, each filter's id, flags and client data, as
  `H5Dataset::filters` does on a closed file, so a live reader can undo
  the bytes `read_chunk_raw` returns under their filter mask.

### Fixed

- A dataset whose chunks an extensible array indexes takes chunks past
  index 131,059, where 0.7.11 refused the chunk: the writer adds super
  blocks and paged data blocks as libhdf5's `H5EA` does, so a SWMR stream
  is no longer capped at 131,060 frames. h5py reads the newest chunk of a
  263,232-chunk stream live and the whole dataset after close, and the
  array's super-block, data-block and element counts match libhdf5's.

### Changed

- Chunks and metadata blocks start where the file ends, unaligned, as
  libhdf5 places them by default; only contiguous dataset storage still
  starts on an eight-byte boundary, for mapped views. Aligning every
  allocation left a free-list fragment per chunk whose size was not a
  multiple of eight, and every later allocation scanned the list: a SWMR
  append of a 4-byte frame took 230 µs by frame 300,000.
- An append into an extensible-array data block or page sets its entry in
  the block the writer holds; a flush writes the entries changed since the
  last one and the block's checksum, before the index block that
  publishes them. The append used to read, re-encode and rewrite the whole
  block, which cost 6 µs at frame 0 and up to 23 µs past frame 32,768. A SWMR
  append of a 4- or 5-byte frame now takes 0.3–0.5 µs from frame 0 to
  300,000, and 0.6–0.7 µs with a flush every 1000 frames.

## 0.7.11

### Added

- `SwmrFileReader::read_chunk_raw` returns one chunk's stored bytes and
  filter mask, or `None` when the writer has not put a chunk there as of
  the last `refresh`, so a live reader can poll for the next frame without
  reading an error as "not yet".
- `SwmrFileReader::metadata_read_attempts` and
  `set_metadata_read_attempts`: a SWMR reader reads a metadata image again
  while its checksum fails, as `H5Pset_metadata_read_attempts` does,
  defaulting to libhdf5's 100 for SWMR. The sleep between attempts doubles
  from 1 ns as in libhdf5 but stops at about 1 ms, so 100 failed attempts
  take about 84 ms.

### Changed

- Every chunk read, decoded or raw, finds its chunk by a point lookup that
  reads only the index blocks on the way to it, where 0.7.10 decoded the
  whole chunk index on a dataset's first read after an open or a refresh.
  A SWMR reader's refresh and read of the newest of 30,000 frames takes
  16 µs, 616 µs at 0.7.10. Fixed-array and extensible-array blocks stay
  memoized between lookups; a B-tree walk through memoized nodes that
  misses is walked again from the root, because an insert moves records
  between nodes.

## 0.7.10

### Added

- `H5Group::attr` and `H5File::attr` open an attribute as an
  `H5Attribute`, as `H5Dataset::attr` does, so a numeric or array
  attribute on a group or on the file reads back through `read_numeric`
  and `read_numeric_as` instead of only as a string (#28).

## 0.7.9

### Added

- `apply_filters_into` runs a filter pipeline straight into the caller's
  buffer and returns the length written; output that does not fit is
  `FormatError::BufferTooShort`, and a blosc frame always fits the
  input's length plus 16 bytes.
- `reverse_filters_masked_bounded` is `reverse_filters_masked` for an
  image of at most a given length: every stage decodes under the bound
  that length sets for it, and a stream decoding past its bound fails
  before more than about the bound is allocated.

### Changed

- The blosc filter writes and reads c-blosc 1.x frames, laid out as
  blosc.c 1.12.0 lays them, so c-blosc reads what this crate writes and
  this crate reads c-blosc's; BloscLZ frames are byte-identical to C's,
  a frame is decoded with the codec its header names, and the default
  codec is BloscLZ, as in `blosc_filter.c`, where 0.7.8's was LZ4. 0.7.8
  wrote one codec stream after the header with no bstarts table, which
  c-blosc cannot read, and decoded a compressed c-blosc frame as such a
  stream. Chunks 0.7.8 wrote are still read, with the codec their
  `cd_values[6]` names; a BloscLZ input under 16 bytes, which 0.7.8
  stored as a header with no payload, is refused. A frame valid in both
  layouts, which only a one-block c-blosc frame whose stream does not
  follow its bstarts entry can be and no encoder writes, is read as
  0.7.8's.
- A stored chunk whose filters decode to more or fewer bytes than its
  image is refused by every read and by the read-back of a partial write
  or a shrink. `reverse_filters_masked_into` returns `Err` for such a
  chunk where its 0.7.8 contract returned the length decoded, past
  `out.len()` with the surplus discarded or short of it with the tail
  unspecified; its `Ok` is now always `out.len()`, and with every filter
  masked off the stored bytes must be the image's length. libhdf5
  instead drops a long chunk's surplus and keeps what a short one
  decoded; 0.7.8 read a short chunk as the fill value, or as what it
  decoded where a read took only part of it.

## 0.7.8

### Added

- `SwmrFileWriter::create_grid_dataset_with_max` makes a grid with
  unlimited axes, indexed by an extensible array (one unlimited axis) or
  a v2 B-tree (more) as libhdf5 picks them; `write_chunk_at`,
  `write_chunk_raw_at` and `set_extent` work on it as on a fixed grid.
- `SwmrFileWriter::create_dataset_typed` and `write_dataset_raw` create
  a contiguous dataset before `start_swmr` and write its bytes later,
  after `start_swmr` too, as libhdf5's `H5Dwrite` does under SWMR.
- `SwmrFileWriter::write_slice` writes a hyperslab of a grid dataset; a
  chunk it covers only in part keeps its other elements, so frames
  sharing a chunk may arrive in any order.

## 0.7.7

### Added

- `SwmrFileWriter::write_dataset_typed` writes a dataset of a
  caller-supplied datatype from its raw bytes, so NDFileHDF5's
  NUL-terminated fixed-length string constants can be written under
  SWMR, where `write_string_dataset` writes a variable-length one.

### Changed

- Attributes set or replaced after `start_swmr` are committed at close,
  as libhdf5 1.14 commits `H5Acreate2`/`H5Awrite` under SWMR, instead of
  being refused; until then readers see the set published at
  `start_swmr`. One that outgrows the published header takes a
  continuation chunk, and superseded variable-length and dense storage
  is kept for readers that may hold it.

## 0.7.6

### Added

- `H5Group::set_attr_typed`, `H5Dataset::set_attr_typed`,
  `SwmrFileWriter::set_group_attr_typed` and
  `SwmrFileWriter::set_dataset_attr_typed` set a scalar attribute of a
  caller-supplied datatype, as `H5File::set_attr_typed` does on the root
  group. This writes the NUL-terminated fixed-length string attributes
  NDFileHDF5 builds with `H5Tset_size` and `H5Tset_strpad`, where
  `set_attr_string` writes a variable-length one.
- `SwmrFileWriter::set_group_attr_array` sets a numeric array attribute
  on a group, the group form of `set_dataset_attr_array`.
- `SwmrFileWriter::create_streaming_dataset_with_max_frames` bounds a
  stream's frame axis, as NDFileHDF5 sets maxdims[0] to NumCapture; a
  bounded stream takes a fixed-array index, since libhdf5 reads an
  extensible array only on an unlimited dimension. `SwmrFileWriter::set_extent`
  moves a dataset's extent within its maximum (`H5Dset_extent`), so a
  grid can show only the positions written so far.

### Fixed

- A streaming dataset of rank-0 frames (`frame_dims` empty, one scalar
  per `append_frame`) with more than one frame per chunk panicked on the
  first band write, and the drop drain then aborted the process. A scalar
  frame is now written as its own tile, so NDFileHDF5's per-frame
  NDAttribute datasets can keep libhdf5's chunk depth under SWMR.
- A rank-0 chunk is refused at dataset creation, as `H5Pset_chunk`
  refuses it. Such a dataset was written without error and was missing
  when the file reopened.
- `SwmrWriter::append_frame` on a contiguous scalar dataset returns an
  error instead of panicking.

## 0.7.5

### Changed

- The `bzip2` filter uses `bzip2` 0.6, whose default backend is the
  pure-Rust `libbz2-rs-sys`, so no feature set compiles C any more.
  Compressed bytes are unchanged: they match C libbz2 1.0.8 at every
  level.

## 0.7.4

### Added

- `SwmrFileWriter::append_frame_raw` appends a frame that is already
  filtered (e.g. compressed by a codec upstream) verbatim under a caller
  filter mask, for a streaming dataset storing one frame per chunk — the
  SWMR form of `H5Dwrite_chunk`.
- `DatasetBuilder::fill_value_bytes` sets the fill value from one element
  encoded in the stored datatype, for a type no carrier `T` describes (an
  N-bit override, a runtime compound). `create` refuses a fill value whose
  length is not the stored element size.
- `SwmrFileWriter` `create_streaming_dataset`, `_compressed`,
  `_tiled_compressed`, `_chunked_compressed` and `create_grid_dataset`
  have `_with_datatype` variants taking the stored `DatatypeMessage`, so a
  SWMR dataset can store a narrowed N-bit type.
- `SwmrFileWriter::create_grid_dataset_compressed{,_with_datatype}` build a
  filtered fixed grid, and `SwmrFileWriter::write_chunk_raw_at` places an
  already-filtered chunk verbatim at a grid position under a caller filter
  mask — NDFileHDF5's direct chunk write with extra dimensions.
- `SwmrFileWriter::set_dataset_fill_value_bytes` sets a dataset's fill
  value from one element of its stored datatype, for a `_with_datatype`
  dataset no `T` describes. It and the typed `set_dataset_fill_value` put
  the value in the order the datatype declares and refuse a wrong length.

## 0.7.3

### Fixed

- An append session keeps each group's link creation order. Reopening
  stamped every link's creation sequence in discovery order, which for a
  compact group is header-message order, so any `open_rw` + `close` —
  even one that wrote nothing — renumbered the links of a group that
  tracks creation order. netcdf-c lists and numbers NetCDF-4 variables in
  that order, so a pure data edit reordered them. Links now keep the
  creation order stored on disk; links without one keep discovery order
  after them, and links added in the session still come last.
- The links an append session carries through by their bytes (soft and
  external links, objects this writer cannot model) are renumbered with the
  rest of their group, instead of keeping the creation order they had before
  the hard links beside them were renumbered — which left two links of a
  tracked group with one order and moved the preserved link in a listing.
  Past eight links the dense layout pass ignored the compact pin such a
  link imposes, and the preserved link dropped out of the group entirely.

## 0.7.2

### Changed

- The optional `zstd` filter uses `rust-zstd` 0.4.1; the compress and
  decompress surface this crate uses is unchanged, and frames round-trip
  with h5py/hdf5plugin (libzstd) in both directions.

## 0.7.1

### Changed

- The optional `zstd` filter uses `rust-zstd` 0.3, which decodes
  multithreaded end to end; frames stay byte-identical to libzstd 1.5.7's.

## 0.7.0

### Fixed

- The nbit filter no longer panics on a parameter list a file stores
  that describes more than it holds (HDFGroup/hdf5#6497): a list shorter
  than the five-value header, a count that disagrees with the list, a
  datatype tree that runs past the list, a zero-sized array base, a
  member past the element, a tree that packs more bits than the element
  holds, or an element count no allocation can satisfy. Each is now an
  error from `apply_nbit`, in both directions, as `H5Z__filter_nbit`
  refuses them on read. The fletcher32 short-chunk and object-header
  message-size checks of the same upstream round were already in place.

### Changed

- The optional `zstd` filter now uses `rust-zstd` 0.2, whose frames are
  byte-identical to libzstd 1.5.7's; 0.1.0 could emit corrupt frames and
  is yanked.
- A reopened file is appended to at the bound the caller named, or the
  writer's default when none was, whatever its superblock version — as
  libhdf5 2.0 opens a file (HDFGroup/hdf5#4939). The superblock version
  used to raise the bound to its own row, as libhdf5 1.14 did, so a
  version-2 superblock took version-1 B-tree chunk indexes on append and
  a bound named below the row was ignored. Now a reopen with no bound
  named appends the same structures a fresh file gets, and
  `set_libver_bound(Earliest)` on a version-2 or version-3 superblock is
  honoured, as h5py on libhdf5 2.x writes it. The superblock version is
  still never rewritten. Starting SWMR on a reopened file now also
  refuses a named bound below `V110`, the check `H5F__start_swmr_write`
  makes.

## 0.6.1

### Added

- Dimension scales: `H5Dataset::set_scale` (`H5DSset_scale`) and
  `H5Dataset::attach_scale` (`H5DSattach_scale`) write the `CLASS` /
  `NAME`, `DIMENSION_LIST` and `REFERENCE_LIST` attributes libhdf5's
  high-level API writes, so h5py's `ds.dims[i]`, `h5ds.is_scale` and
  `h5ds.is_attached` see them. Attaching appends to an axis and is a
  no-op for a scale already on it; an attach in an append session
  extends the lists the file already holds, including ones written by
  libhdf5.

### Fixed

- An append session no longer moves the object headers it rewrites. A
  reopened dataset, group or root header is written back over the
  chunk 0 it already occupies — padded when its messages shrank,
  spilling into a continuation chunk when they grew, as libhdf5 grows
  a header it cannot extend in place — so every object reference the
  file already holds, in a reference dataset, a reference attribute or
  a `REFERENCE_LIST`, whoever wrote it, still resolves after the
  session. Previously every rewritten header was laid out afresh at an
  exact-size block and references to it went stale.

- A SWMR session keeps its object headers in place too: `start_swmr` on
  a reopened file publishes every header over the chunk 0 it already
  had, the in-place rewrite after each append goes back over the same
  blocks, continuation chunk included, and the close-time finalize
  writes over them once more. Previously every SWMR finalize moved
  every header to a fresh block.

- A new version-2 object header takes the narrowest chunk-0 size field
  that can express its size, as `H5O_apply_ohdr` picks it, instead of
  always a four-byte one. Rewriting a header libhdf5 sized exactly for
  its messages now fits the block again.

- A global heap object released by a replaced attribute or a rewritten
  element no longer keeps its finalize-time address stamp registered,
  which could have stamped a later object inserted at the same index.

## 0.6.0

### Added

- A `simd` feature, on by default, that dispatches the filter kernels
  on the CPU level detected at run time through `fearless_simd` (AVX2
  and AVX-512 on x86_64, NEON on aarch64) instead of the SSE2 baseline
  the compiler's own vectorization is limited to. It adds
  `fearless_simd` and `fearless_simd_macros` as optional dependencies
  and keeps the crate's MSRV of 1.89. Every kernel is checked against
  its scalar loop on every level the host can run.

### Changed

- A scale-offset filter whose element size is not 1, 2, 4 or 8 bytes is
  refused where its parameters are parsed, as
  `H5Z__scaleoffset_get_type` refuses it; sizes 3, 5, 6 and 7 used to be
  packed as if libhdf5 had a C integer type for them.

- The bitshuffle filter's LZ4 blocks are decompressed into their exact
  slot, and a block that does not decode to the size its header claims
  fails the read instead of being accepted at whatever length it took.

- A scale-offset chunk of no elements and no fill value is stored, where
  it used to index an empty buffer.

### Performance

- The bitshuffle filter runs the canonical three-stage transpose
  (`trans_byte_elem`, `trans_bit_byte`, `trans_bitrow_eight`) on SIMD
  lanes instead of walking bits one at a time: on an 8 MiB chunk of
  2-byte elements a shuffle goes from 95 ms to 2.0 ms, the inverse from
  96 ms to 2.4 ms, and bitshuffle+LZ4 decompression from 13.4 ms to
  6.8 ms.

- The shuffle filter and the byte transposes blosc and szip do share one
  owner, `format::shuffle`, whose lanes bring an 8 MiB shuffle from
  4.9 ms to 1.65 ms and the inverse from 3.4 ms to 1.45 ms.

- Fletcher32 folds its 360-word runs on lanes, exact against the scalar
  loop because wrapping `u32` arithmetic has a closed form for a run:
  4.3 ms to 1.3 ms on 8 MiB, output copy included.

- Numeric reads decode each element in a loop fixed to its source width
  and lane, instead of normalizing every element through an `i128`
  and matching its class again: 4M elements of `u16` read as `u64` go
  from 38 ms to 3 ms, `i64` as `i64` from 32 ms to 3 ms, `f32` as
  `f64` from 24 ms to 2 ms, each within about 1 ms of allocating the
  output. No SIMD kernel is involved.

- The N-bit and scale-offset filters pack and unpack through one 64-bit
  accumulator per element, reproducing the C's byte-at-a-time stream
  bit for bit, and run their element loops fixed to the element width:
  on 8 MiB, N-bit `i32` at 12 bits goes from 17.7 ms to 3.3 ms
  (unpack 20.5 ms to 6.0 ms), scale-offset `i32` from 35 ms to 7.7 ms
  (reverse 25 ms to 6.6 ms) and scale-offset `f32` from 38 ms to 13 ms
  (reverse 37 ms to 8 ms). A differential run of 32306 random cases
  against the previous implementation, every filter direction and
  truncated inputs included, found no other difference.

## 0.5.2

### Fixed

- A chunked dataset whose stored chunk dimensionality is not the dataspace
  rank plus one (the trailing element-size dimension) is refused where its
  layout is checked against its dataspace, the check libhdf5 moved into
  `H5O__layout_decode` for CVE-2026-19025 (HDFGroup/hdf5#6508). A reader
  lists the dataset and
  reports the disagreement as its unreadable reason instead of handing back
  a handle whose index keys decode at the wrong rank; a read-write reopen
  keeps the dataset by its bytes instead of modelling it. The regression
  fixture is upstream's `test/testfiles/bad_chunk_ndims.h5`.

- `read_slice` and its buffer-reuse and unconverted forms refuse a
  selection whose start plus count wraps past `u64::MAX`; it used to wrap
  back inside the extent and read unrelated bytes (a panic under overflow
  checks). `H5Dataset::read_slice` refuses an oversized count as a
  selection before it sizes the destination instead of failing the
  allocation. `H5Dataset::write_slice` refuses one for its bounds, against
  the extent as extended, before it sizes the data. One helper now owns
  the rule the writer and the region reference path each checked on their
  own.

- A contiguous dataset whose stored address is close enough to `u64::MAX`
  that adding a slice's offset wraps is refused instead of served from
  the wrapped offset. The external file list path checks its slot offset
  the same way, on write as on read.

- A compact dataset whose payload is not exactly the extent's element
  count times the element size is refused where its layout is checked
  against its dataspace and datatype, as `H5D__compact_init` refuses it;
  a short payload used to be indexed past its end by the slice path. The
  reader lists the dataset with the disagreement as its unreadable
  reason; a read-write reopen keeps it by its bytes.

- Reservations made from a file's own counts are bounded by what the
  file holds: the vlen reference read reserves no more references than
  its image has, a fixed array whose element count does not fit in the
  file is refused before anything is sized from it, and a free-space
  section count is bounded by its block. Each used to abort the process
  on allocation from a crafted count.

- Coalescing chunk runs asks whether one run continues the next with a
  checked sum, so an index entry a few bytes short of `u64::MAX` fails
  its read instead of overflowing the arithmetic in front of it.

- `lzf` decompression reserves its output from the input's size (the
  stream expands at most 88x) instead of from `cd_values[2]`, which
  h5py's `lzf_filter.c` treats as a hint it grows past; a crafted
  declared size used to abort the process on allocation.

- SZIP refuses `pixels_per_block` above 32 and `pixels_per_scanline`
  above 4096 (`SZ_MAX_PIXELS_PER_BLOCK` and `SZ_MAX_PIXELS_PER_SCANLINE`
  in `szlib.h`) on compress as well as decompress, reserves the declared
  output fallibly, and reports a compressed stream that runs out before
  its declared output as an error instead of decoding fabricated zero
  bits for as long as the declaration asks: no bit is made up past the
  stream's end, so a block the stream cannot finish holds no sample. A
  stream that ends once the declared output is complete still decodes.

- Dropping a `SwmrWriter` without calling `close` writes the frames its
  band buffers hold (a multi-frame-chunk dataset's frames that have not
  filled a chunk yet) instead of leaving them, already counted into the
  extent, reading back as fill. A failure on that path is reported on
  stderr; `close` returns it.

- Under the `mmap` feature a read-only open maps the file only when it
  holds its shared lock. A handle
  whose locking policy waived the lock (`FileLocking::Disabled`, or
  `BestEffort` on a filesystem without locks) reads through the descriptor
  instead, and a zero-copy view of such a file is refused, as a view of any
  unmapped file is. A page a writer's truncation took away faults the
  process on its next touch, where a positioned read past the new end is
  an error, and the shared lock is what keeps a writer that honours locks
  from opening the file while the map is out. A zero-copy view keeps a
  share of that lock with its share of the map, so such a writer stays out
  for as long as any view is alive, after the file that produced it is
  closed too; a read-only handle cannot release its lock. A SWMR reader
  opened with the default policy holds the lock and keeps its map.

- `SwmrWriter::flush` writes the band a multi-frame-chunk dataset is
  still filling, zero-padded, and keeps its frames, so a reader sees them
  where the published extent already counts them instead of as fill. The
  completing append writes the same chunks whole; for a filtered dataset
  that rewrite takes a new block whenever the compressed size changed and
  keeps the old one, as chunk rewrites under SWMR always have, so each
  flush of a partial filtered band costs the band's chunks in file space
  for the rest of the session.

- `SwmrWriter::start_swmr` writes the band a multi-frame-chunk dataset is
  still filling before it publishes an extent that counts those frames, so
  a reader attaching before the first flush sees them rather than fill.

- A `SwmrWriter` band write that failed used to leave the band buffered
  past the frame count that triggers the write, so the next write indexed
  past the band, a panic the writer's `Drop` turned into an abort. A band
  write now writes every complete band the buffer holds and drains them,
  so a later append or flush retries the same chunks; the extent grows
  before a frame is buffered, so a buffered frame is always where the
  extent says.

- Deleting a multi-frame-chunk dataset under a `SwmrWriter` drops its band
  buffer with it; every later band write used to fail on the buffered
  frames of a dataset with no chunks left.

- `SwmrWriter::close` finalizes the file whatever its band drain did,
  reporting both errors when both fail, instead of returning the drain's
  error while the writer's `Drop` finalized the file anyway and printed
  its own message over it.

## 0.5.1

### Changed

- Under the `mmap` feature, the buffer-reuse read paths —
  `H5Dataset::read_raw_into` and `read_slice_into`, and the reader's
  `read_dataset_raw_into` / `read_slice_into` — serve contiguous reads
  of any size from the file's memory map. The map's 8 KiB read ceiling
  prices the cold case, where faulting a fresh allocation in during the
  copy costs more than `pread` past that size; a caller who keeps the
  destination buffer has already paid that fault, and for a kept buffer
  the map wins at every size, so the into-reads take it with no ceiling.
  Rereading a 128 MiB contiguous dataset into a kept buffer goes from
  1.04x libhdf5 to 0.39x, and covering it in 128 KiB slices from 0.92x
  to 0.48x. The allocating reads (`read_raw`, `read_slice`) keep the
  ceiling: their destination is fresh by construction.

- The same for an unfiltered chunked dataset's into-reads: the chunk
  runs that land straight in the caller's buffer (never materializing a
  chunk image) carry the same destination fact, so a kept buffer serves
  them from the map at any size too. A full 128 MiB chunked reread into
  a kept buffer goes from 0.98x libhdf5 to 0.62x, and 1000 random
  64 KiB slices from 0.98x to 0.50x. Whole-chunk reads (a fresh image
  by construction, and every filtered chunk) are unchanged.

## 0.5.0

### Added

- `DatasetBuilder::efile_prefix` (`H5Pset_efile_prefix` on the dapl
  `H5Dcreate2` takes) and `H5File::dataset_writer_with` /
  `H5Group::dataset_writer_with` (`H5Dopen2` with a dapl, in write mode):
  where the raw data files of an external file list are created and
  looked for on the way out. The write side used to consult only
  `HDF5_EXTFILE_PREFIX`, so a dataset written under a prefix a reader
  then named could not be read back. The prefix is settled once by the
  open, as `H5D__build_file_prefix` settles `shared->extfile_prefix`, and
  a second open that disagrees is refused for as long as the first is
  held.

- `Hdf5Reader::dataset_raw_size`: how many bytes a dataset's full image
  is, which is what `read_dataset_raw` returns and what
  `read_dataset_raw_into` requires its buffer to be. Answered in the file
  that owns the dataset, so a name crossing an external link gets the
  target's size.

- `H5Dataset::read_mapped::<T>()` and `read_mapped_slice`, under the
  `mmap` feature: a `MappedView<T>` dereferencing to `&[T]` that points
  straight into the file's memory map — no read, no copy, no allocation.
  It works for a contiguous, allocated dataset whose stored elements are
  already the host image of a `T`, and the slice form additionally
  requires the selection to be one contiguous run of the stored image;
  everything else is refused with a `ViewRefusal` naming the reason,
  never a silent copy. The view holds a share of the map, so it outlives
  the dataset, the file, and a SWMR `refresh` that retook the map,
  showing the file as of the moment its map was taken. On the `perf/`
  contig-view probe (open a 128 MiB f64 dataset and sum every element),
  the view takes 19.2 ms where `read_raw` takes 66.3 ms, and 0.94x of
  libhdf5 1.14.6's own idiom for the same thing — `H5Dget_offset` plus a
  caller-made map, since `H5Dread` cannot hand back the file's bytes.

### Changed

- The `mmap` feature now does something: a file opened for reading maps
  itself and serves its reads out of the map instead of `pread`, chosen
  once inside `FileHandle` so every read entry point goes through it and
  a mapping that cannot be taken falls back to the descriptor invisibly.
  Reads above 8 KiB stay on `pread` — mapping helps only where the
  syscall is the larger half of the work, and a big read into a
  freshly allocated buffer is dominated by faulting that buffer in, which
  the map only adds to. Against libhdf5 1.14.6 on the `perf/` probes,
  opening and reading 2000 small datasets goes from 0.28x to 0.21x of its
  time; no other workload moves by more than 2%, and the default build is
  untouched. A writable handle is never mapped, so the accumulator's
  flush-before-read contract is unaffected. What the map does not do is
  make a large read cheaper: that needs the read to hand back a borrowed
  view of the mapped bytes rather than a `Vec`, which is an API addition
  this does not make.

  The mapped bytes are the file as of the moment the map was taken, so a
  SWMR reader picks up its writer's appends when `refresh` retakes the
  map, and a read past the mapped length fails the way a read past the
  end of a file does.

- `Hdf5Reader::open_mmap` and `MmapFileHandle` are gone. They mapped a
  second copy of the file and handed it to the caller, who had no way to
  make the reader read through it; the mapping now lives under the one
  handle the reader already reads from.

- Reading a whole dataset is faster and no longer scales with how many
  datasets the file holds. A typed full read now lands in the vector it
  returns instead of being zeroed, read, and copied into a second buffer
  of the same size; path resolution asks the alias and link catalogs by
  key instead of comparing every entry; and datasets are found by name
  through an index rather than a scan. Against libhdf5 1.14.6 on the
  `perf/` probes: a 128 MiB contiguous read went from 1.79x to 0.89x of
  its time, and opening plus reading 2000 small datasets from 2.52x to
  0.29x. No stored bytes and no read result change.

- The `deflate` feature now also pulls in `zlib-rs`, which inflates
  filtered chunks; `flate2`/`miniz_oxide` still compresses them. Neither
  engine is the better choice for both directions — zlib-rs inflates the
  same streams 1.2x to 1.7x faster, while its deflate below level 9
  gives up as much as 2.5x of the compression ratio on periodic data. Written files are
  byte-for-byte what they were. Reading a 64 MiB deflated dataset in
  2 MiB chunks went from 123 ms to 92 ms against libhdf5 1.14.6's 46 ms,
  a third of which came from replacing `read_to_end` with an inflate
  loop over one grown buffer.

- **Breaking.** `DatasetAccess` no longer implements `Copy`. It gained
  the dapl prefix properties `virtual_prefix` and `efile_prefix`
  (`H5Pset_virtual_prefix` / `H5Pset_efile_prefix`), which are owned
  strings, so implicit copies became moves. `Clone` is still derived —
  add `.clone()` where a copy was relied on.

### Performance

- A reader now keeps the decompressed image of a filtered chunk a read
  did not consume whole, so the next read that wants the rest of that
  chunk places bytes out of it instead of inflating it again — libhdf5's
  per-dataset raw chunk cache, at its own 1 MiB / 521-slot defaults, and
  what makes a region-of-interest or row-at-a-time walk of a compressed
  dataset cost one inflate per chunk rather than one per read. On the
  `perf/run.py` deflate-slice workload (1024 sequential 8192-element
  slices of 64 MiB of f64 in 256 KiB deflated chunks, four slices to a
  chunk) that is 33.6 ms down to 12.0 ms against libhdf5 1.14.6's
  28.1 ms. A read that takes every chunk entire — any whole-dataset read
  — keeps nothing and pays nothing, and an unfiltered chunk still reads
  only the byte ranges the selection intersects. Read results are
  unchanged, byte for byte. The images live inside the dataset's decoded
  chunk index, so whatever drops that index drops them with it.

- A filtered chunk whose bytes land whole and contiguous in a read's
  output — every full chunk of a full read — now decodes straight into
  those output bytes instead of into a buffer of its own that was then
  copied out, which is the shape the unfiltered read already had. The
  chunks that do need scattering decode into an image sized from the
  chunk shape rather than one grown to it by doubling. On the
  `perf/run.py` deflate-read workload (64 MiB of f64 in 2 MiB chunks at
  level 6) that is 54 ms down to 23 ms against libhdf5 1.14.6's 46 ms,
  and a selection that stages every chunk instead goes from 39 ms to
  36 ms. Read results are unchanged, byte for byte.

- A hyperslab read of an unfiltered chunked dataset now reads only the
  byte ranges the selection intersects, as libhdf5 does, instead of every
  overlapping chunk whole: the 1000 64 KiB slices of a 128 MiB dataset
  chunked at 2 MiB that took 331 ms take 15 ms, and a full read of the
  same dataset drops from 223 ms to 161 ms by landing each chunk's bytes
  straight in the output. A filtered chunk still reads and decodes whole,
  and so does an unfiltered one whose selected runs are too small for a
  positioned read each to pay for itself.

- Writing a whole image into a chunked dataset no longer stages every
  chunk in a buffer of its own. A chunk whose bytes are already one
  complete run of the image — every full chunk of a 1-D dataset, and any
  chunk that spans the trailing axes whole — goes to the file straight
  out of the caller's slice, and the chunks that do need a gather share
  one buffer. On the `perf/run.py` chunked-write workload (128 MiB of
  f64 in 2 MiB chunks) that is 112 ms down to 47 ms, against libhdf5
  1.14.6's 49 ms, with the spread between the median and the minimum
  gone. The filtered batch writers compress from borrowed bytes for the
  same reason, halving what a window in flight holds.

- Creating many objects in one file no longer walks the whole file model
  per create, and the small metadata writes each one makes now leave as
  one write. Names are checked against an index instead of the six
  registries in turn, and `FileHandle` stages writes below 8 KiB into a
  1 MiB run that is emitted when the next write leaves it, so a gap the
  run bridges is read back and written out unchanged rather than
  invented. On the `perf/run.py` small-write workload (2000 datasets of
  128 f64) that is 15.5 ms down to 6.0 ms against libhdf5 1.14.6's
  13.0 ms, and 4072 `pwrite` calls down to 7 against its 2364. Written
  files are byte-for-byte what they were. The accumulator stays off
  under `threadsafe`, where concurrent writers would take turns flushing
  each other's bytes.

- A reader now decodes a chunked dataset's index once and keeps it,
  dropped the moment the dataset's catalog entry changes or a SWMR
  refresh replaces the catalog, so repeated slice reads stop re-walking
  the B-tree per call: the 1000-slice `perf/run.py` workload fell from
  5228 syscalls to 1233 and from 1.79x of libhdf5 1.14.6 to 0.91x.
  A typed hyperslab or point read lands in the vector it returns
  instead of staging a byte image, the fill pass covers only what the
  chunk plan proves it must, and a batch below two live chunks or
  256 KiB stays off the rayon pool — entering it per batch was what
  held the `parallel` build's slice read at 108 ms; it reads 8.7 ms now.

### Fixed

- Declaring a fill value on a dataset stored through an external file
  list no longer creates and fills its raw data files. `H5D__alloc_storage`
  allocates nothing for such a dataset and so never reaches the
  `H5D__init_storage` that would tile the fill into it; the files come
  into existence when something writes them.

## 0.4.3

### Changed

- **Breaking.** `Hdf5Writer::create_chunked_dataset_compressed` is gone.
  Its body was `create_chunked_dataset_with_pipeline` line for line, down
  to the filtered extensible-array header it lays out, differing only in
  building the pipeline itself; call that with
  `FilterPipeline::deflate(level)` instead. Two copies of a chunk-index
  layout is one copy too many — the v5 layout-version rule had to be
  written into both.

### Added

- `H5Dataset::read_numeric_as::<T>()` and `read_numeric_slice_as::<T>()`:
  datatype-aware numeric reads. Where `read_raw::<T>` only checks that
  `T`'s size matches the stored element size (so an `i64` read of a
  `uint64` dataset reinterprets bits, and a big-endian source is misread),
  these inspect the datatype message — class, signedness, byte order,
  width — and convert per element. Integer→integer is checked and errors
  with the element index and value instead of wrapping; `f32`→`f64`
  widens exactly; `f64`→`f32`, float→integer and integer→float are
  rejected. `read_raw` is unchanged. (issue #11)

- Global-heap collections extend in place, completing the CWFS parity:
  when no listed collection can take a vlen object, the writer now grows
  one — the file allocation via the allocator's new `try_extend`
  (end-of-file bump or consuming an adjacent released block, libhdf5's
  `H5MF_try_extend`) and the collection's declared size plus free-space
  marker (`H5HG_extend`) — before falling back to a fresh collection.
  Growth is `max(collection_size, shortfall)` capped at the 64 KiB
  `H5HG_MAXSIZE`, as upstream computes it. A small-then-big attribute
  pair used to cost two collections; it now costs one.

### Fixed

- A v2 B-tree chunk index re-serializes at the node size its header
  declares instead of this writer's compile-time 2048. Reopening a file
  whose tree uses another node size (libhdf5 built with a different
  `H5D_BT2_NODE_SIZE`, or any other writer) previously left the dataset
  a re-link placeholder; it now reconstructs and grows, with node blocks,
  the rewritten B-tree header, and the object header's layout message all
  carrying the creator's node size and split/merge percentages — the
  layout message used to be re-stamped with the defaults on every close.

- Reopening a file for append now reconstructs *paged* fixed-array chunk
  indexes (any fixed-shape dataset with more than 1024 chunks). The
  writer has emitted the paged layout since paged-write support landed,
  but `open_append` still refused it, leaving such a dataset a re-link
  placeholder: writes to it failed and deleting it leaked every chunk
  plus the index. Reconstruction honors the page-init bitmap — pages
  libhdf5 never wrote are skipped, not decoded — so a partially written
  h5py file can be completed in place. (Cross-validated both directions
  against h5py, including the uninitialized-page case.)

- `delete_dataset` and `delete_group` now follow libhdf5's `H5Ldelete`
  semantics against hard links: deleting a name only unlinks it, and an
  object a hard link still names survives under the link's path —
  promoted to its primary name, a group bringing its whole subtree —
  with storage freed only when the last name goes. Deleting a dataset
  used to destroy the object and leave its hard links silently
  unemitted. A path naming a hard link itself removes just that link
  (previously `NotFound`, so links could never be removed). Hard links
  also survive reopening the file for append — each used to come back
  as an independent dataset carrying the same storage addresses, so
  deleting one name freed blocks and the shared object header the other
  names still referenced. And like `H5Dopen`/`H5Lcreate_hard`, an alias
  path now resolves for `dataset_writer` and as a link target.

- Paths traverse group hard links, the way HDF5 paths always resolve
  through links: creating, writing, annotating, reading, and deleting
  through an alias path (`root.group("inner_alias")`,
  `file.dataset("inner_alias/ds")`) lands on the link's target group.
  Writer-side, every path entry point canonicalizes group-link
  prefixes; reader-side, the discovery walk records the alias of an
  already-visited group header instead of only skipping it, and
  lookups resolve through those aliases. Deletion still keeps the
  *leaf* literal — `H5Ldelete` removes the named link itself, not its
  target.

- Reopening a file for appending now reads fixed-array and v2-B-tree
  chunk indexes back into the writer, as it already did for extensible
  arrays. Those datasets used to come back as re-link placeholders:
  writes to them were refused, and deleting one freed only its
  attributes and object header while every chunk block and the index
  structures leaked. A paged fixed array or a v2 B-tree with a foreign
  node size (neither of which this writer creates) still comes back
  re-link only.

- Vlen writes now pack their heap objects into existing global-heap
  collections with free space, tracking them the way libhdf5's CWFS
  list (`H5HG_insert`) does, and a batch of more than 65535 strings
  spills into a further collection instead of failing with "global
  heap collection is full". Every vlen write call used to allocate its
  own collection, so each small string attribute or dataset paid the
  4096-byte `H5HG_MINALLOC` minimum for a block that held one value,
  and one call could never exceed a single collection's 16-bit object
  index space. Freed space from replaced or deleted vlen values is
  re-listed for packing, so replace loops settle inside one collection.
  Under SWMR active, batches keep getting fresh collections — packing
  rewrites a block a streaming reader may be walking.

- `delete_dataset` and `delete_group` now free the file space the
  deleted objects owned, the way libhdf5's `H5O_delete` does: chunk
  blocks and the chunk-index structures themselves (extensible-array
  header/index/super/data blocks, fixed-array header and data block,
  v2-B-tree header and nodes), contiguous data blocks, the global-heap
  objects of variable-length data and attributes, and — on reopened
  files — the on-disk object header block. They used to only unlink, so
  every create/delete cycle grew the file by the object's whole
  footprint, and finalize even wrote a fresh orphan header for each
  deleted object. Deletes are refused while SWMR streaming is active
  (a reader may hold the freed addresses; libhdf5 forbids it too), and
  name resolution for `create_group` parents and dataset→group
  assignment no longer matches soft-deleted groups, which could attach
  a new object to a deleted parent and lose it at close.

- SWMR attribute setters now error after `start_swmr` instead of
  appearing to succeed, matching libhdf5's ban on attribute changes
  during SWMR writes. Object headers are frozen once streaming starts,
  so a post-start change was committed at close only when its header
  happened to be rebuilt — group attributes always, dataset attributes
  only if the dataset also received chunk writes — and silently dropped
  otherwise; replacing a vlen attribute also stranded the superseded
  value's 4096-byte heap collection forever, since a streaming reader
  may still hold its references. Behavior change: calls that used to
  return `Ok` now fail; set attributes before `start_swmr`.

- `set_extent` shrinks now prune stored chunks, matching libhdf5's
  `H5D__chunk_prune_by_extent`: a chunk entirely beyond the new extent is
  removed from the chunk index (extensible-array, fixed-array, and v2
  B-tree) and its storage freed for reuse — it used to stay allocated and
  indexed forever — and a chunk the new extent cuts through has its
  out-of-extent region overwritten with the fill value. Behavior change:
  growing the extent back now reads fill values where it used to resurrect
  the stale pre-shrink data. Under SWMR the index entries are still
  cleared but the blocks are kept, the rule libhdf5 applies in
  `H5Dearray.c`.

- Global-heap objects carry their on-disk reference count through
  decode and encode. It was hardcoded to 1 on every encode — libhdf5
  writes 0 on insert (`H5HG_insert`), and rewriting a foreign
  collection after an object removal reset any count its virtual-dataset
  layer had raised via `H5HG_link`. New objects now encode 0, matching
  libhdf5 byte-for-byte; decoded objects keep what the file declares.

- Creating a zero-element vlen dataset (`write_vlen_strings`,
  `write_vlen_bytes`, `write_vlen_strings_compressed`) or an empty
  string-array attribute no longer writes a global-heap collection: an
  empty collection still encodes to the 4096-byte minimum, and with no
  reference pointing at it the block was orphaned. The empty dataset or
  attribute itself is still created.

- A rejected vlen write no longer orphans a global-heap collection.
  `append_vlen_strings` wrote the batch's collection before checking the
  dataset was chunked, and `write_vlen_strings_slice` wrote it before
  the slice write could refuse a dataset with no writable storage (a
  reopened fixed-array/v2-B-tree dataset, which this crate re-links but
  cannot write) — every failed call grew the file by a 4096-byte block
  nothing referenced. All deterministic rejections now run before the
  collection is allocated.

- Variable-length reads no longer return silent empty strings when the
  global-heap collection cannot be resolved. The reader capped
  collections at 64 MiB — libhdf5 has no cap, and this crate's writers
  put a whole write call's strings into one collection, so reading back
  a large batch blanked every string. The cap is gone, and the failures
  libhdf5 treats as errors (`H5HG__cache_heap_deserialize`: bad `GCOL`
  signature, declared size below 4096) are now hard errors here too, as
  are a reference to an object missing from its collection and an object
  index that overflows the 16-bit on-disk field. A nil reference
  (address 0) still reads as the empty value. Applies to both dataset
  and attribute reads, which now share one collection loader.

- Reopening a file for writing (`open_rw` / `open_append`) now keeps
  every group and its attributes. The reopen rebuilt its group registry
  from dataset paths alone, so a bare `open_rw` + `close` deleted any
  group with no dataset beneath it (empty, subgroup-only, or NeXus
  attribute-only groups) and stripped the attributes — `NX_class`
  included — off the groups that survived. Groups are now registered
  from the file's link records with the attributes their headers carry,
  which also lets a reopen session set attributes on a dataset-less
  group.

- A `set_extent` shrink of a variable-length dataset now releases the
  global-heap objects of the elements it discards — both those in pruned
  chunks and those a straddling chunk's fill refill overwrites. They used
  to stay in their collections forever, so every shrink stranded at least
  one 4096-byte collection; an append/shrink cycle now reuses the freed
  blocks and the file size settles. This is more than libhdf5 does (its
  `H5D__chunk_prune_by_extent` strands them too), matching this crate's
  existing element-replace behavior. No-op under SWMR, like every other
  heap release.

- An extent change made in a reopen session with no chunk write is now
  persisted at close. The finalize path inferred "modified" from the
  session's chunk-write count alone, so `open_rw` + `set_extent` (or
  `extend`) + `close` kept the old dataset header and silently dropped
  the new shape.

- `H5Attribute::read_numeric::<T>` validates the stored datatype against
  `T`'s before reinterpreting the value bytes. It used to transmute
  unconditionally — and its length check was `<`, not `==` — so reading an
  `f64` attribute as `f32` returned the low half of the double's bit image,
  and big-endian, differently-classed, or even vlen-string attributes came
  back as garbage values. A mismatch is now a `TypeMismatch` error; the new
  `H5Attribute::read_numeric_as::<T>()` is the converting read, with the
  same checked / widening-only policy as the dataset method, and returns
  every element of an array attribute.

- `SwmrFileReader::read_dataset::<T>` and `read_slice::<T>` check `T`
  against the dataset's stored element width. They only checked that the
  byte count divided evenly, so reading an `f64` dataset as `i32` silently
  returned twice as many reinterpreted values; a width mismatch is now a
  `TypeMismatch` error, the same rule as `H5Dataset::read_raw`.

- Rewriting variable-length string elements frees the superseded global-heap
  objects *before* allocating the replacement collection, the order
  libhdf5's `H5T__vlen_disk_write` uses, so the freed space is eligible for
  immediate reuse and reopen-replace loops no longer grow the file every
  session. (issue #10)

- Replacing a variable-length string attribute releases the superseded
  value's global-heap objects, before the replacement's collection is
  allocated (the same free-before-alloc order as the dataset fix below),
  so updating a vlen attribute — in one session or across reopen-replace
  sessions — no longer strands one collection block per update. All three
  attribute lists (root, group, dataset) route replacement through one
  owner, which also covers a numeric value replacing a vlen one.
  **Behavior change:** writing a dataset attribute whose name already
  exists now replaces it, as root and group attributes (and h5py) always
  did; previously the dataset header accumulated duplicate same-name
  attribute messages.

- On close, the writer frees the object-header blocks it supersedes —
  root group, groups, and modified datasets are rewritten at fresh
  addresses each session, and the old blocks were simply abandoned,
  leaking a few dozen bytes per reopen cycle. Not done under SWMR, where
  a live reader may still walk the old headers. (issue #10)

## 0.4.2

### Added

- `H5File::set_libver_latest` opts datasets created after the call into the
  latest file format, the equivalent of libhdf5's
  `H5Pset_libver_bounds(low = H5F_LIBVER_V200)`: filtered chunked datasets
  get a version-5 data layout message whose chunk indexes store on-disk
  chunk sizes in fixed 8-byte fields, removing the overflow risk when a
  filter expands a chunk. Off by default — a v5 file needs libhdf5 ≥ 2.0
  (h5py bundling hdf5 1.14 rejects it), while the default v4 stays readable
  everywhere. Independent of the knob, a chunk larger than 4 GiB forces
  version 5, matching libhdf5, because v4 cannot represent its size field.
  The version read from an existing file is preserved on reopen, so
  appending to a v5 file never silently downgrades it. In-memory chunk-size
  fields in the fixed-array and v2-B-tree indexes widened from `u32` to
  `u64` to carry the 8-byte field. (issue #8)

### Fixed

- Concurrent operations on the *same* dataset serialize wholly under the
  `threadsafe` feature. Each dataset now carries an operation lock beside
  its metadata slot; every public write entry (`write_chunk*`,
  `write_slice`, `append*`, `extend`/`set_extent`, `flush`) holds it for
  the operation's full duration. The per-slot mutex only serialized each
  individual acquisition, so two threads appending to one dataset could
  interleave between the buffer take, the chunk writes and the extend —
  losing or doubling rows. Same-dataset concurrency was previously
  documented as unsupported; it is now correct, and writes to different
  datasets still never contend.

- Chunk geometry is validated at every dataset create, the rule libhdf5
  applies in `H5D__chunk_construct`: the chunk rank must match the dataspace,
  no chunk dimension may be zero, and a chunk dimension may not exceed a
  fixed maximum dimension unless that dimension's current size is zero. The
  extensible-array and compressed-vlen creators previously accepted any
  geometry, and a chunk wider than a fixed dimension made appends land rows
  at the chunk stride — `[1, 2, 3, 4]` read back as `[1, 2, 0, 0]`.

  **Behavior change:** `SwmrWriter::create_streaming_dataset_tiled` no longer
  accepts a chunk tile larger than the frame. libhdf5 refuses to create that
  geometry, so no libhdf5-based writer (including the NDFileHDF5 tiling
  controls the API mirrors) can produce such a file; previously the frame was
  zero-padded up to the tile.

- `append_vlen_strings` now applies the same character-set rule as
  `write_vlen_strings_slice` — non-ASCII strings are rejected when the
  dataset declares ASCII, instead of being stored mislabeled (libhdf5
  stores the bytes unvalidated; h5py raises on the same mismatch) — and
  refuses a dataset whose elements are not variable-length strings, which
  it previously overwrote with vlen references as raw bytes.

- The append buffer records the absolute row its frames belong to, and
  every operation that writes rows the buffer holds flushes it to the
  chunks first. Before this, the buffer's position was derived from the
  current extent, and two operations broke the derivation: a typed
  `write_slice` into the buffered tail was silently overwritten by the
  flush at close (write 99, read back 50), and an `extend` with buffered
  appends made the flush land them at the extended end instead of where
  they were appended. `write_vlen_strings_slice` drops its
  patch-the-buffer path for the same flush-first rule.

- Appends work on every chunk index and chunk shape. The append paths'
  chunk writes required the extensible-array index, so appending to a
  fixed-array or v2 B-tree dataset buffered fine and then failed at
  `close()` with "not a chunked dataset", losing the buffered rows. They
  also packed rows at the frame stride, so a chunk row narrower than the
  frame — legal, libhdf5-creatable geometry — corrupted the first chunk
  and errored on the second. Append writes now go through the same
  index-generic hyperslab engine as `write_slice`, which also makes
  appends to reopened 0.4.0 files with a wider-than-row chunk land
  correctly instead of reading back `[1, 2, 0, 0]` for `[1, 2, 3, 4]`.

- Every dataset creator checks the new name is unique before registering
  the dataset. The vlen creators and `create_chunked_dataset_compressed`
  skipped the check, so creating two datasets under one name silently
  emitted an invalid file with two same-named links. The check-then-push
  pair is now a witness type (`begin_create` → `push_dataset`), so a
  creator cannot skip it.

- Chunk slots are computed against the **maximum-extent** chunk grid, the
  libhdf5 rule (`max_down_chunks` in H5Dfarray.c/H5Dearray.c/H5Dnone.c;
  the fixed array is sized from `max_nchunks`). Slots were computed from
  the *current* extent, which coincides only while every dimension after
  the first sits at its maximum — any other geometry wrote files libhdf5
  reads differently, and extending re-scrambled the mapping. One owner
  (`io::chunk_grid`) now serves the writer, the reader, and the dataset
  API. Fallout fixed with it:
  - The builder silently dropped a finite `max_shape` on the fixed-array
    path (no unlimited dimension): the array was sized from the current
    shape and the stored dataspace had no maximum, so the dataset could
    never grow. `create_fixed_array_dataset_with_max` sizes the array
    from the maximum's grid and such datasets now extend/append up to
    their maximum. The fixed-shape creators keep their signatures and
    now store `max_dims == dims` explicitly.
  - **Behavior change:** growing a dataset past its stored maximum — or
    growing one with *no* stored maximum at all — is rejected by
    `extend_dataset`/`set_dataset_extent`, matching `H5Dset_extent`
    (libhdf5 defaults maxdims to dims at creation). Previously the grow
    succeeded and writes failed later, or scrambled chunk slots.
  - **Behavior change:** creating an extensible-array dataset whose
    unlimited dimension is not dimension 0 is rejected. Its chunks have
    no fixed linear slot without libhdf5's swizzling (not implemented);
    the geometry previously re-indexed — i.e. silently lost — chunks on
    every extend. Reading such a file (libhdf5-written) now errors
    instead of returning wrong data.

## 0.4.1

### Added

- `H5Dataset::read_strings` and `read_strings_lossy` decode a whole string
  dataset in one call, at whatever width the file declares (issue #5, requested
  by @janosh). Reading
  a fixed-string column previously meant `read_raw_bytes` plus hand-written
  slicing, and the width is a per-dataset property, so the caller had to
  hard-code one and get it wrong on the next file. Both string datatypes go
  through the same call, the padding rule decides where each value ends, and
  the character set is enforced — `read_strings` fails on bytes that do not
  decode, `read_strings_lossy` substitutes U+FFFD for producers that mislabel
  the character set.

- `H5Dataset::write_vlen_strings_slice` replaces variable-length strings at an
  arbitrary offset (issue #6, requested by @janosh). Vlen datasets could only
  be created whole or
  appended to, so correcting one entry meant rewriting the dataset. The new
  strings go into one global-heap collection and their references are written
  over the range; elements still held in the append buffer are patched there,
  so the flush at close does not write the pre-update reference back over
  them.

- Superseded global heap objects are now freed. Overwriting a vlen element
  reads the reference it replaces first and removes the object it names, as
  libhdf5 does (`H5T__vlen_disk_write` → `H5T__vlen_disk_delete` →
  `H5HG_remove`): the collection is rewritten at its existing size with the
  recovered bytes given to its free-space marker, and one left with no objects
  returns its block to the allocator. Without this, each update stranded a
  4096-byte collection (`H5HG_MINALLOC`), so a column updated in a loop grew
  the file without bound. Under SWMR the release is suppressed, since a reader
  may still be following those references — the same rule a relocated chunk's
  old block follows.

### Fixed

- A vlen sequence of 4 GiB or more is now refused instead of silently
  truncated. Every vlen write site cast the byte length to the 32-bit on-disk
  length field with `as u32`, so the heap object stored all the bytes while
  the reference recorded the wrapped length — reads returned the low-32-bits
  prefix with no error. The conversion now has one owner (`vlen_seq_len`)
  that errors.

## 0.4.0

### Changed

Breaking, all in `format::chunk_index::btree_v2`, from giving the v2 B-tree a
real multi-node shape and a derived filtered size-field width:

- `Bt2ChunkIndex::encode` is gone. It returned one header image and one leaf
  image, which cannot describe a tree deeper than a single node. Build the
  tree with `Bt2ChunkIndex::build_tree`, then `Bt2Tree::encode` for the node
  images and `Bt2Tree::header` for the header.
- `Bt2ChunkIndex::new_filtered` and `Bt2Header::new_for_filtered_chunks` take
  the chunk-size field width as a third argument. It is derived from the chunk
  size (`compute_chunk_size_len`) because that is what libhdf5 recomputes when
  it reads a version-4 layout message; a fixed width produced records libhdf5
  misparsed.
- `BT2_FILT_CHUNK_SIZE_LEN` is gone for the same reason — the width is derived
  per dataset, never a constant.

### Added

- `write_slice` now works on chunked datasets, including compressed ones
  (issue #2). It was previously rejected with "write_slice is only for
  contiguous datasets", so updating one row of an appendable dataset meant
  rebuilding and rewriting the whole thing — O(dataset) memory and I/O for an
  O(row) change.

  The selection is decomposed onto the chunk grid and only the intersecting
  chunks are touched. A chunk the selection covers entirely is written
  straight from the caller's buffer; a partially covered chunk is read,
  patched and written back (libhdf5 makes the same distinction in
  `H5D__chunk_lock`'s `relax` flag). Regions of a chunk that no write has
  reached hold the dataset's fill value. All three chunk index types
  (extensible array, fixed array, v2 B-tree) are supported.

- Compression now works on datasets with two or more unlimited dimensions,
  which use a v2 B-tree chunk index. The combination was previously rejected
  with "compression of v2 B-tree (multi-unlimited-dimension) datasets is not
  yet supported", although libhdf5 supports it (`H5D_BT2_FILT` in
  `H5Dbtree2.c`) and h5py produces one from `maxshape=(None, None)` plus
  `compression=`. The index now writes type-11 records carrying each chunk's
  stored size and filter mask, so a partial `write_slice` can decompress,
  patch and recompress a chunk and relocate it when its size changes.

- `write_chunk_raw_at` — the coordinate-addressed direct chunk write
  (`H5Dwrite_chunk`), storing already-filtered bytes verbatim under a
  caller-supplied per-chunk filter mask. This is the form a v2-B-tree-indexed
  dataset needs: with two or more unlimited dimensions there is no fixed chunk
  grid for the linear `write_chunk_raw` index to mean anything against, so
  that entry point now points here instead of rejecting the dataset outright.
  It works on the extensible- and fixed-array indexes too. Direct writes now
  also range-check the stored size against the index's chunk-size field on all
  three indexes (libhdf5 `H5D_CHUNK_ENCODE_SIZE_CHECK`) rather than truncating
  it silently.

### Fixed

- Appending after reopening a file no longer erases the rows already in the
  chunk the new frame lands in (issue #3). An append that leaves its chunk
  partial is buffered until close, and the flush built a fresh fill-value
  chunk around the buffered frame instead of reading what the chunk already
  held — so `append(&[1, 2, 3])`, close, reopen, `append(&[4, 5, 6])` read
  back as `[0, 0, 0, 4, 5, 6]`. The same file written in one session was
  correct, because the in-session append path did read-modify-write it.
  All three append entry points now place their frames through one owner
  that preserves everything outside the span it writes.

- A v2 B-tree chunk index is now written with its records ordered by scaled
  offsets. libhdf5 searches a B-tree node by bisection (`H5D__bt2_compare`
  orders records with `H5VM_vector_cmp_u`), and records were appended in
  insertion order, so a file was only correct when the caller happened to
  write the chunk grid in ascending order. Writing it in any other order —
  which `write_chunk_at` permits — produced a file this library read back
  perfectly while libhdf5 and h5py saw the out-of-order chunks as fill: wrong
  data, with no error. Records are now inserted in sorted position and
  lookups bisect.

- The width of a filtered v2-B-tree record's compressed-size field is now
  derived from the chunk size, matching what libhdf5 recomputes for a
  version-4 layout message (`H5D_BT2_COMPUTE_CHUNK_SIZE_LEN`). The header
  constructor and the index previously disagreed about it (a 32- versus
  36-byte record); both now take it from one value.

- A v2 B-tree chunk index is now a real tree of fixed-size nodes, and flushing
  it no longer leaks. Node size was previously derived from the record count
  and everything lived in one depth-0 leaf, which caused two failures: the
  leaf grew with every chunk, so each flush allocated a larger block and
  stranded the previous one; and one node had to hold every record, but a
  node's record count is a `u16`, so a dataset past 65535 chunks truncated it
  silently. Nodes are now 2048 bytes (libhdf5's `H5D_BT2_NODE_SIZE`, which the
  layout message already declared) and the records are bulk-loaded into as
  many levels as they need, with internal nodes carrying the separators and
  subtree totals libhdf5 descends. Because every node is the same size, a
  flush overwrites the blocks already on disk and allocates only the
  shortfall, so no block is orphaned and the addresses a reader holds stay
  valid. A tree that loses nodes releases the surplus blocks to the allocator,
  except under SWMR where a reader may still hold a header naming them.

- Rewriting a chunk no longer leaks its old file block. Every chunk write
  previously allocated fresh space and left the previous block stranded, so
  repeatedly rewriting the same chunk grew the file without bound — including
  through `append`. A chunk is now placed by consulting its index entry first:
  an unfiltered chunk (whose size never changes) is rewritten in place, and a
  filtered chunk that no longer fits its old block is relocated with the old
  block released to the allocator for reuse. This mirrors libhdf5's
  `H5D__chunk_file_alloc` / `H5MF_xfree`. Under SWMR the release is suppressed,
  since a reader may still be following the old address.

- `FileAllocator` gained a free list, so released blocks are reused before the
  file grows. Best fit with merging of adjacent blocks; like libhdf5's default
  strategy the list is not persisted to disk, so a block released but unused at
  close remains slack in the file.

## 0.3.2

### Fixed

- File creation no longer issues an `ftruncate`-to-0 on a brand-new empty
  file. On ext4 (with the default `auto_da_alloc`), that truncate arms
  replace-via-truncate protection on the inode, which turns the final
  `close(2)` into an implicit writeback of everything written since (~330 ms
  for a 512³ f32 dataset) — silently defeating `close_no_sync`, whose skipped
  `fsync`s were then paid inside `close(2)` anyway. The truncate now runs only
  when the file already has content, which is the only case it exists for
  (destroying prior contents after the create lock is validated). The
  lock-before-truncate ordering is unchanged, and creating over an existing
  non-empty file still truncates it. Verified on ext4: `close(2)` after a
  `close_no_sync` write went from ~326 ms to ~0 ms.

## 0.3.1

### Added

- `H5File::close_no_sync` (and the underlying `Hdf5Writer::close_no_sync`) —
  a close that finalizes the file (writes all object headers and the
  superblock, so on return it is a complete, valid HDF5 file readable by any
  process) but skips every `fsync` in the finalize path. The bytes are handed
  to the OS but are not guaranteed durable against power loss or an OS crash
  until the OS flushes its page cache. This trades durability for speed for
  bulk output that can be regenerated; the `fsync`s otherwise dominate close
  latency. `close` remains durable, and dropping a file without calling either
  finalizes durably.

  The finalize path has two durability points — the final `sync_all` and the
  per-indexed-dataset `sync_data` inside `flush_dataset` — and both are skipped
  by `close_no_sync`, so a file with many chunked datasets sees no `fsync` at
  all. The public `flush_dataset`, SWMR finalize/flush paths, and
  `H5Dataset::flush` are unchanged and still sync.

## 0.3.0

Parallel chunk I/O under the `parallel` feature, a private thread pool that
bounds the CPU footprint, and a correctness fix in the parallel filter path.

### Added

- Parallel chunk I/O when the crate is built with the `parallel` feature
  (rayon), doing intra-process chunk-level work that libhdf5's default
  (non-MPI) path does not:
  - **Reads.** A single owner, `read_and_decompress_chunks`, drives every
    chunk index type (extensible-array, fixed-array, B-tree v1, B-tree v2).
    On Unix and Windows — where positioned reads carry their own offset and
    never consult a shared file cursor — the per-chunk disk read and its
    decompression run fused in one parallel pass, overlapping I/O across
    cores. On targets without a positioned-read API, reads stay serial and
    only decompression parallelizes.
  - **Writes.** Full-image chunked writes (`write_raw` on a filtered dataset)
    compress their chunks in parallel for both the extensible-array and
    fixed-array layouts, in bounded windows. B-tree v2 datasets are always
    stored unfiltered, so they remain serial.
  - **Bounded CPU footprint.** All of the crate's rayon work runs on a private
    thread pool sized to **half** the logical cores by default, rather than
    rayon's global pool (which defaults to every core). This keeps a single
    HDF5 read or write from saturating the machine and starving co-running
    processes. Override the thread count with the `RUST_HDF5_IO_THREADS`
    environment variable. The pool never calls `build_global()`, so it does
    not fight the host application for the global pool, and if it cannot be
    built (the OS refuses worker threads) each parallel section falls back to
    serial execution instead of panicking.

### Changed

- **Breaking (`parallel` feature).** `apply_filters_parallel` and
  `reverse_filters_parallel` in `format::messages::filter` now return
  `FormatResult<Vec<Vec<u8>>>` instead of `Vec<Vec<u8>>`. They propagate a
  per-chunk filter error instead of silently substituting the raw bytes, so
  callers must handle the `Result`. This is the only public API change and is
  the reason for the minor version bump.

### Fixed

- Parallel chunk compression no longer swallows a filter error into raw bytes
  recorded under `filter_mask = 0`. Previously a compression failure (an
  szip/bzip2/unknown/scale-offset filter, or a codec whose feature was not
  compiled in) stored the uncompressed bytes while marking the chunk as fully
  filtered, so the reader would try to reverse-filter unfiltered data and
  corrupt the chunk. Both the extensible-array and fixed-array batch writers
  now route through one error-propagating compressor. deflate never triggered
  the bug, so no existing deflate file is affected.

### Performance

- Multi-dimensional whole-image reads scatter each chunk into the output by
  contiguous last-axis run (`copy_from_slice`) instead of element by element,
  matching the write path.
- Measured on a 12-core machine (throughput, `--features parallel` vs serial),
  1000-chunk datasets:
  - compressed read: +264% at half cores (617 MiB/s -> 2.18 GiB/s), ~5x at
    full cores;
  - compressed `write_raw`, extensible array: +297% at half cores
    (31 -> 121 MiB/s);
  - compressed `write_raw`, fixed array: +340% at half cores
    (32 -> 141 MiB/s).

## 0.2.28

### Added

- Zero-allocation reads into a caller-provided buffer, the Rust analogue of
  HDF5 C `H5Dread(..., buf)` and h5py `Dataset.read_direct`:
  - `H5Dataset::read_raw_into::<T>(out: &mut [T])` — read the whole dataset
    image into `out`.
  - `H5Dataset::read_slice_into::<T>(out: &mut [T], starts, counts)` — read a
    hyperslab into `out`.

  The data is decoded straight into `out` with no intermediate `Vec`, so a
  pinned / page-locked host buffer can be filled in one pass and DMA'd to a GPU
  without the staging copy a `read_raw` + copy-into-pinned would incur. Both
  validate that `T::element_size()` matches the dataset's on-disk element size
  (`TypeMismatch` otherwise) and that the buffer length is exactly the read
  size. They are the zero-copy counterparts of `read_raw` / `read_slice` and
  share the same buffer-filling core, so every layout and chunk index type
  (contiguous, compact, btree-v1, single-chunk, fixed-array, extensible-array,
  btree-v2) is handled identically. Verified against the allocating readers on
  contiguous, multi-chunk, single-chunk, and deflate-compressed layouts.

## 0.2.27

### Added

- N-dimensional array attributes, generalizing the 1-D array setters added in
  0.2.26 to an arbitrary shape for both numeric and variable-length string
  attributes:
  - `H5File::set_attr_array_numeric_nd` / `set_attr_string_array_nd` (root group)
  - `H5Group::set_attr_array_numeric_nd` / `set_attr_string_array_nd`
  - `H5Attribute::write_string_array` now honors the full `AttrBuilder::shape`
    of any rank (the previous 1-D-only restriction is removed), matching the
    already-N-D `write_array` for numeric attributes.

  `shape` gives the dataspace dimensions and `values` is the row-major data,
  whose length must equal the product of `shape` (an empty `shape` is a scalar);
  a mismatch returns an error instead of truncating. The 1-D
  `set_attr_array_numeric` / `set_attr_string_array` setters are now thin
  wrappers over the N-D forms with `shape = [values.len()]`, so existing callers
  are unaffected. Verified by h5py cross-validation: a 2x3 `i32` and 2x2x2 `f64`
  numeric attribute, and 2x3 / 2x2 / dataset-builder vlen-string attributes, all
  read back with the exact multi-dimensional shape and row-major values.

## 0.2.26

### Added

- 1-D array attributes for files, groups, and the attribute builder, extending
  the scalar attribute setters:
  - `H5File::set_attr_string_array` / `set_attr_array_numeric` (root group)
  - `H5Group::set_attr_string_array` / `set_attr_array_numeric`
  - `H5Attribute::write_string_array` (builder path; requires a 1-D `shape([n])`
    and validates `values.len() == n`)

  String arrays are stored as a `[n]` dataspace of variable-length UTF-8 string
  references backed by one shared global-heap collection, so h5py reads them back
  as a 1-D array of Python `str`; numeric arrays use a `[n]` dataspace of
  little-endian elements and read back as a NumPy array. Verified by h5py
  cross-validation (root + group string/numeric arrays, dataset-builder string
  array).

## 0.2.25

### Added

- The `threadsafe` feature now provides real write concurrency. Built with
  `--features threadsafe`, `H5File` is `Send + Sync` and writer operations —
  create, append, extend, chunk write, and metadata — run concurrently across
  *distinct* datasets on a shared `&H5File` (e.g. a Rayon `par_iter` writing
  one dataset per task). The single-threaded default build keeps its
  `Rc`/`RefCell` zero-overhead path unchanged. Internally this is a lock-free
  `AtomicU64` file-space allocator, positioned `pread`/`pwrite` with no shared
  cursor, a per-dataset-`Mutex` registry behind a read-mostly `RwLock`, and
  compression run outside the per-dataset lock. Verified with loom interleaving
  models and multi-threaded create/append/metadata stress tests plus h5py
  read-back. Concurrent writes to a *single* dataset remain unsupported;
  serialize those externally.
- Runtime compound (record) datatypes: `DatasetBuilder::datatype(...)` overrides
  the element type and `H5Dataset::write_raw_bytes`/`read_raw_bytes` move raw
  element bytes, so a `{id: i32, val: f64}` record round-trips and reads back as
  a structured array in h5py.
- Variable-length byte arrays — a vlen sequence of `u8` — via the
  `VarLenSequence` datatype, with create/append and `read_vlen_bytes`.
- `Group::dataset_writer(...)`, and the vlen-string dataset helpers now return an
  `H5Dataset` so attributes can be attached to those datasets.

### Changed

- Compression is now usable through the natural builder API. Requesting a filter
  (deflate/zstd/`filter_pipeline`) without explicit chunk dimensions auto-chunks
  the dataset as one whole-dataset chunk instead of silently dropping to the
  contiguous path and discarding the filter, and `write_raw`/`write_raw_bytes`
  now accept chunked datasets, scattering the row-major image across the chunk
  grid (edge chunks zero-padded).
- String attributes are written as variable-length UTF-8 (read back as Python
  `str` by h5py) instead of fixed-length strings (which h5py returned as
  `bytes`).

### Fixed

- `H5File::close()` (and `SwmrFileWriter::close()`) finalize exactly once: a
  finalize failure is now reported through the returned `Result` and is no
  longer re-attempted by the writer's `Drop`.
- Concurrent creation of two objects with the same name (under `threadsafe`) now
  reliably fails for all but one creator instead of racing past the
  duplicate-name check and writing an invalid file with two same-named links.
- The writer no longer silently swallows a finalize error on drop; it is now
  reported on stderr (use `close()` to handle it as a `Result`).
- The `threadsafe` feature no longer builds on targets that lack positioned file
  I/O (neither Unix nor Windows), where the seek-based fallback would race the
  shared file cursor; it now fails to compile there with an explanatory message.

## 0.2.24

### Fixed

- Hyperslab slice reads and writes no longer issue one I/O per last-axis
  row. `read_slice`/`write_slice` now coalesce trailing fully-selected
  dimensions into a single contiguous transfer: a `[:, r0:r1, :]` read of a
  `[nproj, nz, nx]` contiguous dataset becomes `nproj` reads instead of
  `nproj * (r1 - r0)` per-row reads, and `[r0:r1, :, :]` becomes a single
  read. The contiguous, compact, and all chunked layouts share one
  contiguous-run primitive (`io::hyperslab::for_each_contiguous_run`), so the
  read and write paths stay symmetric.
- Chunked `read_slice` now reads only the chunks that overlap the selection
  instead of materializing the whole dataset and extracting the sub-region.
  Each chunk∩selection is copied as contiguous last-axis runs, and this
  applies uniformly to single-chunk, fixed-array, extensible-array, and
  v1/v2 B-tree chunk indices (the previous extensible-array-only fast path is
  removed, subsumed by the general path).
- Contiguous slice reads no longer perform a per-call `fstat`; bytes are read
  straight into the caller's pre-sized output buffer.

## 0.2.23

### Added

- `SwmrFileWriter::create_grid_dataset(name, dims, chunk)` — create a
  fixed-shape multi-dimensional grid dataset whose chunks are filled at
  explicit positions, rather than appended along a single unlimited axis
  (`create_streaming_dataset`). This is the AreaDetector "extra dimensions"
  layout: a scan of known size (e.g. `[Na, Nb, H, W]`) filled in odometer
  order. Because the dataspace is fully bounded, it uses the fixed-array
  chunk index — the index libhdf5 requires when there is no unlimited
  dimension; an extensible array would make the file unreadable
  ("didn't find unlimited dimension"). Verified readable by h5py.
- `SwmrFileWriter::write_chunk_at(ds_index, chunk_coords, data)` — write one
  full chunk at explicit chunk-grid coordinates of a grid dataset. Positions
  may be written in any order; unwritten positions read back as fill. Call
  `flush()` to make writes visible to SWMR readers. Rejects wrong-rank or
  out-of-grid coordinates and non-grid (streaming) datasets.

## 0.2.22

### Added

- `DatasetBuilder::datatype(dt)` — override the stored on-disk element
  datatype independently of the in-memory type parameter `T`. Combined with
  the new N-bit constructor, this lets a dataset store a reduced-precision
  fixed-point type while writing from a wider Rust integer.
- `FilterPipeline::nbit(&dt, d_nelmts)` — construct the N-bit filter
  (`H5Z_FILTER_NBIT`, id 5) for an atomic numeric datatype. The `cd_values`
  tree (`[nparms, need_not_compress, d_nelmts, NBIT_ATOMIC, size, order,
  precision, offset]`) mirrors libhdf5's `H5Z__set_local_nbit`, so packed
  datasets are readable by h5py / libhdf5. Verified byte-compatible with
  h5py for 10- and 12-bit `u16` data, single- and multi-chunk.
- 1-D (and N-D) array attributes. `AttrBuilder::shape` now records the
  attribute dimensions instead of discarding them, accepting either `()`
  (scalar) or an array/slice/`Vec` of dimension sizes via the new
  `AttrShape` trait (re-exported at the crate root). `H5Attribute::write_array`
  writes the values (length must equal the product of the shape), and
  `AttributeMessage::array_numeric` builds the underlying simple-dataspace
  attribute. The scalar writers (`write_scalar`, `write_numeric`) are
  unchanged. Verified against h5py: a written `int32` array attribute reads
  back with the correct shape, dtype, and values.
- `H5File::dataset_writer(name)` — reopen an existing dataset by name in
  write mode (the write-mode counterpart of `dataset()`), reconstructing the
  same handle `new_dataset().create()` returns so attributes can be attached
  or chunks appended without keeping the original handle. Returns
  `Hdf5Error::NotFound` for an unknown name.
- `SwmrFileWriter::set_dataset_attr_array(ds_index, name, dims, values)` —
  set a numeric array attribute on a dataset (the SWMR counterpart of
  `H5Attribute::write_array`). As with the other SWMR dataset attributes, it
  must be called before `start_swmr`; resolve a dataset path to its index via
  `dataset_index(name)`.

## 0.2.21

### Fixed

- The bitshuffle filter (32008, including the LZ4 "BSLZ4" mode) is now
  byte-for-byte compatible with the canonical bitshuffle HDF5 filter
  (kiyo-masui/bitshuffle), so files written by this crate are readable by
  h5py / libhdf5 and vice versa. Two divergences were corrected:
  - **Bit order.** The bit transpose used an MSB-first convention; the
    canonical filter is LSB-first in both dimensions. Files written before
    this fix were unreadable by h5py/libhdf5, and canonical files could not
    be read back by this crate.
  - **Block framing.** The trailing elements of a chunk are now split into a
    final transposed block rounded down to a multiple of 8 elements plus a
    raw `n_elems % 8` leftover, matching `bshuf_blocked_wrap_fun`. The
    previous code copied the entire `n_elems % block_size` tail verbatim, so
    any chunk whose element count was not a multiple of the block size (the
    common case) was framed incompatibly. The non-canonical per-block
    "store uncompressed" fallback was removed (every block is LZ4; only the
    `n_elems % 8` leftover is raw), and no-compression decoding now honors
    the block size carried in `cd_values[3]` instead of always recomputing
    the default.

  Validated byte-for-byte against the upstream C reference and end-to-end
  with h5py + hdf5plugin in both directions.

### Added

- `FilterPipeline::bshuf(element_size)` and
  `FilterPipeline::bshuf_lz4(element_size)` — construct a bitshuffle filter
  pipeline (bit transpose only, or bit transpose + LZ4), mirroring the
  existing `lz4()` / `zstd()` constructors.

## 0.2.20

### Added

- `H5Attribute::datatype()` — return the parsed `DatatypeMessage` (class,
  signedness, byte order, bit precision) of a read-mode attribute, mirroring
  `H5Dataset::datatype()` from 0.2.18. A generic attribute→metadata mapper can
  now recover the exact stored type instead of guessing from the byte width
  (which cannot tell `u8` from `i8`, or `i32` from `f32`). Errors for a
  write-mode handle, which carries no decoded attribute message.

## 0.2.19

### Added

- `H5Dataset::write_chunk_raw(chunk_idx, data, filter_mask)` — the HDF5
  "direct chunk write" (`H5Dwrite_chunk` / `H5DOwrite_chunk`): store an
  already-filtered chunk verbatim without re-running the dataset's filter
  pipeline, recording a per-chunk `filter_mask`. Bit *i* set means filter
  *i* was not applied to this chunk and must be skipped on read. Unblocks
  handing already-compressed frames (e.g. from a codec plugin) straight to
  disk. Supported for extensible-array (one unlimited dimension) and
  fixed-array (all dimensions bounded) indexes; rejected for unfiltered and
  v2-B-tree datasets, which have no slot for a stored size or mask.
- `filter::reverse_filters_masked(pipeline, data, filter_mask)` and
  `DataLayoutMessage`'s new `SingleChunkFilter` — public format-layer
  building blocks for per-chunk masking.

### Fixed

- The reader now honors the per-chunk `filter_mask` on every chunked index
  path — extensible array, fixed array, version-1 and version-2 B-trees,
  and the single-chunk index — so a chunk written with a filter skipped
  round-trips through this crate's own reader, not only libhdf5/h5py. A
  single-chunk filtered layout's inline on-disk size and mask are now
  decoded (previously discarded), so such a chunk is read at its exact
  stored size instead of an over-read-and-inflate guess.
- A filtered chunk whose stored size does not fit the chunk-index size
  field now errors (matching libhdf5's `H5D_CHUNK_ENCODE_SIZE_CHECK`)
  instead of silently truncating the recorded size.

## 0.2.18

### Added

- `H5Dataset::datatype()` — return the element type a dataset was
  written with, as the parsed `DatatypeMessage` (class, signedness,
  byte order, and bit precision), in read mode. Callers that must
  reconstruct the exact stored type — for example to map it to a NumPy
  or Arrow dtype — no longer have to infer it from `element_size`,
  which cannot tell `u8` from `i8` (both 1 byte) or `i32` from `f32`
  (both 4 bytes).
- `DatatypeMessage` and `ByteOrder` are now re-exported at the crate
  root, alongside the existing `FilterPipeline` re-export.

## 0.2.17

### Added

- `SwmrFileWriter::create_group`, `set_group_attr_string`, and
  `set_group_attr_numeric` — build a nested group layout (e.g. the
  NeXus `/entry` → `/entry/data` tree) and tag groups, or the root
  group, with attributes such as `NX_class`. A group created before
  `start_swmr` is visible to readers for the whole streaming window;
  one created after is committed at `close`.
- `SwmrFileWriter::write_dataset` and `write_string_dataset` — write
  fixed-shape, scalar (`dims = &[]`), and variable-length-string
  datasets for the metadata that surrounds an image stream.
- `SwmrFileWriter::set_dataset_attr_string`, `set_dataset_attr_numeric`,
  `set_dataset_fill_value`, and `assign_dataset_to_group` — dataset
  attributes (`units`, `signal`, …), streaming fill values, and
  placement of a dataset inside a group.
- `SwmrFileWriter::open_append` / `open_append_with_locking` and
  `dataset_index` — reopen a cleanly-closed SWMR file and resume
  streaming into its existing datasets. Appending to a multi-frame-chunk
  dataset (`chunk[0] > 1`) after reopen is rejected with a clear error,
  because its final partial band was zero-padded at the original close.
- `SwmrFileReader::read_slice` and `read_slice_raw` — hyperslab reads.
  For a streaming dataset only the chunks the slice overlaps are read,
  so a live viewer can fetch the latest frame without re-reading the
  whole stream.
- `SwmrFileReader::read_vlen_strings`, `dataset_element_size`,
  `group_paths`, `has_group`, `dataset_attr_names`,
  `dataset_attr_string`, `group_attr_names`, and `group_attr_string` —
  inspect groups, datasets, and string attributes through a SWMR reader.

## 0.2.16

### Added

- `SwmrFileWriter::create_hard_link(parent_group_path, link_name,
  target_path)` — create a hard link in a SWMR file through the public
  API. A link created **before** `start_swmr` is committed by
  `start_swmr` and is visible to SWMR readers for the whole streaming
  window; a link created **after** `start_swmr` is committed by `close`
  and is not visible during the live SWMR window.

### Fixed

- Closing a SWMR file now commits structural changes made after
  `start_swmr` (such as a hard link) via a full re-finalize of all
  object headers. Previously the SWMR close path only rewrote dataset
  headers in place: creating a hard link after `start_swmr` grew its
  target's object header past the in-place slot, so `close` failed with
  `dataset header grew ... cannot rewrite in place` and left the file
  marked SWMR-dirty (the clean-close superblock was never written).

## 0.2.15

### Added

- `H5Dataset::set_extent(&[dims])` — set the logical extent of a chunked
  dataset, growing **or shrinking** any dimension. Unlike `extend`
  (grow-only), this can reduce a dimension — for example to correct an
  over-extended frame count after a partial multi-frame chunk. Shrinking
  changes the logical dataspace only: data in chunks beyond the new
  extent stays in the file but is no longer visible on read, as with
  libhdf5's `H5Dset_extent`.
- `SwmrFileWriter::create_streaming_dataset_chunked` and
  `create_streaming_dataset_chunked_compressed` — streaming datasets
  with full control over the chunk shape, including the frame axis.
  `chunk[0]` sets the number of frames per chunk (the NDFileHDF5
  `nFramesChunks` control); `chunk[1..]` sets the per-frame tile shape
  (`nRowChunks` / `nColChunks`). `append_frame` buffers whole frames
  until a chunk band fills and writes the final partial band
  zero-padded at `close`; the dataset's logical frame count always
  equals the exact number of frames appended, so a partial last chunk
  never over-extends it.

## 0.2.14

### Added

- `H5Group::link(link_name, target_path)` — create a hard link: an
  additional name for an existing dataset or group. No data is
  copied; the link and its target share one object header, and an
  Object Reference Count message records the shared count, exactly
  as h5py / libhdf5 hard links do. This is the NeXus-style way to
  expose a dataset at a second canonical location (such as
  `/entry/data/data`) without duplicating it.
- `SwmrFileWriter::create_streaming_dataset_tiled` and
  `create_streaming_dataset_tiled_compressed` — streaming datasets
  whose frames are split into fixed-size chunk tiles (an on-disk
  chunk shape of `[1, frame_chunk...]`), the equivalent of an
  area-detector writer's `nRowChunks` / `nColChunks` controls.
  `append_frame` accepts a whole frame and splits it into tiles
  automatically, zero-padding partial edge tiles. The previous
  streaming API always stored one chunk per frame.

### Fixed

- Gated six `deflate`-dependent tests behind the `deflate` feature
  so `--no-default-features` builds and test runs pass.
- Resolved two clippy lints surfaced by newer Rust toolchains:
  `collapsible_match` in the data-layout decoder and
  `manual_checked_ops` in the v1 B-tree chunk reader.

## 0.2.13

### Added

- Read chunked datasets stored under every libhdf5 chunk index:
  Extensible Array (including paged data blocks), Fixed Array
  (including paged and filtered data blocks), version-1 B-tree
  (version-3 data layout), and version-2 B-tree of any depth
  (including filtered records).
- Read dense group links stored in a fractal heap, with
  direct-block checksum verification.
- SZIP / AEC filter: an in-crate codec that is byte-compatible
  with libaec / libhdf5 for both compression and decompression.
- N-bit and Scale-offset filters, with element-exact reads and
  post-filter datatype conversion for chunked datasets.
- Decode version-1 (as well as version-2) filter pipeline
  messages.
- Fill-value API: `set_dataset_fill_value`, with the version-3
  on-disk fill-value message layout. Unwritten and unallocated
  regions read back as the declared fill value.
- Group attributes and a group/root attribute API; read group
  and root attributes from legacy (version-0/1 superblock)
  files, including variable-length string attributes.
- Sub-frame chunking (chunks smaller than one frame).
- Compressed SWMR streaming datasets.
- Route multi-unlimited-dimension datasets to the version-2
  B-tree chunk index; route fixed-shape chunked datasets to the
  Fixed Array index; write filtered Fixed Array chunk indexes.
- Enumerate groups from link records rather than dataset path
  prefixes, so attribute-only and subgroup-only groups are
  discovered.

### Fixed

- Fletcher-32 filter trailer endianness (`UINT32ENCODE` is
  little-endian).
- Extensible Array, Fixed Array, and version-2 B-tree on-disk
  byte layouts now match libhdf5; paged Extensible Array
  page-init bitmap indexing corrected.
- Version-3 fill-value message corrected to the real on-disk
  layout.
- Global-heap index exhaustion handled.
- Group discovery is cycle-safe and tolerant of stale links;
  `open_append` rejects unsupported version-0/1 superblocks
  with a clear error.

### Hardening

- Unified the little-endian integer/address decoders behind
  clamped helpers (`src/format/bytes.rs`) so a short or
  malformed buffer cannot panic.
- Bounded every recursive parser against corrupt or adversarial
  input: v1 B-tree group traversal, group-link recursion,
  datatype nesting, and fractal-heap indirect-block nesting all
  carry depth and/or visited-set guards.
- Dataset and chunk byte-length computation uses saturating
  arithmetic; buffers sized from untrusted file fields are
  allocated with `try_reserve` so a crafted file yields a clean
  error instead of aborting the process.
- Hardened datatype, global-heap, and link-message parsing,
  chunk-index readers, Extensible/Fixed Array and v2 B-tree
  geometry, the Fixed Array writer, and the N-bit decoder
  against panics on malformed input.
- Verified against h5py 3.16 / libhdf5 2.0.0.

## 0.2.12

### Reliability

- `try_acquire` now retries briefly (~100 ms total: 10 attempts × 10 ms)
  when `try_lock_*` returns `WouldBlock`. macOS in particular has been
  observed to surface a stale lock for a short window after the
  previous holder's `close(2)`; a brief retry distinguishes that
  release-pending race from a real long-lived conflict without
  meaningfully slowing the real-conflict path.

### Tests

- Centralized `unique_test_path` helper at `src/file.rs` module scope
  (used by `mod tests`, `mod integration_tests`, `mod h5py_compat_tests`).
  Equivalent helpers added to `src/io/reader.rs::tests` and
  `src/io/writer.rs::tests::swmr_writer_append_frames`. All
  unit/integration test paths now embed PID + atomic counter, so
  concurrent cargo invocations and kernel-side flock races cannot
  collide. Fixes intermittent CI failures of
  `dataset::tests::type_mismatch_element_size` and
  `file::integration_tests::append_mode`.

## 0.2.11

### Tests

- `dataset::tests` and `file::tests` `temp_path` helpers now produce
  per-call unique paths (PID + atomic counter). Fixes intermittent
  CI flakiness on macOS where a previous holder's `flock` release
  was not yet visible when the next opener tried to acquire its
  shared lock — surfaced by `dataset::tests::write_slice_2d`
  intermittently failing with
  `WouldBlock: unable to lock file: another process holds a
  conflicting lock`.

## 0.2.10

### Documentation

- Document Windows lock semantics: `LockFileEx` is mandatory, so
  `FileLocking::Disabled` and `FileLocking::BestEffort` only control
  whether *we* try to acquire a lock — they cannot bypass an
  exclusive lock another handle already holds (the HDF5 C library
  has the same limitation on Windows).

### Tests

- Two integration tests rely on advisory-lock semantics that don't
  exist on Windows. Gated with `#[cfg(unix)]`:
  `best_effort_does_not_error_on_conflict`,
  `options_locking_disabled_bypasses_real_lock` (split out from
  `options_locking_overrides_env`). The `Enabled`-policy half of
  the original test runs cross-platform as
  `options_locking_overrides_env_enabled_blocks`.

## 0.2.9

### Bug Fixes

- Windows: `SwmrFileWriter::start_swmr` no longer attempts to downgrade
  the writer's exclusive lock to shared. Windows' `LockFileEx` is a
  mandatory range lock, and a same-handle unlock-then-shared-relock
  left subsequent `WriteFile` calls failing with
  `ERROR_LOCK_VIOLATION` (33). The writer now releases its lock
  entirely when SWMR mode starts, matching the HDF5 C library — which
  also relies on the SWMR file-format sentinel rather than OS locks
  during streaming. Trade-off: a second writer attaching to a
  streaming SWMR file is no longer blocked by an OS lock; the SWMR
  protocol's single-writer guarantee is the caller's responsibility.

### Internal

- CI: `cargo fmt --all -- --check` now passes (0.2.8 introduced
  unformatted lines).

## 0.2.8

### Added

- OS-level advisory file locking, mirroring the HDF5 C library:
  - Read opens take a shared lock; write opens (`create` / `open_rw`)
    take an exclusive lock.
  - `SwmrFileWriter::start_swmr` downgrades the exclusive lock to shared
    so concurrent `SwmrFileReader`s can attach while still blocking
    other writers.
  - Honors the `HDF5_USE_FILE_LOCKING` environment variable
    (`TRUE` / `FALSE` / `BEST_EFFORT`).
  - New `H5File::options()` builder with `.locking()`, `.no_locking()`,
    and `.best_effort_locking()` for explicit per-open control.
  - `SwmrFileWriter::create_with_locking` and
    `SwmrFileReader::open_with_locking` for explicit SWMR control.
  - Cross-platform: Unix (`flock` / `fcntl`) and Windows (`LockFileEx`)
    via `std::fs::File::lock` (Rust 1.89+).
- `FileLocking` and `LockMode` types re-exported at the crate root.

### Changed

- MSRV raised to 1.89 (uses stable `File::lock` / `File::try_lock` /
  `File::unlock`).

### Internal correctness

- `H5File::create` opens the file without `O_TRUNC`, acquires the
  exclusive lock, and only then calls `set_len(0)`. A pre-release
  review caught that the previous order would destroy an existing
  file's contents when the lock attempt lost a race, even though
  `create()` returned an error.
- `MmapFileHandle` now retains the underlying `File` so its shared
  lock persists for the lifetime of the mmap.

## 0.2.7

### Added

- `create_appendable_vlen_dataset()` + `append_vlen_strings()` for
  incremental vlen string writes with chunked storage and optional
  compression. Each append creates a new GCOL; partial chunks are
  buffered automatically.
- `delete_dataset(name)` and `delete_group(name)` for soft-deleting
  datasets and groups (excluded from file on close, space not reclaimed).
- `open_rw` now reconstructs group hierarchy from existing dataset paths,
  enabling `delete_group` → `create_group` → write workflows.

## 0.2.6

### Performance

- Fix O(n²) vlen string read performance. Reading 24k+ strings previously
  took ~50s due to cloning the entire GlobalHeapCollection per element and
  using linear search for object lookup. Now uses cached reference with
  HashMap index for O(1) access — same workload completes in <1s.

### Bug Fixes

- Harden chunked reader against corrupt/truncated files:
  - Validate chunk addresses and sizes against file bounds before reading.
  - Skip chunks where decompression fails instead of using raw compressed
    bytes as data.
  - Validate GCOL signature and collection_size before reading global heap.
  - Add 64MB sanity limit on LZ4 decompressed size to prevent OOM.

## 0.2.5

### Bug Fixes

- Fix `open_rw` file corruption when modifying attributes without changing
  datasets. Three issues corrected:
  - Unmodified dataset links pointed to address 0 instead of preserving
    the original object header address.
  - `flush_dataset` was called on all chunked datasets including unmodified
    ones, overwriting valid EA index structures with incomplete in-memory
    copies.
  - Root group attributes were lost because `open_append` did not load
    existing attributes from the file.
- `set_attr_string` now replaces existing attributes with the same name
  instead of creating duplicates.

## 0.2.4

### Added

- Add `write_vlen_strings_compressed()` API for writing chunked, compressed
  variable-length string datasets. Accepts a `FilterPipeline` parameter
  supporting deflate, zstd, or any custom filter combination.
- Re-export `FilterPipeline` from crate root for ergonomic usage.

### Bug Fixes

- Remove 64KB hard limit on global heap collection reads for vlen strings.
  Previously, collections larger than 64KB were truncated, causing decode
  failures on files with many or large variable-length strings. Now reads
  the actual collection size from the GCOL header.

## 0.2.3

### Added

- Add `H5Dataset::append` for incrementally appending data along the first
  dimension of chunked datasets. Supports arbitrary `chunk_dims[0]` with
  internal buffering of partial chunks (flushed automatically on close).

## 0.2.2

### Bug Fixes

- Fix vlen string h5py/HDF5 C library incompatibility. Three issues corrected:
  - Vlen references were missing the 4-byte `sequence_length` prefix
    (wrote `addr+index` instead of `seq_len+addr+index`).
  - Global heap collection size was below the HDF5 minimum of 4096 bytes
    (`H5HG_MINALLOC`), causing "global heap size is too small" errors.
  - Free-space marker size was miscalculated (off by 16 bytes).
- Files written by rust-hdf5 are now fully readable by h5py and h5dump.

## 0.2.1

### Bug Fixes

- Fix `write_vlen_strings` not assigning datasets to their parent group when the
  name contains a path separator (e.g., `"nodes/id"`). Previously, such datasets
  were incorrectly linked at the root level instead of inside the target group.

### Added

- Add `H5Group::write_vlen_strings` method for writing variable-length string
  datasets directly within a group.

## 0.2.0

- Add Blosc sub-codec support (BloscLZ, LZ4HC, Snappy, Zlib, Zstd)
- Merge workspace into single `rust-hdf5` crate for crates.io publishing
- Add Zstandard (zstd) filter support via pure Rust
- Add pure Rust SZIP (AEC) compress/decompress
- Add custom filter pipeline support to DatasetBuilder

## 0.1.0

- Initial release
