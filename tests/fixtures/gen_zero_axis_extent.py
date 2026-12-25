#!/usr/bin/env python3
"""Generate the fixtures of `tests/zero_axis_extent.rs`: int32 datasets whose
extent has one zero-length axis while the product of the others passes u64.
libhdf5 1.14.6 and 2.0 create and read every one of them as holding no
elements.

  zero_axis_extent.h5        : "first" (0, 2**32, 2**32), "mid" (2**32, 0, 2**32)
                               and "last" (2**32, 2**32, 0), contiguous;
                               "chunked_first" (0, 2**32, 2**32), unlimited in
                               every dimension, in chunks of (1, 1, 1).
  zero_axis_extent_latest.h5 : libver latest, (2**32, 2**32, 0) in chunks of
                               (1, 1, 1): "implicit", early allocation (no
                               storage is allocated for an extent with no
                               elements); "fa", the fixed-array index.
  zero_axis_extent_early.h5  : libver latest, "early" (0,) of at most (8,) in
                               chunks of (4,), early allocation: an implicit
                               grid of two chunks with no address.

Regenerate with:  python3 gen_zero_axis_extent.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py

G = 2**32

with h5py.File("zero_axis_extent.h5", "w") as f:
    f.create_dataset("first", shape=(0, G, G), dtype="<i4")
    f.create_dataset("mid", shape=(G, 0, G), dtype="<i4")
    f.create_dataset("last", shape=(G, G, 0), dtype="<i4")
    f.create_dataset("chunked_first", shape=(0, G, G), maxshape=(None,) * 3,
                     chunks=(1, 1, 1), dtype="<i4")

with h5py.File("zero_axis_extent_latest.h5", "w", libver="latest") as f:
    for name, alloc_time in (("implicit", h5py.h5d.ALLOC_TIME_EARLY),
                             ("fa", h5py.h5d.ALLOC_TIME_INCR)):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((1, 1, 1))
        dcpl.set_alloc_time(alloc_time)
        h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE,
                        h5py.h5s.create_simple((G, G, 0)), dcpl=dcpl)

with h5py.File("zero_axis_extent_early.h5", "w", libver="latest") as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk((4,))
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    h5py.h5d.create(f.id, b"early", h5py.h5t.STD_I32LE,
                    h5py.h5s.create_simple((0,), (8,)), dcpl=dcpl)
