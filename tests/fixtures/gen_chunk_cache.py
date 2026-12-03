"""libhdf5's raw-data chunk cache, seen from the file (tests/chunk_cache.rs).

`chunk_cache.h5`: datasets of 4x8 i32 in 4x4 chunks A=(0,0) and B=(0,4),
each sequence twice, as a fixed array (`*fa`) and as an extensible array
(`*ea`). The close flushes the cache in list order, so the order the chunks
are placed in is the order the cache keeps them in (H5D__chunk_lock):

- `fa`, `ea`: A in part, B in part, A in part. The second write to A moves
  it one place toward the tail, so B is placed below A.
- `whole_fa`, `whole_ea`: A in part, then B whole. B enters the cache as A
  did, with nothing read (the `relax` flag), so A is placed below B.
- `read_fa`, `read_ea`: A in part, B in part, then a read of A, which moves
  it as a write would, so B is placed below A.

Then the mandatory-filter case, checked here and not kept: a partial write
whose chunk the filter cannot encode succeeds, the flush fails, and the
entry stays dirty until a later write lets it encode.

Run with each pinned h5py: both must agree; the kept file is the 2.0 one.
"""

import sys

import h5py
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/chunk_cache.h5"

def again(d):
    d[1:2, 0:4] = 3


def whole(d):
    d[0:4, 4:8] = 2


def read(d):
    d[1:2, 0:4]


with h5py.File(out, "w", libver="latest") as f:
    for prefix, then in [("", again), ("whole_", whole), ("read_", read)]:
        for index, kw in [("fa", {}), ("ea", {"maxshape": (None, 8)})]:
            d = f.create_dataset(prefix + index, (4, 8), "<i4", chunks=(4, 4), **kw)
            d[0:1, 0:4] = 1
            if then is not whole:
                d[0:1, 4:8] = 2
            then(d)

with h5py.File(out, "r") as f:
    for name in sorted(f):
        d = f[name]
        at = {d.id.get_chunk_info(i).chunk_offset: d.id.get_chunk_info(i).byte_offset
              for i in range(d.id.get_num_chunks())}
        b_below_a = not name.startswith("whole_")
        assert (at[(0, 4)] < at[(0, 0)]) == b_below_a, (h5py.version.hdf5_version, name, at)

scratch = out + ".lzf.h5"
f = h5py.File(scratch, "w")
dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
dcpl.set_chunk((4, 64))
dcpl.set_filter(h5py.h5z.FILTER_LZF, h5py.h5z.FLAG_MANDATORY, (0, 0, 0))
space = h5py.h5s.create_simple((8, 64))
d = h5py.Dataset(h5py.h5d.create(f.id, b"z", h5py.h5t.STD_U8LE, space, dcpl=dcpl))
d[0:4, 0:63] = np.random.default_rng(1).integers(0, 256, (4, 63), dtype="u1")
try:
    f.flush()
    raise AssertionError("the flush encoded an incompressible chunk")
except RuntimeError as e:
    assert "filter returned failure" in str(e), e
d[0:4, :] = 0
f.flush()
f.close()
with h5py.File(scratch, "r") as f:
    assert f["z"].id.get_num_chunks() == 1
    assert not f["z"][...].any()

import os

os.remove(scratch)
print(h5py.version.hdf5_version, "ok")
