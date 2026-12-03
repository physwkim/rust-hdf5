#!/usr/bin/env python3
"""Generate the fixture of `tests/virtual_min_dims_open.rs`: virtual
datasets whose stored extent is patched below what their mappings' bounded
dimensions reach. `H5D__virtual_init` refuses to open one
(H5Dvirtual.c:2722-2726 at eeba6ab8); `H5D_virtual_update_min_dims` leaves
a mapping's unlimited dimension out of that minimum (:363-374).

  virtual_min_dims_open.h5 : libver earliest (version 1 object headers, so
      the patched dataspace carries no checksum), made by libhdf5 1.14.6.
      "src"       int32 (13,) = 0..12
      "src2"      int32 (7, 11) of max (unlimited, 11), chunks (1, 11),
                  row r = 100 r + 0..10
      "bounded"   int32 (13,) of max (17,) mapping all of "src" onto
                  [0, 13), stored extent patched to (12,): both versions
                  refuse to open it
      "cols"      int32 (8, 11) of max (unlimited, 11) mapping every row of
                  "src2" onto columns [0, 11), rows unlimited, stored extent
                  patched to (8, 10): both versions refuse to open it
      "rows"      the same mapping created at (0, 11): both versions open it
                  and resolve (7, 11), the rows of "src2"
      "grp/held"  as "bounded", of max (19,), patched to (12,)
      "outer"     int32 (13,) mapping all of "bounded": 1.14.6 reads its
                  source as missing, -1 throughout (H5Dvirtual.c:900-910
                  at hdf5_1.14.6); 2.0.0 fails the read with the same error
  Deleting "bounded" or "grp" and hard-linking "alias" to "cols" open none
  of them, and both versions do all three in a read-write session.

Regenerate with:  python3 gen_virtual_min_dims_open.py  (from this dir),
under libhdf5 1.14.6.
Requires h5py (libhdf5), numpy.
"""
import h5py
import numpy as np

NAME = "virtual_min_dims_open.h5"
U = h5py.h5s.UNLIMITED


def q(*values):
    return b"".join(int(v).to_bytes(8, "little") for v in values)


def rows_of_src2(f, name, dims):
    v = h5py.h5s.create_simple(dims, (U, 11))
    v.select_hyperslab((0, 0), (U, 1), (1, 1), (1, 11))
    s = h5py.h5s.create_simple((7, 11), (U, 11))
    s.select_hyperslab((0, 0), (U, 1), (1, 1), (1, 11))
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(-1, dtype="<i4"))
    dcpl.set_virtual(v, b".", b"src2", s)
    h5py.h5d.create(f.id, name, h5py.h5t.STD_I32LE,
                    h5py.h5s.create_simple(dims, (U, 11)), dcpl=dcpl)


with h5py.File(NAME, "w", libver="earliest") as f:
    f.create_dataset("src", data=np.arange(13, dtype="<i4"))
    f.create_dataset(
        "src2",
        data=(100 * np.arange(7)[:, None] + np.arange(11)).astype("<i4"),
        maxshape=(None, 11),
        chunks=(1, 11),
    )
    lay = h5py.VirtualLayout(shape=(13,), maxshape=(17,), dtype="<i4")
    lay[0:13] = h5py.VirtualSource(".", "src", shape=(13,))
    f.create_virtual_dataset("bounded", lay, fillvalue=-1)
    lay = h5py.VirtualLayout(shape=(13,), maxshape=(19,), dtype="<i4")
    lay[0:13] = h5py.VirtualSource(".", "src", shape=(13,))
    f.create_group("grp").create_virtual_dataset("held", lay, fillvalue=-1)
    lay = h5py.VirtualLayout(shape=(13,), dtype="<i4")
    lay[0:13] = h5py.VirtualSource(".", "bounded", shape=(13,))
    f.create_virtual_dataset("outer", lay, fillvalue=-1)
    rows_of_src2(f, b"cols", (8, 11))
    rows_of_src2(f, b"rows", (0, 11))

b = bytearray(open(NAME, "rb").read())
for old, new in [
    (q(13, 17), q(12, 17)),
    (q(13, 19), q(12, 19)),
    (q(8, 11, U, 11), q(8, 10, U, 11)),
]:
    at = [i for i in range(len(b) - len(old) + 1) if b[i:i + len(old)] == old]
    assert len(at) == 1, (old, at)
    b[at[0]:at[0] + len(new)] = new
open(NAME, "wb").write(b)

with h5py.File(NAME, "r") as f:
    for name in ("bounded", "cols", "grp/held"):
        try:
            f[name]
            raise SystemExit(f"{name} opened")
        except KeyError as e:
            assert "not large enough" in str(e), e
            print(h5py.version.hdf5_version, name, "refused:", e)
    print(h5py.version.hdf5_version, "rows", f["rows"].shape, f["rows"][()][:, :2].tolist())
    try:
        print(h5py.version.hdf5_version, "outer", f["outer"][()].tolist())
    except OSError as e:
        print(h5py.version.hdf5_version, "outer read refused:", e)
