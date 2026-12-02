#!/usr/bin/env python3
"""Generate the fixture of `tests/vlen_fill_time.rs`: the fill time libhdf5
1.14.6 and 2.0 give a dataset whose type holds a variable-length type at any
depth (`H5T_detect_class(type, H5T_VLEN, false)` in H5D__update_oh_info).

  vlen_fill_time.h5 : contiguous [2], no fill value, no fill time set:
      "vstr"  vlen str
      "cmpd"  compound {int32 a, vlen str s}
      "arr"   array [2] of vlen str
      "i4"    int32
  The default IFSET becomes ALLOC for every one but "i4".

  H5Pset_fill_time(NEVER) is refused at H5Dcreate ("Dataset doesn't support
  VL datatype when fill value is not defined") for each of those types, with
  a NULL or a simple [2] dataspace alike; the script checks that too.

Regenerate with:  python3 gen_vlen_fill_time.py  (from this dir)
"""
import h5py

NAME = "vlen_fill_time.h5"
VSTR = h5py.h5t.py_create(h5py.string_dtype(), logical=True)
VBYTES = h5py.h5t.vlen_create(h5py.h5t.STD_U8LE)


def compound():
    t = h5py.h5t.create(h5py.h5t.COMPOUND, 4 + VSTR.get_size())
    t.insert(b"a", 0, h5py.h5t.STD_I32LE)
    t.insert(b"s", 4, VSTR)
    return t


TYPES = [
    ("vstr", VSTR),
    ("cmpd", compound()),
    ("arr", h5py.h5t.array_create(VSTR, (2,))),
    ("i4", h5py.h5t.STD_I32LE),
]


def create(f, name, dtype, space, never=False):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if never:
        p.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    h5py.h5d.create(f.id, name.encode(), dtype, space, dcpl=p)


with h5py.File(NAME, "w") as f:
    for name, dtype in TYPES:
        create(f, name, dtype, h5py.h5s.create_simple((2,)))
    for name, dtype in TYPES[:3] + [("vbytes", VBYTES)]:
        for space in (h5py.h5s.create(h5py.h5s.NULL), h5py.h5s.create_simple((2,))):
            try:
                create(f, "never", dtype, space, never=True)
            except Exception as e:
                assert "doesn't support VL datatype" in str(e), (name, e)
            else:
                raise SystemExit(f"{name}: NEVER was taken")
    assert "never" not in f

with h5py.File(NAME, "r") as f:
    for name, _ in TYPES:
        want = h5py.h5d.FILL_TIME_IFSET if name == "i4" else h5py.h5d.FILL_TIME_ALLOC
        got = f[name].id.get_create_plist().get_fill_time()
        assert got == want, (name, got)
