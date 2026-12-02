#!/usr/bin/env python3
"""Generate the fixture of `tests/filter_set_local.rs`: the filter parameters
libhdf5 1.14.6 and 2.0 fill in at H5Dcreate (`H5Z_set_local`) for shuffle,
nbit, scaleoffset and szip, over several datatypes and chunk shapes.

  filter_set_local.h5 : one chunked dataset per case of CASES, each written
  with data() unless UNWRITTEN, one element being the fill value where the
  case sets one. Its stored filter pipeline message is what the
  set_local callbacks made of what H5Pset_shuffle / H5Pset_nbit /
  H5Pset_scaleoffset / H5Pset_szip appended.

REFUSED lists the datasets whose set_local refuses the type or the chunk,
so H5Dcreate fails; the script checks each is refused.

Regenerate with:  python3 gen_filter_set_local.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "filter_set_local.h5"
T = h5py.h5t
VSTR = T.py_create(h5py.string_dtype(), logical=True)
VSEQ = T.vlen_create(T.STD_U8LE)
NN = 32  # H5_SZIP_NN_OPTION_MASK


def bits(base, precision, offset):
    t = base.copy()
    t.set_precision(precision)
    t.set_offset(offset)
    return t


def compound(size, members):
    t = T.create(T.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def enum16():
    t = T.enum_create(T.STD_I16LE)
    t.enum_insert(b"A", 0)
    t.enum_insert(b"B", 1)
    return t


def fixed_string(n):
    t = T.C_S1.copy()
    t.set_size(n)
    return t


def int3():
    t = T.STD_I32LE.copy()
    t.set_size(3)
    return t


SHUFFLE = [("shuffle",)]
NBIT = [("nbit",)]


def so(kind, factor):
    return [("scaleoffset", kind, factor)]


def sz(ppb):
    return [("szip", NN, ppb)]


# name, file type, chunk, filters, fill value (or None)
CASES = [
    ("sh_u1", T.STD_U8LE, (8,), SHUFFLE, None),
    ("sh_i4be_deflate", T.STD_I32BE, (8,), SHUFFLE + [("deflate", 6)], None),
    ("sh_cmpd", compound(10, [("a", 0, T.STD_I16LE), ("b", 2, T.IEEE_F64LE)]), (4,), SHUFFLE, None),
    ("sh_arr", T.array_create(T.STD_U16LE, (3,)), (4,), SHUFFLE, None),
    ("sh_str", fixed_string(5), (4,), SHUFFLE, None),
    ("sh_twice", T.STD_I16LE, (8,), SHUFFLE + SHUFFLE, None),
    ("nb_i4", T.STD_I32LE, (8,), NBIT, None),
    ("nb_u12be", bits(T.STD_U16BE, 12, 2), (6,), NBIT, None),
    ("nb_f4", T.IEEE_F32LE, (8,), NBIT, None),
    ("nb_cmpd", compound(15, [
        ("a", 0, bits(T.STD_I16LE, 10, 0)),
        ("b", 2, T.IEEE_F64LE),
        ("c", 10, fixed_string(3)),
        ("d", 13, T.array_create(T.STD_U8LE, (2,))),
    ]), (4,), NBIT, None),
    ("nb_arr", T.array_create(bits(T.STD_I32BE, 20, 4), (3,)), (4,), NBIT, None),
    ("nb_enum", enum16(), (4,), NBIT, None),
    ("nb_str", fixed_string(4), (4,), NBIT, None),
    ("nb_cmpd_vlen", compound(4 + 16 + 16, [
        ("a", 0, T.STD_I32LE), ("s", 4, VSTR), ("v", 20, VSEQ),
    ]), (4,), NBIT, None),
    ("nb_shuffle", bits(T.STD_U16LE, 9, 0), (8,), NBIT + SHUFFLE, None),
    ("so_i4", T.STD_I32LE, (8,), so(2, 0), None),
    ("so_u2be", T.STD_U16BE, (8,), so(2, 4), None),
    ("so_f4", T.IEEE_F32LE, (8,), so(0, 3), None),
    ("so_f8be", T.IEEE_F64BE, (4,), so(0, 2), None),
    ("so_i8_fill", T.STD_I64LE, (8,), so(2, 0), -5),
    ("so_u1_fill", T.STD_U8LE, (8,), so(2, 0), 200),
    ("so_f8_fill", T.IEEE_F64LE, (4,), so(0, 2), 1.5),
    ("so_i2be_fill", T.STD_I16BE, (4,), so(2, 0), -300),
    ("so_f4be_fill", T.IEEE_F32BE, (4,), so(0, 1), 2.25),
    ("sz_i2", T.STD_I16LE, (100,), sz(8), None),
    ("sz_f4be", T.IEEE_F32BE, (10, 50), sz(32), None),
    ("sz_i4_narrow", T.STD_I32LE, (8, 4), sz(8), None),
    ("sz_f8_long", T.IEEE_F64LE, (5000,), sz(32), None),
    ("sz_u12", bits(T.STD_U16LE, 12, 0), (64,), sz(16), None),
    ("sz_u12_off", bits(T.STD_U16LE, 12, 2), (64,), sz(16), None),
    ("sz_i3", int3(), (32,), sz(8), None),
    ("sz_arr", T.array_create(T.STD_I32LE, (2,)), (16,), sz(8), None),
]

REFUSED = [
    ("nb_arr_vseq", T.array_create(VSEQ, (2,)), (4,), NBIT, None),
    ("so_cmpd", compound(10, [("a", 0, T.STD_I16LE), ("b", 2, T.IEEE_F64LE)]), (4,), so(2, 0), None),
    ("so_i3", int3(), (4,), so(2, 0), None),
    ("so_f2", T.IEEE_F16LE, (4,), so(0, 2), None),
    ("sz_u1_short", T.STD_U8LE, (4,), sz(8), None),
    ("sz_cmpd", compound(10, [("a", 0, T.STD_I16LE), ("b", 2, T.IEEE_F64LE)]), (4,), sz(8), None),
]


def dcpl(chunk, filters, fill, dtype):
    p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    p.set_chunk(chunk)
    for f in filters:
        if f[0] == "shuffle":
            p.set_shuffle()
        elif f[0] == "deflate":
            p.set_deflate(f[1])
        elif f[0] == "nbit":
            # What H5Pset_nbit appends (H5Pdcpl.c:3001); h5py has no set_nbit.
            p.set_filter(h5py.h5z.FILTER_NBIT, h5py.h5z.FLAG_OPTIONAL, ())
        elif f[0] == "scaleoffset":
            p.set_scaleoffset(f[1], f[2])
        elif f[0] == "szip":
            p.set_szip(f[1], f[2])
    if fill is not None:
        p.set_fill_value(np.array(fill, dtype=dtype.dtype))
    return p


# Created but not written: no numpy type for a 3-byte integer, and the
# crate writes no compound holding a variable-length member.
UNWRITTEN = ("nb_cmpd_vlen", "nb_enum", "sz_i3")


def data(name, dtype, chunk):
    """What each written case holds: two chunks' worth, or one for a long chunk."""
    n = int(np.prod(chunk)) * (1 if chunk[-1] >= 1000 else 2)
    if name in UNWRITTEN:
        return None
    np_type = dtype.dtype
    if np_type.kind in "iu":
        lo, hi = (0, 1 << min(dtype.get_precision(), 15))
        return (np.arange(n) * 37 % (hi - lo) + lo).astype(np_type)
    if np_type.kind == "f":
        return (np.arange(n) * 0.25 - 3).astype(np_type)
    v = np.zeros(n, dtype=np_type)
    for i in range(n):
        if np_type.names:
            v[i] = tuple(
                (b"%d" % (i % 10)) if np_type[f].kind == "S" else
                (np.full(np_type[f].shape, i % 7) if np_type[f].shape else i % 300)
                for f in np_type.names
            )
        elif np_type.kind == "S":
            v[i] = b"s%d" % i
        else:
            v[i] = np.arange(np_type.shape[0]) + i
    return v.reshape((n,) + np_type.shape)


def shape(chunk):
    return tuple(c * (1 if chunk[-1] >= 1000 else 2) if i == 0 else c for i, c in enumerate(chunk))


with h5py.File(NAME, "w") as f:
    for name, dtype, chunk, filters, fill in CASES:
        space = h5py.h5s.create_simple(shape(chunk))
        h5py.h5d.create(f.id, name.encode(), dtype, space, dcpl=dcpl(chunk, filters, fill, dtype))
        values = data(name, dtype, chunk)
        if values is not None and fill is not None:
            values[3] = fill  # an element the filter stores as its fill
        if values is not None:
            f[name][...] = values.reshape(shape(chunk) + values.shape[1:])
    for name, dtype, chunk, filters, fill in REFUSED:
        space = h5py.h5s.create_simple(shape(chunk))
        try:
            h5py.h5d.create(f.id, name.encode(), dtype, space, dcpl=dcpl(chunk, filters, fill, dtype))
        except Exception:
            pass
        else:
            raise SystemExit(f"{name}: set_local took it")
        assert name not in f

with h5py.File(NAME, "r") as f:
    for name, *_ in CASES:
        plist = f[name].id.get_create_plist()
        print(name, [plist.get_filter(i)[2] for i in range(plist.get_nfilters())])
