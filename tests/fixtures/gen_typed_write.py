#!/usr/bin/env python3
"""Generate the fixture of `tests/typed_write.rs`: values of a native memory
type written into a dataset of another stored type, and fill values given in
a native type, as libhdf5 converts them (H5T_path_find from the memory type
to the file type, H5Dio.c:1078-1096; H5O_fill_convert, H5Ofill.c:968-991 at
eeba6ab8).

  typed_write.h5 (made by libhdf5):
    vals_<case>     the values, in the case's memory type (bool: its u8 image)
    <case>          type <stored>: the values written with memory type <mem>
    refused_<case>  type <stored>, never written: a write libhdf5 refuses
    fillval_<case>  one value of type <mem>
    fill_<case>     type <stored>, never written, its fill value given as
                    fillval_<case>

Memory types: the native integers and floats, and bool, an enum of FALSE 0
and TRUE 1 over a native u8. The cases named in REFUSED are writes libhdf5
refuses. h5py's own conversion functions
(its int2enum, enum2int, uint2bitfield, ...) are unregistered first, so that
every result is libhdf5's.

Regenerate:  python3 gen_typed_write.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np
from h5py import _conv, h5d, h5p, h5s, h5t

_conv.unregister_converters()
NAME = "typed_write.h5"
PRE = h5t.STD_I32LE.encode()[:2]


def msg(flags0, size, sign, epos, esize, mpos, msize, ebias):
    return bytes([0x11, flags0, sign, 0, size, 0, 0, 0]) + (0).to_bytes(
        2, "little") + (size * 8).to_bytes(2, "little") + bytes(
        [epos, esize, mpos, msize]) + ebias.to_bytes(4, "little")


def int_type(base, precision, offset):
    t = base.copy()
    t.set_precision(precision)
    t.set_offset(offset)
    return t


def bool_type():
    t = h5t.enum_create(h5t.NATIVE_UINT8)
    t.enum_insert(b"FALSE", 0)
    t.enum_insert(b"TRUE", 1)
    return t


def enum_type():
    t = h5t.enum_create(h5t.STD_I32LE)
    t.enum_insert(b"a", 1)
    return t


def compound_type():
    t = h5t.create(h5t.COMPOUND, 8)
    t.insert(b"x", 0, h5t.IEEE_F64LE)
    return t


def string_type():
    t = h5t.C_S1.copy()
    t.set_size(1)
    return t


MEM = {
    "i8": (h5t.NATIVE_INT8, np.int8), "u8": (h5t.NATIVE_UINT8, np.uint8),
    "i16": (h5t.NATIVE_INT16, np.int16), "u16": (h5t.NATIVE_UINT16, np.uint16),
    "i32": (h5t.NATIVE_INT32, np.int32), "u32": (h5t.NATIVE_UINT32, np.uint32),
    "i64": (h5t.NATIVE_INT64, np.int64), "u64": (h5t.NATIVE_UINT64, np.uint64),
    "f32": (h5t.NATIVE_FLOAT, np.float32), "f64": (h5t.NATIVE_DOUBLE, np.float64),
    "bool": (bool_type(), np.uint8),
}
STORED = {
    "i8": h5t.STD_I8LE, "u8": h5t.STD_U8LE, "i16": h5t.STD_I16LE, "i32": h5t.STD_I32LE,
    "i64": h5t.STD_I64LE, "u64": h5t.STD_U64LE,
    "i16be": h5t.STD_I16BE, "u16be": h5t.STD_U16BE, "u32be": h5t.STD_U32BE,
    "o4be": int_type(h5t.STD_I16BE, 12, 4), "u32o5p20": int_type(h5t.STD_U32LE, 20, 5),
    "f16": h5t.decode(PRE + msg(0x20, 2, 15, 10, 5, 0, 10, 15)),
    "f32": h5t.IEEE_F32LE, "f64": h5t.IEEE_F64LE,
    "f16be": h5t.decode(PRE + msg(0x21, 2, 15, 10, 5, 0, 10, 15)),
    "f64be": h5t.IEEE_F64BE,
    "vaxf": h5t.decode(PRE + msg(0x61, 4, 31, 23, 8, 0, 23, 0x81)),
    "vaxd": h5t.decode(PRE + msg(0x61, 8, 63, 55, 8, 0, 55, 0x81)),
    "enum": enum_type(), "cmpd": compound_type(), "str": string_type(),
}

FLOATS = [0.0, -0.0, 0.25, 0.4, -0.4, 0.5, 1.5, 2.5, -2.5, 3.7, -3.7, 127.5, 128.0,
          -129.0, 255.5, 256.0, 2047.0, 2048.0, -2049.0, 32767.5, 40000.0, -40000.0,
          65504.0, 65520.0, 1e-8, -1e-8, 6e-8, 1e6 + 0.5, 2.0 ** 31 - 0.5, -2.0 ** 31,
          1e10, -1e10, 1e20, 1e39, -1e39, 1e300, float("inf"), float("-inf")]
NAN = [float("nan")]
INTS = [0, 1, -1, 2, 127, 128, -128, -129, 255, 256, 2047, 2048, -2048, -2049, 32767,
        32768, -32769, 65504, 65520, 98304, 2 ** 24 + 1, 2 ** 24 + 3, 2 ** 31 - 1, -2 ** 31]
I64S = INTS + [2 ** 53 + 1, 2 ** 60 + 2 ** 36 + 1, -2 ** 63, 2 ** 63 - 1]
U64S = [0, 1, 255, 256, 65535, 2 ** 32, 2 ** 53 + 1, 2 ** 63 - 1, 2 ** 63, 2 ** 64 - 1]

# A float into a native integer takes libhdf5's hard path, a C cast past its
# range checks, whose NaN result is undefined: those cases carry no NaN.
CASES = {
    "i32_u8": ("i32", "u8", INTS),
    "u64_i64": ("u64", "i64", U64S),
    "u16_i16": ("u16", "i16", [0, 1, 255, 256, 32767, 32768, 65535]),
    "i32_u32be": ("i32", "u32be", INTS),
    "i64_i16be": ("i64", "i16be", I64S),
    "i8_u16be": ("i8", "u16be", [0, 1, -1, 127, -128]),
    "i32_o4be": ("i32", "o4be", INTS),
    "i64_u32o5p20": ("i64", "u32o5p20", I64S),
    "f64_f32": ("f64", "f32", FLOATS + NAN),
    "f64_f16": ("f64", "f16", FLOATS + NAN),
    "f64_f16be": ("f64", "f16be", FLOATS + NAN),
    "f64_vaxf": ("f64", "vaxf", FLOATS),
    "f32_vaxd": ("f32", "vaxd", FLOATS),
    "f32_f64be": ("f32", "f64be", FLOATS + NAN),
    "f64_f64be": ("f64", "f64be", FLOATS + NAN),
    "f64_i32": ("f64", "i32", FLOATS),
    "f32_u8": ("f32", "u8", FLOATS),
    "f64_u64": ("f64", "u64", FLOATS),
    "f64_i16be": ("f64", "i16be", FLOATS + NAN),
    "f32_u32be": ("f32", "u32be", FLOATS + NAN),
    "f64_u32o5p20": ("f64", "u32o5p20", FLOATS + NAN),
    "i64_f32": ("i64", "f32", I64S),
    "u64_f64": ("u64", "f64", U64S),
    "i32_f16be": ("i32", "f16be", INTS),
    "u64_f64be": ("u64", "f64be", U64S),
    "i32_vaxf": ("i32", "vaxf", INTS),
    "bool_i8": ("bool", "i8", [0, 1, 200]),
    "bool_u16be": ("bool", "u16be", [0, 1, 200]),
    "i32_enum": ("i32", "enum", [1]),
    "f64_cmpd": ("f64", "cmpd", [1.0]),
    "u8_str": ("u8", "str", [65]),
}
REFUSED = ["i32_enum", "f64_cmpd", "u8_str"]
FILLS = {
    "f64_i16be": -3.7, "i32_u8": 300, "f64_vaxf": 1.5, "i32_f16be": 98304,
    "i32_u32be": -1, "u64_f64": 2 ** 53 + 1, "f64_f16be": 65520.0,
}


def values(case):
    mem, _, vs = CASES[case]
    np_type = MEM[mem][1]
    if np_type in (np.float32, np.float64):
        return np.array(vs, np.float64).astype(np_type)
    return np.array(vs, dtype=object).astype(np_type)


def written(case):
    """What libhdf5 stores for the case's values, or None if it refuses."""
    mem, stored, _ = CASES[case]
    vs = values(case)
    with h5py.File("scratch", "w", driver="core", backing_store=False, libver="latest") as f:
        d = h5d.create(f.id, b"d", STORED[stored], h5s.create_simple((len(vs),)))
        try:
            d.write(h5s.ALL, h5s.ALL, vs, mtype=MEM[mem][0])
        except Exception:
            return None
        out = np.zeros(len(vs) * STORED[stored].get_size(), np.uint8)
        d.read(h5s.ALL, h5s.ALL, out, mtype=STORED[stored])
    return out


def fill_dcpl(case):
    mem = CASES[case][0]
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(FILLS[case], dtype=MEM[mem][1]))
    return dcpl


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for case, (mem, stored, _) in CASES.items():
            vs = values(case)
            f.create_dataset("vals_" + case, data=vs)
            got = written(case)
            assert (got is None) == (case in REFUSED), (case, got)
            if got is None:
                h5d.create(f.id, ("refused_" + case).encode(), STORED[stored],
                           h5s.create_simple((len(vs),)))
                continue
            d = h5d.create(f.id, case.encode(), STORED[stored], h5s.create_simple((len(vs),)))
            d.write(h5s.ALL, h5s.ALL, got, mtype=STORED[stored])
        for case in FILLS:
            mem, stored, _ = CASES[case]
            f.create_dataset("fillval_" + case, data=np.array([FILLS[case]], MEM[mem][1]))
            h5d.create(f.id, ("fill_" + case).encode(), STORED[stored],
                       h5s.create_simple((3,)), dcpl=fill_dcpl(case))


def check():
    with h5py.File(NAME, "r") as f:
        for case, (_, stored, _) in CASES.items():
            got = written(case)
            assert (got is None) == (case in REFUSED), (h5py.version.hdf5_version, case)
            if got is None:
                continue
            want = np.zeros(len(got), np.uint8)
            h5d.open(f.id, case.encode()).read(h5s.ALL, h5s.ALL, want, mtype=STORED[stored])
            assert (got == want).all(), (h5py.version.hdf5_version, case)
        for case in FILLS:
            stored = CASES[case][1]
            with h5py.File("scratch", "w", driver="core", backing_store=False, libver="latest") as g:
                d = h5d.create(g.id, b"d", STORED[stored], h5s.create_simple((3,)),
                               dcpl=fill_dcpl(case))
                got = np.zeros(3 * STORED[stored].get_size(), np.uint8)
                d.read(h5s.ALL, h5s.ALL, got, mtype=STORED[stored])
            want = np.zeros(len(got), np.uint8)
            h5d.open(f.id, ("fill_" + case).encode()).read(
                h5s.ALL, h5s.ALL, want, mtype=STORED[stored])
            assert (got == want).all(), (h5py.version.hdf5_version, "fill", case)


if sys.argv[1:2] != ["check"]:
    build()
check()
