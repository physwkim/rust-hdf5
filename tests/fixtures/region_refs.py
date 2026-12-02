"""libhdf5's side of `tests/region_selection_bounds.rs`, shared by its
generator and its test: the region references of a dataset, as the bytes
of their global-heap blobs, and what libhdf5 makes of dereferencing them.

`H5R_DATASET_REGION` elements go through h5py; `H5R_DATASET_REGION2`
(`H5T_STD_REF`) ones, which h5py does not wrap, through ctypes on the
libhdf5 h5py itself runs on.
"""
import ctypes

import h5py
import numpy as np

REF_BUF = 64  # H5R_REF_BUF_SIZE


def libhdf5():
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if "/libhdf5" in line and "_hl" not in line and ".so" in line)
    lib = ctypes.CDLL(path)
    lib.H5open()
    i64 = ctypes.c_int64
    lib.H5Rcreate_region.argtypes = (i64, ctypes.c_char_p, i64, i64, ctypes.c_void_p)
    lib.H5Ropen_region.argtypes = (ctypes.c_void_p, i64, i64)
    lib.H5Ropen_region.restype = i64
    lib.H5Rdestroy.argtypes = (ctypes.c_void_p,)
    lib.H5Dcreate2.argtypes = (i64, ctypes.c_char_p, i64, i64, i64, i64, i64)
    lib.H5Dcreate2.restype = i64
    lib.H5Dopen2.argtypes = (i64, ctypes.c_char_p, i64)
    lib.H5Dopen2.restype = i64
    lib.H5Dwrite.argtypes = (i64, i64, i64, i64, i64, ctypes.c_void_p)
    lib.H5Dread.argtypes = (i64, i64, i64, i64, i64, ctypes.c_void_p)
    lib.H5Dclose.argtypes = (i64,)
    lib.H5Sclose.argtypes = (i64,)
    lib.H5Sget_select_npoints.argtypes = (i64,)
    lib.H5Sget_select_npoints.restype = i64
    lib.H5Screate_simple.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p)
    lib.H5Screate_simple.restype = i64
    lib.H5Eset_auto2.argtypes = (i64, ctypes.c_void_p, ctypes.c_void_p)
    lib.H5Eget_msg.argtypes = (i64, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
    lib.H5Eget_msg.restype = ctypes.c_ssize_t
    lib.H5Eset_auto2(0, None, None)
    lib.H5Eclear2.argtypes = (i64,)
    return lib


H5 = libhdf5()
STD_REF = ctypes.c_int64.in_dll(H5, "H5T_STD_REF_g").value
NATIVE_INT = ctypes.c_int64.in_dll(H5, "H5T_NATIVE_INT_g").value


def last_error():
    """The innermost message of the current error stack."""
    msgs = []
    WALK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)

    class Err(ctypes.Structure):
        _fields_ = [("cls_id", ctypes.c_int64), ("maj_num", ctypes.c_int64),
                    ("min_num", ctypes.c_int64), ("line", ctypes.c_uint),
                    ("func_name", ctypes.c_char_p), ("file_name", ctypes.c_char_p),
                    ("desc", ctypes.c_char_p)]

    def walk(n, err, _):
        msgs.append(ctypes.cast(err, ctypes.POINTER(Err)).contents.desc.decode())
        return 0

    H5.H5Ewalk2.argtypes = (ctypes.c_int64, ctypes.c_int, WALK, ctypes.c_void_p)
    H5.H5Ewalk2(0, 0, WALK(walk), None)
    H5.H5Eclear2(0)
    return msgs[0] if msgs else "?"


def write_std_regions(f, name, target, spaces):
    """`H5Rcreate_region` over `target` for each space, written as `name`."""
    refs = (ctypes.c_ubyte * (REF_BUF * len(spaces)))()
    for i, space in enumerate(spaces):
        ok = H5.H5Rcreate_region(f.id.id, target.encode(), space.id, 0,
                                 ctypes.byref(refs, i * REF_BUF))
        assert ok >= 0, last_error()
    dims = (ctypes.c_uint64 * 1)(len(spaces))
    sid = H5.H5Screate_simple(1, dims, None)
    did = H5.H5Dcreate2(f.id.id, name.encode(), STD_REF, sid, 0, 0, 0)
    assert did >= 0, last_error()
    assert H5.H5Dwrite(did, STD_REF, 0, 0, 0, refs) >= 0, last_error()
    for i in range(len(spaces)):
        H5.H5Rdestroy(ctypes.byref(refs, i * REF_BUF))
    H5.H5Dclose(did)
    H5.H5Sclose(sid)


def heap_object(buf, collection, index):
    assert buf[collection:collection + 4] == b"GCOL", collection
    size = int.from_bytes(buf[collection + 8:collection + 16], "little")
    p, end = collection + 16, collection + size
    while p + 16 <= end:
        i = int.from_bytes(buf[p:p + 2], "little")
        n = int.from_bytes(buf[p + 8:p + 16], "little")
        if i == index:
            return bytes(buf[p + 16:p + 16 + n])
        if i == 0:
            break
        p += 16 + (n + 7) // 8 * 8
    raise KeyError(index)


def blobs(path, name):
    """The heap blob of each element of region-reference dataset `name`."""
    buf = open(path, "rb").read()
    data = elements(path, name)
    found = []
    for e in data:
        if len(e) == 12:  # H5R_DATASET_REGION: address, index
            coll, idx = int.from_bytes(e[:8], "little"), int.from_bytes(e[8:12], "little")
        else:  # H5T_STD_REF: type, flags, blob size, address, index
            assert len(e) == 18, len(e)
            coll, idx = int.from_bytes(e[6:14], "little"), int.from_bytes(e[14:18], "little")
        found.append(heap_object(buf, coll, idx).hex())
    return found


def elements(path, name):
    """The raw bytes of each element of dataset `name`, as stored."""
    buf = open(path, "rb").read()
    with h5py.File(path, "r") as f:
        d = f[name]
        n = d.shape[0]
        width = d.id.get_storage_size() // n
        addr = d.id.get_offset()
    assert addr is not None, "region-reference dataset must be contiguous"
    return [buf[addr + i * width:addr + (i + 1) * width] for i in range(n)]


def dereference(path, target, name):
    """For each element: what get_region gives (npoints or the error), then
    what reading the target through it gives."""
    out = []
    with h5py.File(path, "r") as f:
        t = f[target]
        tid = H5.H5Dopen2(f.id.id, target.encode(), 0)
        if f[name].id.get_type().get_size() == 12:  # H5R_DATASET_REGION
            for ref in f[name][()]:
                try:
                    space = h5py.h5r.get_region(ref, t.id)
                except Exception as e:
                    out.append(("get_region", str(e)))
                    continue
                out.append(read_through(tid, space.id))
            H5.H5Dclose(tid)
            return out
        did = H5.H5Dopen2(f.id.id, name.encode(), 0)
        n = f[name].shape[0]
        refs = (ctypes.c_ubyte * (REF_BUF * n))()
        assert H5.H5Dread(did, STD_REF, 0, 0, 0, refs) >= 0, last_error()
        H5.H5Dclose(did)
        for i in range(n):
            ref = ctypes.byref(refs, i * REF_BUF)
            sid = H5.H5Ropen_region(ref, 0, 0)
            if sid < 0:
                out.append(("open_region", last_error()))
                continue
            out.append(read_through(tid, sid))
            H5.H5Sclose(sid)
            H5.H5Rdestroy(ref)
        H5.H5Dclose(tid)
    return out


def read_through(tid, sid):
    """Read dataset `tid` through selection `sid` with H5Dread. A selection
    of more points than the target holds is read with itself as the memory
    space, so the read fails on the selection, never on the buffer."""
    npoints = H5.H5Sget_select_npoints(sid)
    if npoints < 0:
        H5.H5Eclear2(0)
    vals = (ctypes.c_int32 * 64)()
    if 0 <= npoints <= 64:
        dims = (ctypes.c_uint64 * 1)(npoints)
        mem = H5.H5Screate_simple(1, dims, None)
    else:
        mem = sid
    if H5.H5Dread(tid, NATIVE_INT, mem, sid, 0, vals) < 0:
        seen = ("read", last_error())
    else:
        seen = ("read", list(vals)[:npoints])
    if mem != sid:
        H5.H5Sclose(mem)
    return seen


def vds_block(path, name):
    """The global-heap block holding virtual dataset `name`'s mapping list."""
    from layout_messages import messages

    buf = open(path, "rb").read()
    with h5py.File(path, "r") as f:
        addr = f.id.links.get_info(name.encode()).u
    layout = dict(messages(buf, addr))[0x08]
    assert layout[1] == 3, "not a virtual layout"
    coll = int.from_bytes(layout[2:10], "little")
    return heap_object(buf, coll, int.from_bytes(layout[10:14], "little")).hex()
