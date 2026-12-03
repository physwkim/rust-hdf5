#!/usr/bin/env python3
"""Print each named dataset's data layout message body as JSON hex.

  python3 layout_messages.py <file.h5> <dataset>...

The object header is walked directly (version 1 and version 2, following
continuation blocks), so the bytes are the file's own, not a decoder's view
of them. h5py only locates each dataset's header, by name, so a dataset
the running libhdf5 cannot open still has its message read.
"""
import json
import sys

import h5py

LAYOUT, CONTINUATION = 0x08, 0x10


def messages(buf, addr, sizeof_addr=8, sizeof_size=8):
    blocks = []
    if buf[addr:addr + 4] == b"OHDR":
        flags = buf[addr + 5]
        p = addr + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
        width = 1 << (flags & 3)
        size = int.from_bytes(buf[p:p + width], "little")
        p += width
        blocks.append((p, p + size))
        header = 4 + (2 if flags & 0x04 else 0)
    else:
        flags = None
        size = int.from_bytes(buf[addr + 8:addr + 12], "little")
        blocks.append((addr + 16, addr + 16 + size))
        header = 8
    while blocks:
        p, end = blocks.pop(0)
        while p + header <= end:
            if flags is None:
                kind = int.from_bytes(buf[p:p + 2], "little")
                size = int.from_bytes(buf[p + 2:p + 4], "little")
            else:
                kind = buf[p]
                size = int.from_bytes(buf[p + 1:p + 3], "little")
            p += header
            body = buf[p:p + size]
            p += size
            if kind == CONTINUATION:
                at = int.from_bytes(body[:sizeof_addr], "little")
                length = int.from_bytes(body[sizeof_addr:sizeof_addr + sizeof_size], "little")
                if flags is None:
                    blocks.append((at, at + length))
                else:
                    blocks.append((at + 4, at + length - 4))
            yield kind, body


def layout(path, name):
    with h5py.File(path, "r") as f:
        addr = h5py.h5o.get_info(f.id, name.encode()).addr
    buf = open(path, "rb").read()
    found = [body for kind, body in messages(buf, addr) if kind == LAYOUT]
    assert len(found) == 1, (path, name, len(found))
    return found[0].hex()


if __name__ == "__main__":
    path, names = sys.argv[1], sys.argv[2:]
    print(json.dumps({name: layout(path, name) for name in names}))
