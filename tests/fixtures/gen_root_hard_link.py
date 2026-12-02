"""Hard links to the root group, and what libhdf5 makes of each change.

root_hard_link_{earliest,latest}.h5: dataset "d", group "g", and two hard
links to the root, "top" in the root and "up" in "g" (root count 3).
root_hard_link.txt: for each file and each change, libhdf5's own root
count after it and the root links that still reach the root:

  del   "top" deleted
  delg  "g" deleted, which takes "g/up" with it
  add   "g/up2" made, naming the root through "top"
  new   a new file of "d", "g", "top" and "g/up"

root_hard_link_bytes.h5 (libver latest): "d", and in "g" the links "up"
and b"\\xffup" to the root (count 3), the second kept by its bytes by a
writer that names links in UTF-8; its changes are "delup" ("g/up" deleted)
and "delg".

Run under libhdf5 1.14.6 and 2.0; both write the same text.
"""

import os
import shutil
import sys
import tempfile

import h5py
import numpy as np

ROOT_LINKS = ("top", "g/up", "g/up2")


def make(path, libver):
    with h5py.File(path, "w", libver=libver) as f:
        f.create_group("g")
        f["d"] = np.arange(3)
        f["top"] = f
        f["g/up"] = f


def make_bytes(path):
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("g")
        f["d"] = np.arange(3)
        f["g/up"] = f
        f.id.links.create_hard(b"g/\xffup", f.id, b".")


def state(path):
    with h5py.File(path, "r") as f:
        root = h5py.h5o.get_info(f.id).addr
        links = [p for p in ROOT_LINKS
                 if p in f and h5py.h5o.get_info(f[p].id).addr == root]
        return h5py.h5o.get_info(f.id).rc, links


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        for libver in ("earliest", "latest"):
            base = os.path.join(here, f"root_hard_link_{libver}.h5")
            make(base, libver)
            for op in ("del", "delg", "add", "new"):
                path = os.path.join(tmp, f"{op}_{libver}.h5")
                if op == "new":
                    make(path, libver)
                else:
                    shutil.copy(base, path)
                    with h5py.File(path, "r+") as f:
                        if op == "del":
                            del f["top"]
                        elif op == "delg":
                            del f["g"]
                        else:
                            f["g/up2"] = f["top"]
                rc, links = state(path)
                lines.append(f"{libver} {op} {rc} {','.join(links)}")
        base = os.path.join(here, "root_hard_link_bytes.h5")
        make_bytes(base)
        for op in ("delup", "delg"):
            path = os.path.join(tmp, f"{op}_bytes.h5")
            shutil.copy(base, path)
            with h5py.File(path, "r+") as f:
                del f["g/up" if op == "delup" else "g"]
            rc, links = state(path)
            lines.append(f"bytes {op} {rc} {','.join(links)}".rstrip())
    with open(os.path.join(here, "root_hard_link.txt"), "w") as out:
        out.write("\n".join(lines) + "\n")
    print(h5py.version.hdf5_version, file=sys.stderr)


if __name__ == "__main__":
    main()
