#!/usr/bin/env python3
"""Generate the fixture of `tests/root_alias_attrs.rs`: hard links to the
root group, through which libhdf5 reaches the root group's own attributes:
`H5G_loc_find` resolves a name to the object, whatever path reached it.

  root_alias_attrs.h5 : libver latest. Root attribute "r" ("root"), group
      "/g", hard links "/rootalias" -> "/" and "/g/up" -> "/".
  root_alias_attrs.txt : on the libhdf5 that ran this, for each path the
      root attribute names H5Oget_info_by_name counts and H5Aopen_by_name
      reads; then, on a copy opened "r+", the attribute names of the root
      after H5Acreate_by_name("k_<n>") through each path.

Regenerate with:  python3 gen_root_alias_attrs.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil
import tempfile

import h5py

NAME = "root_alias_attrs.h5"
PLAN = "root_alias_attrs.txt"
PATHS = ["rootalias", "g/up", "/g/up/"]


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        f.attrs["r"] = "root"
        f.create_group("g")
        f["rootalias"] = f
        f["g/up"] = f
    plan = []
    with h5py.File(NAME, "r") as f:
        for p in PATHS:
            b = p.encode()
            count = h5py.h5o.get_info(f.id, b).num_attrs
            value = h5py.h5a.open(f.id, b"r", obj_name=b).name.decode()
            plan.append(f"read {p} {count} {value}")
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copy(NAME, tmp)
        with h5py.File(copy, "r+") as f:
            for i, p in enumerate(PATHS):
                space = h5py.h5s.create(h5py.h5s.SCALAR)
                h5py.h5a.create(f.id, f"k{i}".encode(), h5py.h5t.STD_I32LE, space,
                                obj_name=p.encode())
        with h5py.File(copy, "r") as f:
            plan.append("root " + " ".join(sorted(f.attrs)))
    open(PLAN, "w").write("\n".join(plan) + "\n")


if __name__ == "__main__":
    main()
