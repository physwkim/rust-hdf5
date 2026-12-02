"""Make hdf5plugin's bitshuffle, blosc and blosc2 filters available to h5py.

With hdf5plugin installed, importing it registers them. Otherwise the
plugin libraries of an hdf5plugin install found under HDF5PLUGIN_PLUGINS
are registered as hdf5plugin/_utils.py register_filter does: each one's
init_filter is pointed at h5py's libhdf5 symbols (its own calls are no-ops
until then), and its H5PLget_plugin_info is handed to H5Zregister.
"""
import ctypes
import os

import h5py

PLUGINS = ("libh5bshuf.so", "libh5blosc.so", "libh5blosc2.so")


def register():
    try:
        import hdf5plugin  # noqa: F401
        return
    except ImportError:
        pass
    root = os.environ["HDF5PLUGIN_PLUGINS"]
    for name in PLUGINS:
        lib = ctypes.CDLL(os.path.join(root, name))
        lib.init_filter.argtypes = [ctypes.c_char_p]
        lib.init_filter.restype = ctypes.c_int
        if lib.init_filter(h5py.h5z.__file__.encode()) < 0:
            raise RuntimeError(f"{name}: init_filter failed")
        lib.H5PLget_plugin_info.restype = ctypes.c_void_p
        h5py.h5z.register_filter(lib.H5PLget_plugin_info())
