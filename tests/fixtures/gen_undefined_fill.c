/* Generate `undefined_fill.h5` for `tests/undefined_fill.rs`: (4,) int datasets
 * whose fill value is undefined (H5Pset_fill_value with NULL), never written.
 * "contig" keeps the default fill time (IFSET), "never" sets H5D_FILL_TIME_NEVER,
 * "chunked" is chunked (2,) with the default fill time. */
#include <hdf5.h>
#include <stdlib.h>

static void make(hid_t f, const char *name, H5D_fill_time_t fill_time, int chunked)
{
    hsize_t dims[1] = {4}, chunk[1] = {2};
    hid_t space = H5Screate_simple(1, dims, NULL);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    if (chunked && H5Pset_chunk(dcpl, 1, chunk) < 0)
        exit(1);
    if (H5Pset_fill_value(dcpl, H5T_NATIVE_INT, NULL) < 0 || H5Pset_fill_time(dcpl, fill_time) < 0)
        exit(1);
    hid_t d = H5Dcreate2(f, name, H5T_STD_I32LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    if (d < 0)
        exit(1);
    H5Dclose(d);
    H5Pclose(dcpl);
    H5Sclose(space);
}

int main(int argc, char **argv)
{
    hid_t f = H5Fcreate(argc > 1 ? argv[1] : "undefined_fill.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (f < 0)
        return 1;
    make(f, "contig", H5D_FILL_TIME_IFSET, 0);
    make(f, "never", H5D_FILL_TIME_NEVER, 0);
    make(f, "chunked", H5D_FILL_TIME_IFSET, 1);
    return H5Fclose(f) < 0;
}
