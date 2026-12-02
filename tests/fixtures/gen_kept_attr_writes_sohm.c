/* Generate kept_attr_writes_sohm.h5 for tests/kept_attr_writes.rs: a file
 * with a shared-message index for attributes of 64 bytes or more, holding
 *
 *   ea     int32[8], chunked under an extensible array whose index block
 *          checksum no longer matches, so a write session's reopen keeps it
 *          by its bytes; attributes "a" (1) and "b" (int32[4] 1..4), too
 *          small to be shared
 *   plain  int32[4] 0..3, attribute "a" (1)
 *
 * h5py exposes no binding for H5Pset_shared_mesg_index. Build with the
 * pinned libhdf5's h5cc in a scratch directory (it leaves its object file in
 * the working directory) and run with this file's path:
 *
 *   HDF5_CC=cc HDF5_CLINKER=cc h5cc -o gen <here>/gen_kept_attr_writes_sohm.c
 *   ./gen <here>/kept_attr_writes_sohm.h5
 */
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if ((expr) < 0) {                                                                          \
            fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr);                      \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int
attach(hid_t obj, const char *name, hid_t space, const int *value)
{
    hid_t attr = H5Acreate2(obj, name, H5T_STD_I32LE, space, H5P_DEFAULT, H5P_DEFAULT);
    CHECK(attr);
    CHECK(H5Awrite(attr, H5T_NATIVE_INT, value));
    CHECK(H5Aclose(attr));
    return 0;
}

int
main(int argc, char **argv)
{
    hid_t   fcpl = H5Pcreate(H5P_FILE_CREATE), fapl = H5Pcreate(H5P_FILE_ACCESS);
    hid_t   dcpl = H5Pcreate(H5P_DATASET_CREATE);
    hsize_t dims[1] = {8}, max[1] = {H5S_UNLIMITED}, chunk[1] = {2}, four[1] = {4};
    int     data[8] = {0, 1, 2, 3, 4, 5, 6, 7}, one = 1, arr[4] = {1, 2, 3, 4};
    hid_t   file, space, scalar, aspace, dset;
    FILE   *fp;
    long    size, i, hits = 0, at = 0;
    unsigned char *b;

    if (argc != 2)
        return 1;
    CHECK(H5Pset_shared_mesg_nindexes(fcpl, 1));
    CHECK(H5Pset_shared_mesg_index(fcpl, 0, H5O_SHMESG_ATTR_FLAG, 64));
    CHECK(H5Pset_libver_bounds(fapl, H5F_LIBVER_LATEST, H5F_LIBVER_LATEST));
    CHECK(H5Pset_chunk(dcpl, 1, chunk));
    CHECK(file = H5Fcreate(argv[1], H5F_ACC_TRUNC, fcpl, fapl));
    CHECK(space = H5Screate_simple(1, dims, max));
    CHECK(scalar = H5Screate(H5S_SCALAR));
    CHECK(aspace = H5Screate_simple(1, four, NULL));

    CHECK(dset = H5Dcreate2(file, "ea", H5T_STD_I32LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT));
    CHECK(H5Dwrite(dset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data));
    CHECK(attach(dset, "a", scalar, &one));
    CHECK(attach(dset, "b", aspace, arr));
    CHECK(H5Dclose(dset));

    CHECK(dset = H5Dcreate2(file, "plain", H5T_STD_I32LE, aspace, H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT));
    CHECK(H5Dwrite(dset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data));
    CHECK(attach(dset, "a", scalar, &one));
    CHECK(H5Dclose(dset));
    CHECK(H5Fclose(file));

    /* A byte past the EAIB signature, unresealed: the index block does not
     * read back. */
    fp = fopen(argv[1], "r+b");
    if (!fp || fseek(fp, 0, SEEK_END) || (size = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET))
        return 1;
    b = malloc((size_t)size);
    if (!b || fread(b, 1, (size_t)size, fp) != (size_t)size)
        return 1;
    for (i = 0; i + 4 <= size; i++)
        if (!memcmp(b + i, "EAIB", 4)) {
            hits++;
            at = i;
        }
    if (hits != 1)
        return 1;
    b[at + 6] ^= 0xFF;
    if (fseek(fp, 0, SEEK_SET) || fwrite(b, 1, (size_t)size, fp) != (size_t)size || fclose(fp))
        return 1;
    free(b);
    return 0;
}
