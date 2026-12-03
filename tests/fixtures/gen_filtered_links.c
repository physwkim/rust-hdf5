/* Generate `filtered_links.h5` for `tests/filtered_links.rs`: groups created
 * with a deflate gcpl, so their dense link storage is a filtered fractal heap.
 * "one_block" holds 9 scalar int datasets (a root direct block), "rows" 40
 * (a root indirect block), and "huge" 8 soft links plus "long", whose
 * 5000-byte target makes its link message a huge heap object. */
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static hid_t filtered_group(hid_t f, const char *name)
{
    hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
    if (H5Pset_deflate(gcpl, 6) < 0)
        exit(1);
    hid_t g = H5Gcreate2(f, name, H5P_DEFAULT, gcpl, H5P_DEFAULT);
    if (g < 0)
        exit(1);
    H5Pclose(gcpl);
    return g;
}

static void datasets(hid_t f, const char *group, int n)
{
    hid_t g = filtered_group(f, group);
    hid_t sp = H5Screate(H5S_SCALAR);
    for (int i = 0; i < n; i++) {
        char name[32];
        snprintf(name, sizeof name, "item_%03d", i);
        hid_t d = H5Dcreate2(g, name, H5T_STD_I32LE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (d < 0 || H5Dwrite(d, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &i) < 0)
            exit(1);
        H5Dclose(d);
    }
    H5Sclose(sp);
    H5Gclose(g);
}

int main(int argc, char **argv)
{
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_libver_bounds(fapl, H5F_LIBVER_V18, H5F_LIBVER_V18);
    hid_t f = H5Fcreate(argc > 1 ? argv[1] : "filtered_links.h5", H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
    if (f < 0)
        return 1;
    datasets(f, "one_block", 9);
    datasets(f, "rows", 40);

    hid_t g = filtered_group(f, "huge");
    for (int i = 0; i < 8; i++) {
        char name[32];
        snprintf(name, sizeof name, "soft_%d", i);
        if (H5Lcreate_soft("/rows/item_000", g, name, H5P_DEFAULT, H5P_DEFAULT) < 0)
            return 1;
    }
    char *target = malloc(5001);
    target[0] = '/';
    memset(target + 1, 'a', 4999);
    target[5000] = '\0';
    if (H5Lcreate_soft(target, g, "long", H5P_DEFAULT, H5P_DEFAULT) < 0)
        return 1;
    free(target);
    H5Gclose(g);
    H5Pclose(fapl);
    return H5Fclose(f) < 0;
}
