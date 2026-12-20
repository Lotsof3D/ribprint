// Ribprint volume filters. Arrays are contiguous and ordered z, y, x.
// One launch does the voxels from `first` on, one per thread, so a big array can be done in
// several short launches: a launch that runs for seconds can make Windows reset the display.
__device__ int reflect(int i, int n) {
    i %= 2*n;
    if (i < 0) i += 2*n;
    return i < n ? i : 2*n - 1 - i;
}

extern "C" __global__ void blur(const float *src, float *dst, int nx, int ny, int nz,
                                int axis, int radius, int first, const double *weight) {
    int i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nx*ny*nz) return;
    int step = axis == 0 ? nx*ny : axis == 1 ? nx : 1;
    int n = axis == 0 ? nz : axis == 1 ? ny : nx;
    int x = i / step % n;
    int base = i - x*step;
    double v = weight[0] * src[i];
    // Match scipy.ndimage's symmetric correlation order and round after each axis.
    for (int k=radius; k>0; --k) {
        int a = x-k, b = x+k;
        if (a<0) a=reflect(a,n);
        if (b>=n) b=reflect(b,n);
        v += weight[k] * ((double)src[base+a*step] + (double)src[base+b*step]);
    }
    dst[i] = (float)v;
}

extern "C" __global__ void grow(const unsigned char *src, unsigned char *dst,
                                int nx, int ny, int nz, int mode, int radius, int first) {
    int i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nx*ny*nz) return;
    int xy = nx*ny, z=i/xy, x=i%nx, y=(i/nx)%ny;
    bool v = src[i];
    if (mode == 2) {
        for (int d=1; !v && d<=radius; ++d)
            v = (z>=d && src[i-d*xy]) || (z+d<nz && src[i+d*xy]);
    } else {
        v |= (x>0 && src[i-1]) || (x+1<nx && src[i+1]);
        if (y>0) v |= src[i-nx] || (mode && ((x>0 && src[i-nx-1]) || (x+1<nx && src[i-nx+1])));
        if (y+1<ny) v |= src[i+nx] || (mode && ((x>0 && src[i+nx-1]) || (x+1<nx && src[i+nx+1])));
    }
    dst[i] = v;
}
