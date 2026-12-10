#include <cuda_runtime.h>

__constant__ float kernel[9] = {
    1/16.f, 2/16.f, 1/16.f,
    2/16.f, 4/16.f, 2/16.f,
    1/16.f, 2/16.f, 1/16.f
};

__global__ void gaussian_kernel(unsigned char* input, unsigned char* output, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && y > 0 && x < w - 1 && y < h - 1) {
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                sum += kernel[(ky + 1) * 3 + (kx + 1)] *
                       input[(y + ky) * w + (x + kx)];
            }
        }
        output[y * w + x] = (unsigned char)sum;
    }
}
