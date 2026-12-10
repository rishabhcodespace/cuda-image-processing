#include <cuda_runtime.h>

__global__ void grayscale_kernel(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3;
        unsigned char gray =
            0.299f * input[idx] +
            0.587f * input[idx + 1] +
            0.114f * input[idx + 2];
        output[y * width + x] = gray;
    }
}
