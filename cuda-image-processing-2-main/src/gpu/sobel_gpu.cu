#include <cuda_runtime.h>
#include <math.h>

__global__ void sobel_kernel(unsigned char* input, unsigned char* output, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && y > 0 && x < w - 1 && y < h - 1) {
        int gx =
            -input[(y-1)*w + (x-1)] + input[(y-1)*w + (x+1)] +
            -2*input[y*w + (x-1)]   + 2*input[y*w + (x+1)] +
            -input[(y+1)*w + (x-1)] + input[(y+1)*w + (x+1)];

        int gy =
            -input[(y-1)*w + (x-1)] - 2*input[(y-1)*w + x] - input[(y-1)*w + (x+1)] +
             input[(y+1)*w + (x-1)] + 2*input[(y+1)*w + x] + input[(y+1)*w + (x+1)];

        int mag = min(255, (int)sqrtf(gx*gx + gy*gy));
        output[y*w + x] = mag;
    }
}
