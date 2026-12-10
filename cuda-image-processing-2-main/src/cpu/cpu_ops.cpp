#include <cmath>
#include <chrono>

void grayscale_cpu(unsigned char* input, unsigned char* output, int w, int h) {
    for (int i = 0; i < w * h; i++) {
        int idx = i * 3;
        output[i] = static_cast<unsigned char>(
            0.299f * input[idx] +
            0.587f * input[idx + 1] +
            0.114f * input[idx + 2]
        );
    }
}

void gaussian_cpu(unsigned char* input, unsigned char* output, int w, int h) {
    float kernel[3][3] = {
        {1/16.f, 2/16.f, 1/16.f},
        {2/16.f, 4/16.f, 2/16.f},
        {1/16.f, 2/16.f, 1/16.f}
    };

    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            float sum = 0.0f;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    sum += kernel[ky + 1][kx + 1] *
                           input[(y + ky) * w + (x + kx)];
                }
            }
            output[y * w + x] = static_cast<unsigned char>(sum);
        }
    }
}

void sobel_cpu(unsigned char* input, unsigned char* output, int w, int h) {
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            int gx =
                -input[(y-1)*w + (x-1)] + input[(y-1)*w + (x+1)] +
                -2*input[y*w + (x-1)]   + 2*input[y*w + (x+1)] +
                -input[(y+1)*w + (x-1)] + input[(y+1)*w + (x+1)];

            int gy =
                -input[(y-1)*w + (x-1)] - 2*input[(y-1)*w + x] - input[(y-1)*w + (x+1)] +
                 input[(y+1)*w + (x-1)] + 2*input[(y+1)*w + x] + input[(y+1)*w + (x+1)];

            int mag = std::min(255, static_cast<int>(std::sqrt(gx*gx + gy*gy)));
            output[y * w + x] = mag;
        }
    }
}
