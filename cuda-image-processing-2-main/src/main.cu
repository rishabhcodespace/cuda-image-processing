#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image.h"
#include "stb_image_write.h"

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <chrono>

// Kernel declarations
__global__ void grayscale_kernel(unsigned char*, unsigned char*, int, int);
__global__ void gaussian_kernel(unsigned char*, unsigned char*, int, int);
__global__ void sobel_kernel(unsigned char*, unsigned char*, int, int);

void grayscale_cpu(unsigned char*, unsigned char*, int, int);
void gaussian_cpu(unsigned char*, unsigned char*, int, int);
void sobel_cpu(unsigned char*, unsigned char*, int, int);


int main() {
    int w, h, c;
    unsigned char* img = stbi_load("data/input/lena.png", &w, &h, &c, 3);

    if (!img) {
        std::cerr << "Failed to load image\n";
        return 1;
    }

    

    unsigned char* cpu_gray = new unsigned char[w*h];
    unsigned char* cpu_blur = new unsigned char[w*h];
    unsigned char* cpu_edge = new unsigned char[w*h];

    auto cpu_start = std::chrono::high_resolution_clock::now();
    grayscale_cpu(img, cpu_gray, w, h);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_gray_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    cpu_start = std::chrono::high_resolution_clock::now();
    gaussian_cpu(cpu_gray, cpu_blur, w, h);
    cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_gaussian_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    cpu_start = std::chrono::high_resolution_clock::now();
    sobel_cpu(cpu_blur, cpu_edge, w, h);
    cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_sobel_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();


    size_t rgb_size = w * h * 3;
    size_t gray_size = w * h;

    unsigned char *d_rgb, *d_gray, *d_blur, *d_edge;

    cudaMalloc(&d_rgb, rgb_size);
    cudaMalloc(&d_gray, gray_size);
    cudaMalloc(&d_blur, gray_size);
    cudaMalloc(&d_edge, gray_size);

    cudaMemcpy(d_rgb, img, rgb_size, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float gray_ms, gaussian_ms, sobel_ms;

    // ---- Grayscale ----
    cudaEventRecord(start);
    grayscale_kernel<<<grid, block>>>(d_rgb, d_gray, w, h);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gray_ms, start, stop);

    // ---- Gaussian ----
    cudaEventRecord(start);
    gaussian_kernel<<<grid, block>>>(d_gray, d_blur, w, h);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gaussian_ms, start, stop);

    // ---- Sobel ----
    cudaEventRecord(start);
    sobel_kernel<<<grid, block>>>(d_blur, d_edge, w, h);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&sobel_ms, start, stop);

    unsigned char* output = new unsigned char[gray_size];
    cudaMemcpy(output, d_edge, gray_size, cudaMemcpyDeviceToHost);

    stbi_write_png("data/output/edges.png", w, h, 1, output, w);

    // ---- Save timing results ----
    std::ofstream csv("results/cpu_gpu_timing.csv");
    csv << "operation,cpu_ms,gpu_ms\n";
    csv << "grayscale," << cpu_gray_ms << "," << gray_ms << "\n";
    csv << "gaussian," << cpu_gaussian_ms << "," << gaussian_ms << "\n";
    csv << "sobel," << cpu_sobel_ms << "," << sobel_ms << "\n";
    csv.close();


    std::cout << "GPU Timing Results (ms):\n";
    std::cout << "Grayscale: " << gray_ms << "\n";
    std::cout << "Gaussian : " << gaussian_ms << "\n";
    std::cout << "Sobel    : " << sobel_ms << "\n";

    cudaFree(d_rgb);
    cudaFree(d_gray);
    cudaFree(d_blur);
    cudaFree(d_edge);

    delete[] output;
    stbi_image_free(img);

    return 0;
}
