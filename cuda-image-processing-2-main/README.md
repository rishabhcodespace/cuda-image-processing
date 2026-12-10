# CUDA GPU-Accelerated Image Processing Pipeline

## Project Overview
This project implements a GPU-accelerated image processing pipeline using **CUDA C++**.  
The goal is to demonstrate how common image processing operations can be parallelized on a GPU and compared against traditional CPU-based execution.

The pipeline processes a real image and applies the following operations:
1. Grayscale conversion
2. Gaussian blur
3. Sobel edge detection

All GPU kernels are written manually using CUDA and executed on an NVIDIA GPU via Google Colab.

---

## Motivation
Image processing operations are inherently data-parallel, as each pixel can often be processed independently. GPUs excel at this type of workload due to their massive parallel architecture.

This project explores:
- How image pixels map naturally to CUDA threads
- How performance improves when using GPU parallelism
- Practical CUDA programming concepts such as memory transfer and kernel launches

---

## GPU Techniques Used
- CUDA kernels (`__global__`)
- Thread indexing using `blockIdx`, `blockDim`, and `threadIdx`
- 2D grid and block configuration
- Host-to-device and device-to-host memory transfers
- Constant memory (Gaussian kernel)
- Synchronization via `cudaDeviceSynchronize`

Each CUDA thread processes **one image pixel**, allowing thousands of pixels to be processed in parallel.

---

## Project Structure
cuda-image-processing/
- ├── src/
- │ ├── main.cu
- │ └── gpu/
- │ ├── grayscale_gpu.cu
- │ ├── gaussian_gpu.cu
- │ └── sobel_gpu.cu
- ├── data/
- │ ├── input/
- │ │ └── lena.png
- │ └── output/
- │ └── edges.png
- ├── results/
- ├── Makefile
- ├── run.sh
- └── README.md

---

## Data Source
Input image used in this project:
- **Lenna Test Image**
  - Source: https://upload.wikimedia.org
  - Widely used for image processing and CUDA demonstrations

---

## Environment & Requirements

### Platform
- Google Colab (Linux)
- NVIDIA GPU (Tesla T4 / similar)

### Tools
- CUDA Toolkit (provided by Colab)
- NVCC compiler
- C++17

### Libraries
- `stb_image.h` – image loading
- `stb_image_write.h` – image saving

---

## How to Run (Google Colab)

1. Enable GPU:
   - Runtime → Change runtime type → GPU

2. Verify GPU:
    ```bash
    nvidia-smi
    ```
3. Build the project:
    ```bash
    make
    ```
4. Run the pipeline:
    ```bash
    ./image_pipeline
    ```
5. Output:
    - Processed image will be saved at:
    ```bash
    data/output/edges.png
    ```
## Results
The GPU-based pipeline successfully processes the input image and produces a Sobel edge-detected output.
The project demonstrates how GPU acceleration significantly improves performance for image processing tasks when compared to sequential CPU execution (timing comparison added in results folder).

- GPU execution timing results are stored in `results/gpu_timing.csv`, generated using CUDA events.

## Performance Analysis

CPU and GPU execution times were measured for each stage of the pipeline.
CPU timing was performed using `std::chrono`, while GPU timing was measured using CUDA events.

## Timing results are stored in:
```text
results/cpu_gpu_timing.csv
```


### Lessons Learned
- Image processing maps extremely well to GPU architectures
- Proper memory management is critical for performance
- Kernel launch configuration (grid/block size) directly affects efficiency
- Even simple kernels can achieve large speedups over CPU code

### Future Improvements
- Add shared memory optimization for convolution kernels
- Support larger kernel sizes (5x5, 7x7)
- Add CPU vs GPU timing benchmarks
- Extend pipeline to video processing
- Implement histogram equalization

### Proof of Execution
- Output images stored in data/output/
- Screenshots and timing data stored in results/
- Demonstration video included in presentation/

### Author
Capstone project for CUDA at Scale for the Enterprise
