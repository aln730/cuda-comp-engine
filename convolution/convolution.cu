#include <cuda_runtime.h>
#include <stdio.h>

#define TILE_SIZE 16
#define MAX_KERNEL_SIZE 7


//GPU kernel
__global__ void conv2dShared(
    const float *image, const float *kernel, float *output,
    int width, int height, int kernel_size)
{
    __shared__ float tile[TILE_SIZE + MAX_KERNEL_SIZE][TILE_SIZE + MAX_KERNEL_SIZE];

    int radius = kernel_size / 2;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * TILE_SIZE + tx;
    int y = blockIdx.y * TILE_SIZE + ty;

    int gx = x - radius;
    int gy = y - radius;

    // Load tile into shared memory (with halo)
    if (gx >= 0 && gx < width && gy >= 0 && gy < height)
        tile[ty][tx] = image[IDX(gx, gy, width)];
    else
        tile[ty][tx] = 0.0f;

    __syncthreads();

    float sum = 0.0f;
    if (tx >= radius && ty >= radius &&
        tx < TILE_SIZE + radius && ty < TILE_SIZE + radius &&
        x < width && y < height)
    {
        for (int ky = -radius; ky <= radius; ky++)
            for (int kx = -radius; kx <= radius; kx++)
                sum += tile[ty + ky][tx + kx] *
                       kernel[(ky + radius) * kernel_size + (kx + radius)];

        output[IDX(x, y, width)] = sum;
    }
}

//Host-Code
extern "C" void runConvolution(
    const float *h_image, const float *h_kernel, float *h_output,
    int width, int height, int kernel_size)
{
    size_t imageBytes = width * height * sizeof(float);
    size_t kernelBytes = kernel_size * kernel_size * sizeof(float);

    float *d_image, *d_kernel, *d_output;
    cudaMalloc(&d_image, imageBytes);
    cudaMalloc(&d_kernel, kernelBytes);
    cudaMalloc(&d_output, imageBytes);

    cudaMemcpy(d_image, h_image, imageBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernelBytes, cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((width + TILE_SIZE - 1) / TILE_SIZE,
              (height + TILE_SIZE - 1) / TILE_SIZE);

    conv2dShared<<<grid, block>>>(d_image, d_kernel, d_output, width, height, kernel_size);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, imageBytes, cudaMemcpyDeviceToHost);

    cudaFree(d_image);
    cudaFree(d_kernel);
    cudaFree(d_output);
}
