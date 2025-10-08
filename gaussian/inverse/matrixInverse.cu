
//Uses Gaussian-Jordan
#include <cuda_runtime.h>
#include <stdio.h>

#define IDX(i, j, N) ((i) * (N) + (j))
#define BLOCK_SIZE 32

//GPU Kernel
__global__ void gaussJordanKernel(float *A, float *I, int N, int k) {
    __shared__ float pivotVal;

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x == 0)
        pivotVal = A[IDX(k, k, N)];
    __syncthreads();

    // Normalize pivot row
    if (row == k) {
        for (int j = 0; j < N; j++) {
            A[IDX(k, j, N)] /= pivotVal;
            I[IDX(k, j, N)] /= pivotVal;
        }
    }
    __syncthreads();

    // Eliminate column k in other rows
    if (row < N && row != k) {
        float factor = A[IDX(row, k, N)];
        for (int j = 0; j < N; j++) {
            A[IDX(row, j, N)] -= factor * A[IDX(k, j, N)];
            I[IDX(row, j, N)] -= factor * I[IDX(k, j, N)];
        }
    }
}

//Host-Code
extern "C" void matrixInverseCUDA(float *A, float *inv, int N) {
    float *d_A, *d_I;
    size_t size = N * N * sizeof(float);

    cudaMalloc(&d_A, size);
    cudaMalloc(&d_I, size);

    // Initialize identity matrix
    std::vector<float> I(N * N, 0.0f);
    for (int i = 0; i < N; i++) I[i * N + i] = 1.0f;

    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_I, I.data(), size, cudaMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    for (int k = 0; k < N; k++) {
        gaussJordanKernel<<<grid, block>>>(d_A, d_I, N, k);
        cudaDeviceSynchronize();
    }

    cudaMemcpy(inv, d_I, size, cudaMemcpyDeviceToHost);
    cudaFree(d_A);
    cudaFree(d_I);
}
