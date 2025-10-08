#include <cuda_runtime.h>
#include <stdio.h>

#define IDX(i, j, N) ((i) * (N) + (j))
#define BLOCK_SIZE 32

//GPU Kerne
__global__ void gaussianEliminationShared(float *A, int N, int k) {
    __shared__ float pivotRow[BLOCK_SIZE];

    int row = blockIdx.x * blockDim.x + threadIdx.x + k + 1;

    // Load pivot row into shared memory
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        if (j < N)
            pivotRow[j % BLOCK_SIZE] = A[IDX(k, j, N)];
    }
    __syncthreads();

    if (row < N) {
        float pivotVal = A[IDX(k, k, N)];
        float factor = A[IDX(row, k, N)] / pivotVal;

        for (int j = k; j < N; j++) {
            A[IDX(row, j, N)] -= factor * pivotRow[j % BLOCK_SIZE];
        }
    }
}

//Host-Side Control
extern "C" void gaussianEliminationShared(float *A, int N) {
    float *d_A;
    size_t size = N * N * sizeof(float);
    cudaMalloc(&d_A, size);
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    for (int k = 0; k < N - 1; k++) {
        gaussianEliminationShared<<<grid, block>>>(d_A, N, k);
        cudaDeviceSynchronize();
    }

    cudaMemcpy(A, d_A, size, cudaMemcpyDeviceToHost);
    cudaFree(d_A);
}
