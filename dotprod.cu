#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>

__global__ void dotKernel(const float *a, const float *b, float *partial, int n) {
    extern __shared__ float sdata[]; // shared mem per block
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // load to shared mem (handle out-of-bounds)
    float x = (gid < n) ? a[gid] * b[gid] : 0.0f;
    sdata[tid] = x;
    __syncthreads();

    // reduction in shared memory (power-of-two or generic)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // write block's partial result to global array (thread 0)
    if (tid == 0) partial[blockIdx.x] = sdata[0];
}

int main() {
    int N = 1<<20; // 1M
    size_t bytes = N * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) { h_a[i] = 1.0f * (i % 17); h_b[i] = 0.5f * (i % 31); }

    float *d_a, *d_b, *d_partial;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    // allocate partial sums (one per block)
    cudaMalloc(&d_partial, gridSize * sizeof(float));

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // warm-up
    dotKernel<<<gridSize, blockSize, blockSize * sizeof(float)>>>(d_a, d_b, d_partial, N);
    cudaDeviceSynchronize();

    auto t0 = std::chrono::high_resolution_clock::now();
    dotKernel<<<gridSize, blockSize, blockSize * sizeof(float)>>>(d_a, d_b, d_partial, N);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("Dot kernel time (kernel only): %.3f ms\n", ms);

    // copy partials back and finish on host (simple final reduction)
    float *h_partial = (float*)malloc(gridSize * sizeof(float));
    cudaMemcpy(h_partial, d_partial, gridSize * sizeof(float), cudaMemcpyDeviceToHost);

    double resultGPU = 0.0;
    for (int i = 0; i < gridSize; ++i) resultGPU += h_partial[i];

    // CPU reference
    double resultCPU = 0.0;
    for (int i = 0; i < N; ++i) resultCPU += double(h_a[i]) * double(h_b[i]);

    printf("GPU result: %.6f, CPU result: %.6f, rel_err=%.3e\n", resultGPU, resultCPU, fabs(resultGPU - resultCPU)/fabs(resultCPU));

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_partial);
    free(h_a); free(h_b); free(h_partial);
    return 0;
}
