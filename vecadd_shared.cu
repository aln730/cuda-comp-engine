#include <cstdio>
#include <cstdlib>
#include <chrono>

__global__ void vecAddShared(const float *a, const float *b, float *c, int n) {
    extern __shared__ float sdata[];
    float *sa = sdata;
    float *sb = &sdata[blockDim.x];

    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load from global to shared (coalesced)
    if (gid < n) {
        sa[threadIdx.x] = a[gid];
        sb[threadIdx.x] = b[gid];
    }
    __syncthreads();

    // Compute in shared memory
    if (gid < n) {
        c[gid] = sa[threadIdx.x] + sb[threadIdx.x];
    }
}

int main() {
    int N = 1<<20; // 1M elements
    size_t bytes = N * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);

    for (int i = 0; i < N; ++i) {
        h_a[i] = 1.0f * i;
        h_b[i] = 2.0f * i;
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    size_t sharedMemSize = 2 * blockSize * sizeof(float); // a + b

    auto t0 = std::chrono::high_resolution_clock::now();
    vecAddShared<<<gridSize, blockSize, sharedMemSize>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    printf("Shared-memory vector add time: %.3f ms\n", ms);

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    // verify few results
    for (int i = 0; i < 5; ++i)
        printf("%.1f ", h_c[i]);
    printf("\n");

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return 0;
}
