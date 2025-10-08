#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <chrono>
#include <cmath>

#define N 512
#define THREADS 256 //For CPU Implementation

//GPU Kernel
__global__ void matMulNaive(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k)
            sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

//CPU
struct ThreadData {
    const float *A, *B;
    float *C;
    int n, start, end;
};

void *cpuWorker(void *arg) {
    ThreadData *d = (ThreadData*)arg;
    for (int i = d->start; i < d->end; ++i) {
        for (int j = 0; j < d->n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < d->n; ++k)
                sum += d->A[i * d->n + k] * d->B[k * d->n + j];
            d->C[i * d->n + j] = sum;
        }
    }
    return nullptr;
}

//Main
int main() {
    size_t bytes = N * N * sizeof(float);

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);
    float *h_C_cpu = (float*)malloc(bytes);

    for (int i = 0; i < N*N; ++i) {
        h_A[i] = (float)(rand() % 100) / 100.0f;
        h_B[i] = (float)(rand() % 100) / 100.0f;
    }

    //GPU
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1)/block.x, (N + block.y - 1)/block.y);

    auto t0 = std::chrono::high_resolution_clock::now();
    matMulNaive<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("GPU time: %.3f ms\n", gpu_ms);

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    //CPU
    pthread_t threads[THREADS];
    ThreadData td[THREADS];
    int rows_per_thread = N / THREADS;

    auto c0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < THREADS; ++t) {
        td[t] = { h_A, h_B, h_C_cpu, N, t * rows_per_thread,
                  (t == THREADS - 1) ? N : (t + 1) * rows_per_thread };
        pthread_create(&threads[t], nullptr, cpuWorker, &td[t]);
    }
    for (int t = 0; t < THREADS; ++t) pthread_join(threads[t], nullptr);
    auto c1 = std::chrono::high_resolution_clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
    printf("CPU time: %.3f ms\n", cpu_ms);

    // Verify
    double err = 0.0;
    for (int i = 0; i < N*N; ++i)
        err += fabs(h_C[i] - h_C_cpu[i]);
    printf("Total absolute error: %.6f\n", err);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C); free(h_C_cpu);
    return 0;
}
