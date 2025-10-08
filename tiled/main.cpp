#include <iostream>
#include <vector>
#include <cstdlib>
#include <chrono>

extern "C" void matrixMultiplyTiled(float *A, float *B, float *C, int N);

int main() {
    int N = 1024;
    size_t size = N * N;
    std::vector<float> A(size), B(size), C(size);

    for (size_t i = 0; i < size; ++i) {
        A[i] = static_cast<float>(rand()) / RAND_MAX;
        B[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    auto start = std::chrono::high_resolution_clock::now();
    matrixMultiplyTiled(A.data(), B.data(), C.data(), N);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = end - start;
    std::cout << "CUDA tiled matmul time: " << elapsed.count() << " s" << std::endl;

    std::cout << "Sample output: C[0] = " << C[0] << std::endl;
    return 0;
}
