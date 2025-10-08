#include <iostream>
#include <vector>

extern "C" void matrixInverseCUDA(float *A, float *inv, int N);

int main() {
    int N = 3;
    float A[] = {
        4, 7, 2,
        3, 6, 1,
        2, 5, 3
    };

    std::vector<float> inv(N * N);
    matrixInverseCUDA(A, inv.data(), N);

    std::cout << "Inverse matrix:\n";
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            std::cout << inv[i * N + j] << " ";
        std::cout << "\n";
    }
}
