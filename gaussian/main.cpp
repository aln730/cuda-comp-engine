//This is test code!!!
#include <iostream>
#include <vector>
#include <cstdlib>

extern "C" void gaussianEliminationNaive(float *A, int N);

int main() {
    int N = 4;
    float A[] = {
        2, 1, 1, 0,
        4, 3, 3, 1,
        8, 7, 9, 5,
        6, 7, 9, 8
    };

    gaussianEliminationNaive(A, N);

    std::cout << "After Gaussian elimination:\n";
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            std::cout << A[i * N + j] << " ";
        std::cout << "\n";
    }
}
