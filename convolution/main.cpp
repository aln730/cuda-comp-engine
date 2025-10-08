#include <iostream>
#include <vector>

extern "C" void runConvolution(
    const float *image, const float *kernel, float *output,
    int width, int height, int kernel_size);

int main() {
    int width = 8, height = 8, ksize = 3;

    std::vector<float> image(width * height, 1.0f);
    std::vector<float> kernel = {
        0, -1, 0,
        -1, 5, -1,
        0, -1, 0
    };
    std::vector<float> output(width * height);

    runConvolution(image.data(), kernel.data(), output.data(), width, height, ksize);

    std::cout << "Output:\n";
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++)
            std::cout << output[y * width + x] << " ";
        std::cout << "\n";
    }
}
