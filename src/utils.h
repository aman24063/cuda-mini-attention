// Test data generation, result checking and image output.
#ifndef SRC_UTILS_H_
#define SRC_UTILS_H_

#include <cstddef>
#include <string>
#include <vector>

namespace miniattn {

// Returns `count` uniform random numbers in [-1, 1].
std::vector<float> RandomMatrix(std::size_t count, unsigned int seed);

// Builds n x d embeddings for a sequence that repeats `period` distinct tokens.
// Positions holding the same token get nearly the same vector.
std::vector<float> TokenEmbeddings(int n, int d, int period, unsigned int seed);

// Largest value of |x - ref| / max(1, |ref|). Returns infinity if the sizes
// differ or any element is NaN.
double MaxError(const std::vector<float>& x, const std::vector<float>& ref);

// Writes an n x n weight matrix as a grayscale BMP. Each row is divided by its
// own maximum so that every row is visible. Returns false on I/O failure.
bool WriteHeatmapBmp(const std::string& path, const std::vector<float>& weights,
                     int n);

}  // namespace miniattn

#endif  // SRC_UTILS_H_
