#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace miniattn {
namespace {

constexpr int kBmpHeaderBytes = 54;
constexpr int kMinImagePixels = 512;

// Stores a 32 bit value in little endian order, as the BMP format requires.
void PutLe32(std::uint32_t value, unsigned char* out) {
  for (int i = 0; i < 4; ++i) out[i] = (value >> (8 * i)) & 0xff;
}

}  // namespace

std::vector<float> RandomMatrix(std::size_t count, unsigned int seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::vector<float> values(count);
  for (float& value : values) value = distribution(generator);
  return values;
}

std::vector<float> TokenEmbeddings(int n, int d, int period,
                                   unsigned int seed) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const int distinct = std::min(period, n);
  std::vector<float> table(static_cast<std::size_t>(distinct) * d);
  for (float& value : table) value = normal(generator);

  std::vector<float> out(static_cast<std::size_t>(n) * d);
  for (int i = 0; i < n; ++i) {
    const int token = i % distinct;
    for (int c = 0; c < d; ++c) {
      // A little noise so that repeated tokens are similar, not identical.
      out[static_cast<std::size_t>(i) * d + c] =
          table[static_cast<std::size_t>(token) * d + c] +
          0.1f * normal(generator);
    }
  }
  return out;
}

double MaxError(const std::vector<float>& x, const std::vector<float>& ref) {
  if (x.size() != ref.size()) return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double scale = std::max(1.0, std::fabs(static_cast<double>(ref[i])));
    const double error = std::fabs(static_cast<double>(x[i]) - ref[i]) / scale;
    // std::max would silently ignore NaN, so test for it explicitly.
    if (std::isnan(error)) return INFINITY;
    worst = std::max(worst, error);
  }
  return worst;
}

bool WriteHeatmapBmp(const std::string& path, const std::vector<float>& weights,
                     int n) {
  if (n <= 0 || weights.size() != static_cast<std::size_t>(n) * n) {
    return false;
  }
  // Enlarge small matrices so each weight is a visible square.
  const int zoom = std::max(1, kMinImagePixels / n);
  const int side = n * zoom;
  const int row_bytes = (side * 3 + 3) / 4 * 4;  // Rows are 4 byte aligned.
  const std::uint32_t image_bytes =
      static_cast<std::uint32_t>(row_bytes) * side;

  unsigned char header[kBmpHeaderBytes] = {'B', 'M'};
  PutLe32(kBmpHeaderBytes + image_bytes, header + 2);
  PutLe32(kBmpHeaderBytes, header + 10);
  PutLe32(40, header + 14);  // Size of the info header.
  PutLe32(side, header + 18);
  PutLe32(side, header + 22);
  header[26] = 1;   // Colour planes.
  header[28] = 24;  // Bits per pixel.
  PutLe32(image_bytes, header + 34);

  std::ofstream file(path, std::ios::binary);
  if (!file) return false;
  file.write(reinterpret_cast<const char*>(header), kBmpHeaderBytes);

  std::vector<unsigned char> line(row_bytes, 0);
  // BMP stores the bottom row first.
  for (int y = side - 1; y >= 0; --y) {
    const float* row = &weights[static_cast<std::size_t>(y / zoom) * n];
    const float row_max = *std::max_element(row, row + n);
    for (int x = 0; x < side; ++x) {
      const float level = row_max > 0.0f ? row[x / zoom] / row_max : 0.0f;
      const unsigned char gray =
          static_cast<unsigned char>(std::lround(255.0f * level));
      line[3 * x] = line[3 * x + 1] = line[3 * x + 2] = gray;
    }
    file.write(reinterpret_cast<const char*>(line.data()), row_bytes);
  }
  return static_cast<bool>(file);
}

}  // namespace miniattn
