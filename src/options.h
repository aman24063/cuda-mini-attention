// Command line options for the benchmark program.
#ifndef SRC_OPTIONS_H_
#define SRC_OPTIONS_H_

#include <string>

namespace miniattn {

// Settings chosen by the user on the command line.
struct Options {
  std::string mode = "all";  // "matmul", "attention" or "all".
  int n = 1024;              // Matrix size, or sequence length for attention.
  int d = 64;                // Embedding dimension (attention only).
  int tile = 16;             // Tile width for the tiled matrix multiply.
  int repeats = 5;           // Timed repetitions; the median is reported.
  int cpu_limit = 4096;      // Skip the CPU reference when n is larger.
  int period = 16;           // Number of distinct tokens in the test sequence.
  unsigned int seed = 42;    // Random seed, so that runs are reproducible.
  bool causal = true;        // A token may only attend to itself and the past.
  std::string csv_path;      // If set, append timing rows to this file.
  std::string heatmap_path;  // If set, write attention weights as a BMP image.
};

// Result of parsing the command line.
enum class ParseStatus { kOk, kHelp, kError };

// Fills *options from argv. Prints a message to stderr on invalid input.
ParseStatus ParseOptions(int argc, char** argv, Options* options);

// Prints the usage text.
void PrintUsage(const char* program);

}  // namespace miniattn

#endif  // SRC_OPTIONS_H_
