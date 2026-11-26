#include "options.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace miniattn {
namespace {

constexpr int kMaxSize = 262144;
constexpr int kMaxRepeats = 1000;
constexpr int kMaxHeatmapSize = 1024;

// Converts text to an integer in [low, high]. Returns false otherwise.
bool ParseInt(const char* text, int low, int high, int* value) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') return false;
  if (parsed < low || parsed > high) return false;
  *value = static_cast<int>(parsed);
  return true;
}

// Checks rules that involve more than one option.
bool Validate(const Options& options) {
  if (options.mode != "matmul" && options.mode != "attention" &&
      options.mode != "all") {
    std::fprintf(stderr, "--mode must be matmul, attention or all\n");
    return false;
  }
  if (options.tile != 8 && options.tile != 16 && options.tile != 32) {
    std::fprintf(stderr, "--tile must be 8, 16 or 32\n");
    return false;
  }
  if (options.d % 32 != 0) {
    std::fprintf(stderr, "--d must be 32, 64, 96 or 128\n");
    return false;
  }
  if (!options.heatmap_path.empty() && options.n > kMaxHeatmapSize) {
    std::fprintf(stderr, "--heatmap needs --n <= %d\n", kMaxHeatmapSize);
    return false;
  }
  if (!options.heatmap_path.empty() && options.mode == "matmul") {
    std::fprintf(stderr, "--heatmap needs --mode attention or all\n");
    return false;
  }
  return true;
}

}  // namespace

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "  --mode M        matmul | attention | all        (default all)\n"
      "  --n N           matrix size / sequence length   (default 1024)\n"
      "  --d D           embedding size: 32,64,96,128    (default 64)\n"
      "  --tile T        matmul tile width: 8,16,32      (default 16)\n"
      "  --repeats R     timed runs, median reported     (default 5)\n"
      "  --cpu-limit L   skip CPU reference when n > L   (default 4096)\n"
      "  --period P      distinct tokens in the sequence (default 16)\n"
      "  --seed S        random seed                     (default 42)\n"
      "  --no-causal     let tokens attend to the future\n"
      "  --csv FILE      append timing results to FILE\n"
      "  --heatmap FILE  save attention weights as BMP   (n <= 1024)\n"
      "  --help          show this text\n",
      program);
}

ParseStatus ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") return ParseStatus::kHelp;
    if (flag == "--no-causal") {
      options->causal = false;
      continue;
    }
    // Every remaining flag takes exactly one value.
    if (i + 1 >= argc) {
      std::fprintf(stderr, "Missing value or unknown flag: %s\n", argv[i]);
      return ParseStatus::kError;
    }
    const char* value = argv[++i];
    bool ok = true;
    if (flag == "--mode") {
      options->mode = value;
    } else if (flag == "--n") {
      ok = ParseInt(value, 1, kMaxSize, &options->n);
    } else if (flag == "--d") {
      ok = ParseInt(value, 32, 128, &options->d);
    } else if (flag == "--tile") {
      ok = ParseInt(value, 8, 32, &options->tile);
    } else if (flag == "--repeats") {
      ok = ParseInt(value, 1, kMaxRepeats, &options->repeats);
    } else if (flag == "--cpu-limit") {
      ok = ParseInt(value, 0, kMaxSize, &options->cpu_limit);
    } else if (flag == "--period") {
      ok = ParseInt(value, 1, kMaxSize, &options->period);
    } else if (flag == "--seed") {
      int seed = 0;
      ok = ParseInt(value, 0, 2147483647, &seed);
      options->seed = static_cast<unsigned int>(seed);
    } else if (flag == "--csv") {
      options->csv_path = value;
    } else if (flag == "--heatmap") {
      options->heatmap_path = value;
    } else {
      std::fprintf(stderr, "Unknown flag: %s\n", flag.c_str());
      return ParseStatus::kError;
    }
    if (!ok) {
      std::fprintf(stderr, "Invalid value for %s: %s\n", flag.c_str(), value);
      return ParseStatus::kError;
    }
  }
  return Validate(*options) ? ParseStatus::kOk : ParseStatus::kError;
}

}  // namespace miniattn
