# Build file for cuda-mini-attention. Override any variable on the command
# line, for example: make NVCC=/usr/local/cuda/bin/nvcc
NVCC     ?= nvcc
STD      ?= c++14
CXXFLAGS := -O3 -std=$(STD) -Isrc

BUILD  := build
TARGET := $(BUILD)/mini_attention
OBJS   := $(BUILD)/main.o $(BUILD)/options.o $(BUILD)/utils.o \
          $(BUILD)/cpu_reference.o $(BUILD)/gpu_kernels.o
HDRS   := $(wildcard src/*.h)

.PHONY: all run test artifacts clean

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cc $(HDRS) | $(BUILD)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cu $(HDRS) | $(BUILD)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) $(OBJS) -o $@

run: $(TARGET)
	./$(TARGET)

test: $(TARGET)
	sh scripts/test.sh

artifacts: $(TARGET)
	sh scripts/collect_artifacts.sh

clean:
	rm -rf $(BUILD) artifacts artifacts.tar.gz
