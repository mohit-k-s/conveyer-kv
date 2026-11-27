CXX      := clang++
CXXFLAGS := -O3 -std=c++20 -mcpu=native -Wall -Wextra -Werror
ZMQ_CFLAGS := $(shell pkg-config --cflags libzmq 2>/dev/null)
ZMQ_LIBS   := $(shell pkg-config --libs libzmq 2>/dev/null)

BUILD := build

.PHONY: all verify bench bench-zmq bench-kv bench-decode clean

all: $(BUILD)/formal_verification $(BUILD)/disaggregated_kv_bench $(BUILD)/paged_decode_bench $(BUILD)/head_to_head_zmq

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/formal_verification: benchmarks/formal_verification.cpp include/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/disaggregated_kv_bench: benchmarks/disaggregated_kv_bench.cpp include/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/paged_decode_bench: benchmarks/paged_decode_bench.cpp include/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/head_to_head_zmq: benchmarks/head_to_head_zmq.cpp include/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(ZMQ_CFLAGS) $< $(ZMQ_LIBS) -o $@

verify: $(BUILD)/formal_verification
	./$(BUILD)/formal_verification
	python3 formal/model_check_kv.py

bench-zmq: $(BUILD)/head_to_head_zmq
	./$(BUILD)/head_to_head_zmq

bench-kv: $(BUILD)/disaggregated_kv_bench
	./$(BUILD)/disaggregated_kv_bench

bench-decode: $(BUILD)/paged_decode_bench
	./$(BUILD)/paged_decode_bench

bench: verify bench-zmq bench-decode

bench-cuda: benchmarks/h100_disaggregated_kv.cu include/cuda_kv_slab.cuh include/conveyor_ring.hpp include/kv_layout.hpp | $(BUILD)
	nvcc -O3 -std=c++20 $< -o $(BUILD)/h100_disaggregated_kv
	./$(BUILD)/h100_disaggregated_kv

clean:
	rm -rf $(BUILD)
