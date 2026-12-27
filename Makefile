CXX ?= g++
BIN_DIR := build/bin

CXXFLAGS_SEARCH := -O3 -march=native -std=c++20 -fopenmp -pthread \
	-DNO_EXT_PACKER -DUSE_REAL_PACK_SA48 -DWITH_PACK_SA48 -DPACK_SA_48_LIB_ONLY \
	-Icpp/dag_optimizer -Icpp/common
CXXFLAGS_INITIAL := -O3 -march=native -DNDEBUG -std=c++20 -fopenmp -Wno-unused-function \
	-Icpp/initial_solver
CXXFLAGS_COMPACTOR := -O3 -march=native -std=c++17 -fopenmp \
	-Icpp/dag_optimizer -Icpp/register_compactor
CXXFLAGS_TEST := -O2 -std=c++20 -Icpp/dag_optimizer -Icpp/common

TARGETS := \
	$(BIN_DIR)/optimize_dag_search \
	$(BIN_DIR)/generate_initial_solutions \
	$(BIN_DIR)/compact_registers \
	$(BIN_DIR)/run_ablation_benchmark

.PHONY: all test test-cpp clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/optimize_dag_search: $(BIN_DIR) cpp/cli/optimize_dag_search.cpp cpp/register_compactor/sa_register_scheduler.cpp $(wildcard cpp/common/*.hpp) $(wildcard cpp/dag_optimizer/*.hpp)
	$(CXX) $(CXXFLAGS_SEARCH) cpp/cli/optimize_dag_search.cpp cpp/register_compactor/sa_register_scheduler.cpp -o $@

$(BIN_DIR)/generate_initial_solutions: $(BIN_DIR) cpp/cli/generate_initial_solutions.cpp $(wildcard cpp/initial_solver/*.hpp)
	$(CXX) $(CXXFLAGS_INITIAL) cpp/cli/generate_initial_solutions.cpp -o $@

$(BIN_DIR)/compact_registers: $(BIN_DIR) cpp/cli/compact_registers.cpp $(wildcard cpp/dag_optimizer/*.hpp) $(wildcard cpp/register_compactor/*.hpp)
	$(CXX) $(CXXFLAGS_COMPACTOR) cpp/cli/compact_registers.cpp -o $@

$(BIN_DIR)/run_ablation_benchmark: $(BIN_DIR) cpp/cli/run_ablation_benchmark.cpp $(wildcard cpp/dag_optimizer/*.hpp) $(wildcard cpp/register_compactor/*.hpp)
	$(CXX) $(CXXFLAGS_COMPACTOR) cpp/cli/run_ablation_benchmark.cpp -o $@

$(BIN_DIR)/test_cpu_oracle: $(BIN_DIR) tests/cpp/test_cpu_oracle.cpp cpp/dag_optimizer/cpu_oracle.hpp cpp/dag_optimizer/cpu_packer_fallback.hpp
	$(CXX) $(CXXFLAGS_TEST) tests/cpp/test_cpu_oracle.cpp -o $@

test-cpp: $(BIN_DIR)/test_cpu_oracle
	./$(BIN_DIR)/test_cpu_oracle

test: all test-cpp
	PYTHONPATH=python python3 -m unittest discover -s tests/python -v

clean:
	rm -rf build
