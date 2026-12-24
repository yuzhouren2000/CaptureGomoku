CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -shared -fPIC -pthread -I.

all: libcg_mcts.so

libcg_mcts.so: cg_mcts_capi.cpp cg_mcts_engine.hpp cg_engine.hpp fast_features.hpp gomoku_patterns.hpp ntuple_lut.hpp gbdt_eval.hpp gbdt_policy.hpp gbdt_remove_policy.hpp
	$(CXX) $(CXXFLAGS) -o $@ cg_mcts_capi.cpp

clean:
	rm -f libcg_mcts.so
