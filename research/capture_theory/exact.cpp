// Exhaustive one-turn max. All legal actions including every opponent removal are tried.
// No network, bit-mask packer, pruning, or transposition table.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../cpp/game.hpp"
namespace py=pybind11;
using namespace cg;
int descend(const GameState& s, uint64_t& edges, uint64_t& leaves, std::vector<int>& line) {
    int depth=s.total_captures;
    if(s.done){ ++leaves; return depth; }
    std::vector<int> legal;
    s.legal_actions(legal);
    for(int a:legal){
        GameState t(s);
        t.step(a); ++edges;
        if(t.to_play!=s.to_play) { ++leaves; continue; }
        std::vector<int> tail;
        int d=descend(t,edges,leaves,tail);
        if(d>depth){
            line.assign(1,a);line.insert(line.end(),tail.begin(),tail.end());depth=d;
        }
    }
    return depth;
}
py::tuple brute(GameState s){
    if(s.phase!=PHASE_PLACE || s.done) throw std::invalid_argument("place root required");
    std::vector<int> pv;
    uint64_t edges=0,leaves=0;
    int max=descend(s,edges,leaves,pv)-s.total_captures;
    return py::make_tuple(max,edges,leaves,pv);
}
PYBIND11_MODULE(_exact,m){ m.def("brute",&brute); }
