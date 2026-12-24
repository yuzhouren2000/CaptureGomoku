// Check the denial solver against the full game action tree, without packing,
// support/deletion sets or move ordering. Quiet plays block only their square.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <set>
#include "../../cpp/game.hpp"
namespace py=pybind11;
using namespace cg;
void check(const GameState& s,int offset,uint64_t& edges,uint64_t& leaves,
           std::set<int>& feasible) {
    std::vector<int> legal;
    s.legal_actions(legal);
    int enemy_count=0, gap=-1;
    if(s.phase==PHASE_PLACE){
        for(int a:legal){
            int r=a/s.n,c=a%s.n;
            for(auto d: AXES) {
                if(s.count_dir(r,c,d[0],d[1],-s.to_play)+
                   s.count_dir(r,c,-d[0],-d[1],-s.to_play)>=4){
                    ++enemy_count; gap=a; break;
                }
            }
        }
    }
    for(int a:legal) {
        GameState t(s);
        t.step(a);++edges;
        if(t.done) throw std::runtime_error("unexpected terminal");
        if(t.to_play!=s.to_play) {
            ++leaves;
            if(t.get_reserve(s.to_play)>0 && enemy_count-int(a==gap)==0)
                feasible.insert(t.total_captures-offset);
        } else check(t,offset,edges,leaves,feasible);
    }
}
py::tuple brute(GameState s){
    if(s.phase!=PHASE_PLACE || s.done || s.get_reserve(-s.to_play)!=1)
        throw std::runtime_error("need opposing last-stone root");
    uint64_t edges=0,leaves=0;
    std::set<int> feasible;
    check(s,s.total_captures,edges,leaves,feasible);
    return py::make_tuple(feasible,edges,leaves);
}
PYBIND11_MODULE(_checkturn,m){ m.def("brute",&brute); }
