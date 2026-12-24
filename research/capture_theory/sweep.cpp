// Enumerate removal sets for a fixed residue of the collecting player's old stones.
// A surviving enemy four has its original gap. A quiet move can cover at most one.
#include <cstdint>
#include <vector>
#include <map>
#include <functional>
#include <stdexcept>
#include <utility>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using Mask=uint64_t;
py::tuple sweep(int stones,int k,std::vector<std::pair<Mask,int>> threats,std::vector<Mask> required) {
    if(stones>62 || k>stones || k<0) throw std::runtime_error("bad stone count");
    std::map<int,std::vector<Mask>> rows;
    for(auto p:threats) rows[p.second].push_back(p.first);
    std::vector<std::pair<int,std::vector<Mask>>> groups(rows.begin(),rows.end());
    uint64_t n=0;
    std::vector<std::pair<Mask,int>> good;
    std::function<void(Mask,int,int)> go;
    go=[&](Mask d,int start,int remain) {
        if(remain) {
            for(int i=start;i<=stones-remain;++i) go(d|(1ULL<<i),i+1,remain-1);
        } else {
            for(Mask req:required) if(!(d&req)) return;
            ++n;
            int hole=-1;
            for(const auto& pair:groups) {
                for(Mask mask:pair.second) if((mask&d)==0) {
                    if(hole!=-1) return;
                    hole=pair.first;
                    break;
                }
            }
            good.emplace_back(d,hole);
        }
    };
    go(0,0,k);
    return py::make_tuple(n,good);
}
PYBIND11_MODULE(_sweep,m){m.def("sweep",&sweep);}
