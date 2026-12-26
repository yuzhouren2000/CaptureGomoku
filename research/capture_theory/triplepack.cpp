// Maximum number of disjoint triples drawn from at most 63 friendly stones.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <unordered_map>
#include <algorithm>
#include <vector>
#include <stdexcept>

using Mask=uint64_t;
struct Packing {
    std::array<std::vector<Mask>,64> by;
    std::unordered_map<Mask,int> memo;

    int solve(Mask active){
        if(!active)return 0;
        auto cached=memo.find(active);
        if(cached!=memo.end())return cached->second;
        int min_deg=100000,pivot=-1;
        Mask comp=0,visit=active&-active;
        while(visit){
            int i=__builtin_ctzll(visit);
            Mask bit=Mask(1)<<i;
            visit^=bit;
            comp|=bit;
            int deg=0;
            for(auto edge:by[i])if(!(edge&~active)){
                ++deg;
                visit|=edge&~comp;
            }
            if(deg<min_deg){min_deg=deg;pivot=i;}
        }
        if(comp!=active)return memo[active]=solve(comp)+solve(active^comp);
        if(pivot<0||min_deg==0)return 0;
        int top=__builtin_popcountll(active)/3;
        int best=0;
        for(auto edge:by[pivot])if(!(edge&~active)){
            best=std::max(best,1+solve(active^edge));
            if(best==top)break;
        }
        if(best<top)best=std::max(best,solve(active^(Mask(1)<<pivot)));
        return memo[active]=best;
    }
    int run(const std::vector<Mask>& edges){
        Mask all=0;
        for(auto edge:edges){
            if(__builtin_popcountll(edge)!=3)throw std::invalid_argument("not a triple");
            all|=edge;
            for(Mask bits=edge;bits;bits&=bits-1)by[__builtin_ctzll(bits)].push_back(edge);
        }
        return solve(all);
    }
};

PYBIND11_MODULE(_triplepack,m){
    m.def("solve",[](const std::vector<Mask>& edges){return Packing().run(edges);});
}
