// Prove a bounded defence by using ONLY quiet black replies. A failure of this
// restricted search does not refute anything. With one stone remaining and no
// scoring opportunity, White loses by exhaustion because Black has several left.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <cstdint>
namespace py=pybind11;
using U=uint64_t;
using Row=std::array<U,5>;
using Vec=std::vector<Row>;
struct Defender {
    int n; U all;
    std::vector<U> lines;
    std::vector<std::vector<U>> through;
    uint64_t count=0;
    std::array<U,7> verified{};
    std::array<U,7> forced{};
    Defender(int size):n(size),all((U(1)<<(n*n))-1),through(n*n) {
        for(auto d:std::array<std::pair<int,int>,4>{{{0,1},{1,0},{1,1},{1,-1}}})
        for(int r=0;r<n;++r) for(int c=0;c<n;++c) {
            if(r+4*d.first>=n || c+4*d.second>=n || c+4*d.second<0)continue;
            U mask=0;
            for(int i=0;i<5;++i) mask|=U(1)<<((r+d.first*i)*n+c+d.second*i);
            lines.push_back(mask);
            for(U m=mask;m;m&=m-1)through[__builtin_ctzll(m)].push_back(mask);
        }
    }
    inline U threats(U a,U b)const {
        U result=0;
        for(U w:lines) if(!(w&b) && __builtin_popcountll(w&a)==4)result|=w&~a;
        return result;
    }
    // At entry, White has no immediate win and has k placements left.
    bool prove(U w,U b,int k,Vec& out) {
        if(++count>200000000)throw std::runtime_error("proof too large");
        U occupied=w|b, avoid=threats(b,w);
        for(U m=all^occupied;m;m&=m-1){
            int a=__builtin_ctzll(m);
            U x=w|(U(1)<<a), free=all^(x|b);
            U target=0;
            for(U z:through[a]) if(!(z&b)&&__builtin_popcountll(z&x)==4) target|=z&~x;
            if(target&(target-1))return false;
            U allow=(target?target:free)&~avoid;
            if(!allow)return false;
            ++verified[k];
            if(target)++forced[k];
            if(k==2)continue;
            int score[49]={};
            if(!target) {
                for(U z:lines) if(!(z&b)){
                    int ns=__builtin_popcountll(z&x);
                    int value=(ns==3?200:(ns==2?12:(ns==1?2:1)));
                    for(U e=z&free;e;e&=e-1)score[__builtin_ctzll(e)]+=value;
                }
            }
            bool found=false;int rank=0;
            while(allow){
                int choice=-1;
                for(U e=allow;e;e&=e-1) {
                    int j=__builtin_ctzll(e);
                    if(choice<0||score[j]>score[choice])choice=j;
                }
                U y=b|(U(1)<<choice);
                auto holdv=verified, holdf=forced;
                size_t before=out.size();
                if(prove(x,y,k-1,out)){
                    if(rank>0)out.push_back(Row{w,b,U(k),U(a),U(choice)});
                    found=true;break;
                }
                verified=holdv;forced=holdf;
                out.resize(before);
                allow^=U(1)<<choice; ++rank;
            }
            if(!found)return false;
        }
        return true;
    }
};
py::tuple defend(int n,U w,U b,int k){
    if(n>7||n<5||k<2||k>6)throw std::runtime_error("range");
    Defender p(n);Vec out;
    if((w&b)||((w|b)&~p.all)||p.threats(w,b))throw std::runtime_error("bad root");
    bool ok=p.prove(w,b,k,out);
    return py::make_tuple(ok,p.count,p.verified,p.forced,out);
}
PYBIND11_MODULE(_quiet,m){m.def("defend",&defend);}
