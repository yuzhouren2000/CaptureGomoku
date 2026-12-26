// Play both moves for every pair. Recompute Q from the board by direct search.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../cpp/game.hpp"
using namespace cg;
using Mask=uint64_t;

int best(const std::vector<Mask>& windows,int j,Mask used){
    int k=0;
    for(int i=j;i<int(windows.size());++i)if(!(windows[i]&used))
        k=std::max(k,1+best(windows,i+1,used|windows[i]));
    return k;
}

int total(const GameState& s,int p,const std::vector<std::array<int,5>>& lines){
    Mask tags[225]={};
    int count=0;
    for(int i=0;i<s.n*s.n;i++)if(s.board[i]==p)tags[i]=Mask(1)<<count++;
    std::vector<Mask> cards;
    for(auto w:lines){
        Mask active=tags[w[0]]|tags[w[1]]|tags[w[2]]|tags[w[3]]|tags[w[4]];
        if(__builtin_popcountll(active)==4)cards.push_back(active);
    }
    return best(cards,0,0);
}

int verify(const GameState& s,const std::vector<int>& A,const std::vector<int>& B){
    std::vector<std::array<int,5>> lines;
    int n=s.n;
    if(n>15||s.init_reserve_black>63||s.init_reserve_white>63)
        throw std::invalid_argument("position outside test bounds");
    for(int a=0;a<n*n;a++)for(auto axis:AXES){
        int row=a/n+4*axis[0], col=a%n+4*axis[1];
        if(row<0||row>=n||col<0||col>=n)continue;
        int d=n*axis[0]+axis[1];
        lines.push_back({a,a+d,a+2*d,a+3*d,a+4*d});
    }
    int b=total(s,BLACK,lines),w=total(s,WHITE,lines),count=0;
    std::vector<int> xs,ys;
    s.legal_actions(xs);
    for(int x:xs){
        GameState t=s;
        t.step(x);
        if(t.done||t.to_play!=WHITE)throw std::runtime_error("not quiet");
        t.legal_actions(ys);
        for(int y:ys){
            GameState u=t;
            u.step(y);
            if(u.done||u.to_play!=BLACK)throw std::runtime_error("not quiet");
            if(total(u,BLACK,lines)!=b+A[x] || total(u,WHITE,lines)!=w+B[y])
                throw std::runtime_error("counterexample to growth rule");
            ++count;
        }
    }
    return count;
}
PYBIND11_MODULE(_checkgrowth,m){m.def("verify",&verify);}
