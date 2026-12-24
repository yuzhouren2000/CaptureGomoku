// Independent verification from the original GameState. No use of the graph builder,
// packing solver or neural network. Inspect the first empty in each direction from
// a new stone. Any fresh five can only have its missing point at one of these cells.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../cpp/game.hpp"
#include <map>
#include <set>
#include <stdexcept>
namespace py=pybind11;
using namespace cg;
using Answers=std::map<int,std::vector<int>>;
static void require(bool x) {if(!x)throw std::runtime_error("invalid three-stone proof");}
static bool hole(const GameState& s,int x,int p) {
    if(s.board[x]!=EMPTY)return false;
    int y=x/s.n,c=x%s.n;
    for(auto a:AXES){
        if(s.count_dir(y,c,a[0],a[1],p)+s.count_dir(y,c,-a[0],-a[1],p)>=4)return true;
    }
    return false;
}
static int total(const GameState& s,int p){
    int count=0;
    for(int a=0;a<s.n*s.n;++a)if(hole(s,a,p))++count;
    return count;
}
struct Holes {
    int count=0,one=-1;
    bool covered(int a) const {return !count || (count==1 && one==a);}
};
static Holes newHoles(const GameState& s,int x){
    int p=s.board[x]; require(p!=0);
    Holes out;
    for(auto a: AXES){
        int y=x/s.n,c=x%s.n,dy=a[0],dc=a[1];
        int b=s.count_dir(y,c,dy,dc,p),f=s.count_dir(y,c,-dy,-dc,p);
        if(b+f>=4)throw std::logic_error("score instead of a pass");
        for(int sign:{-1,1}){
            int d=sign*((sign>0?b:f)+1);
            int r=y+d*dy,k=c+d*dc;
            if(r<0||k<0||r>=s.n||k>=s.n||s.board[r*s.n+k]!=EMPTY)continue;
            if(1+b+f+s.count_dir(r,k,sign*dy,sign*dc,p)>=4){
                out.one=r*s.n+k;out.count++;
            }
        }
    }
    return out;
}
static GameState place(const GameState& s,int a){
    GameState t=s;t.step(a);require(!t.done&&t.to_play==-s.to_play&&t.phase==PHASE_PLACE);return t;
}
static void denied(const GameState& s,int loser){
    require(!s.done && s.to_play==loser && s.phase==PHASE_PLACE);
    require(s.get_reserve(loser)==1 && s.get_reserve(-loser)>=1 && total(s,loser)==0);
}
static py::tuple objective(const GameState& s,const std::map<int,std::pair<int,Answers>>& proof){
    int p=s.to_play,nn=s.n*s.n;
    require(s.get_reserve(p)==3 && s.get_reserve(-p)==3 && !total(s,p) && !total(s,-p));
    std::vector<int> race;
    uint64_t xs=0,ys=0,zs=0,defences=0,extras=0,checks=0;
    for(int x=0;x<nn;x++){
        if(s.board[x]!=EMPTY)continue;
        ++xs; auto t=place(s,x);
        auto hx=newHoles(t,x);
        require(hx.count==total(t,p));
        bool force=true;
        // First-collection objective only. Exit at the first refutation.
        for(int y=0;y<nn && force;y++){
            if(t.board[y]!=EMPTY||!hx.covered(y))continue;
            ++ys;auto u=place(t,y);auto hy=newHoles(u,y);
            force=false;
            for(int z=0;z<nn;z++){
                if(u.board[z]!=EMPTY||!hy.covered(z))continue;
                ++zs;auto v=place(u,z);
                if(newHoles(v,z).count>=2){force=true;break;}
            }
        }
        if(force)race.push_back(x);
        if(!proof.count(x))continue;
        require(!force);
        const int y=proof.at(x).first;
        const Answers& special=proof.at(x).second;
        auto u=place(t,y);require(!total(u,p));
        for(int z=0;z<nn;z++){
            if(u.board[z]!=EMPTY)continue;
            ++defences;auto v=place(u,z);
            if(special.count(z)){
                ++extras;
                for(int a:special.at(z)){require(v.to_play==-p);v.step(a);}
                denied(v,p);
            }else{
                const auto h=newHoles(v,z);
                require(h.count<=1);
                int w=h.count?h.one:0;
                if(!h.count)while(w<nn&&(v.board[w]!=EMPTY||hole(v,w,-p)))++w;
                require(w<nn);
                auto other=place(v,w);
                require(other.get_reserve(p)==1 && other.get_reserve(-p)>0);
                // The quiet response erases the only gap. Test this with an
                // additional full-board scan, independent of newHoles.
                require(total(other,p)==0);++checks;
            }
        }
    }
    return py::make_tuple(race,xs,ys,zs,defences,extras,checks);
}
static py::tuple finish(const GameState& s,const Answers& replies) {
    // Attacker just placed a stone. Defender has two or three left and cannot take.
    const int p=-s.to_play;
    require(!s.done&&s.phase==PHASE_PLACE&&total(s,-p)==0);
    const bool quick=s.get_reserve(-p)==3;
    require(quick||s.get_reserve(-p)==2);
    std::set<int> checked;
    std::vector<int> missing;int count=0,followed=0;
    std::vector<int> legal;s.legal_actions(legal);
    for(int y:legal) {
        int first=-1;
        for(const auto& it:replies)if(it.first!=y){first=it.first;break;}
        if(first<0){missing.push_back(y);continue;}
        ++count;
        auto t=place(s,y);
        require(hole(t,first,p));
        const auto& moves=replies.at(first);
        require(moves[0]==first);
        for(int a:moves){
            require(t.to_play==p && !t.done);
            t.step(a<0?y:a);
        }
        if(!quick){denied(t,-p);continue;}
        require(!t.done&&t.phase==PHASE_PLACE&&t.to_play==-p&&t.get_reserve(-p)==2);
        require(total(t,-p)==0 && t.get_reserve(p)>=2);
        // Also check every possible quiet response for the two-stone continuation.
        std::vector<int> legal2;t.legal_actions(legal2);
        for(int z:legal2){
            auto v=place(t,z);
            auto h=newHoles(v,z);require(h.count<=1);
            int w=h.count?h.one:0;
            if(!h.count)while(w<v.n*v.n&&(v.board[w]!=EMPTY||hole(v,w,p)))++w;
            require(w<v.n*v.n);
            auto u=place(v,w);
            denied(u,-p);++followed;
        }
    }
    return py::make_tuple(missing,count,followed);
}
PYBIND11_MODULE(_checkthird,m){
    m.def("objective",&objective);m.def("finish",&finish);
}
