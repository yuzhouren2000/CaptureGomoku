// Independent verification of fixed quiet defences in both 7x7 studies.
// No packing, game-tree pruning, neural network, transposition or memoization.
// Every legal attacking move is played by the repository's C++ game engine.
#include <array>
#include <vector>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../../cpp/game.hpp"
using namespace cg;
namespace py=pybind11;
using Counts=std::array<uint64_t,6>;

struct Proof {
    Counts white{}, black{}, blocks{};
    std::vector<std::array<int,5>> windows;
    int attack,guard,lead;
    Proof(const GameState& s):attack(s.to_play),guard(-s.to_play),lead(s.get_reserve(guard)-s.get_reserve(attack)) {
        for(int a=0;a<49;++a)for(auto d: AXES){
            int r=a/7+4*d[0], c=a%7+4*d[1];
            if(r<0||r>=7||c<0||c>=7)continue;
            std::array<int,5> w;
            for(int j=0;j<5;++j)w[j]=a+j*(7*d[0]+d[1]);
            windows.push_back(w);
        }
        if(windows.size()!=60)throw std::runtime_error("window count");
    }
    void defend(const GameState& s){
        if(s.to_play!=attack||s.done||s.phase!=PHASE_PLACE||s.get_reserve(attack)+lead!=s.get_reserve(guard))
            throw std::runtime_error("unexpected study state");
        const int k=s.get_reserve(attack);
        std::vector<int> legal;
        s.legal_actions(legal);
        for(int a:legal) {
            GameState t(s);t.step(a);++white[k];
            if(t.to_play!=guard||t.done)throw std::runtime_error("attacker can escape");
            if(k==1) {
                // The last quiet attack leaves the defender on move.
                // Exhibit a winning reply for every such position.
                bool ended=false;
                for(int x:legal)if(x!=a){
                    GameState u(t);u.step(x);
                    if(u.done && u.winner==guard && u.term_reason==TERM_RESERVE_EXHAUSTED){
                        ended=true;++black[1];break;
                    }
                }
                if(!ended)throw std::runtime_error("no quiet finish");
                continue;
            }
            int target=-1, points[49]={};
            for(const auto& w:windows){
                int occupants=0,h=-1;bool open=true;
                for(int i:w){
                    if(t.board[i]==guard){open=false;break;}
                    if(t.board[i]==attack)++occupants;else h=i;
                }
                if(!open)continue;
                if(occupants==4) {
                    if(target>=0 && target!=h)throw std::runtime_error("double threat");
                    target=h;
                }else if(k>=3){
                    const int weight[4]={1,2,12,200};
                    for(int i:w)points[i]+=weight[occupants];
                }
            }
            bool found=false;
            while(!found){
                int pick=-1;
                for(int x:legal)if(x!=a && (target<0||x==target) && points[x]>=0)
                    if(pick<0||points[x]>points[pick])pick=x;
                if(pick<0)throw std::runtime_error("no quiet defence");
                GameState u(t);u.step(pick);
                if(u.to_play==attack){
                    ++black[k];
                    if(target>=0)++blocks[k];
                    defend(u);found=true;
                } else points[pick]=-1;
            }
        }
    }
};
py::tuple verify(GameState s){
    if(s.n!=7||s.get_reserve(s.to_play)<1||s.get_reserve(s.to_play)>5||s.get_reserve(-s.to_play)!=8)
        throw std::runtime_error("bad board");
    Proof p(s);p.defend(s);
    return py::make_tuple(p.white,p.black,p.blocks);
}
PYBIND11_MODULE(_verifyquiet,m){m.def("verify",&verify);}
