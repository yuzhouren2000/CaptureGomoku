// Exact strategies for a one-stone change. No search score or model is consulted.
// Exhaust all replies against a fixed strategy, using the original C++ game rules.
#include "../../cpp/game.hpp"
#include <iostream>
#include <utility>
#include <cassert>
using namespace cg;
using Pairs=std::vector<std::pair<int,int>>;
static Pairs initial={{44,47},{27,34},{14,22},{26,38},{23,25},{18,32},{36,42},{35,37}};
static Pairs after={{9,11},{25,33},{14,15},{21,35},{18,32},{23,39},{37,38},{20,26},{13,34},{41,48}};

uint64_t prove(const GameState& s,const Pairs& pairs,int guard){
    assert(s.to_play==-guard && !s.done && s.phase==PHASE_PLACE);
    std::vector<int> legal;
    s.legal_actions(legal);
    uint64_t leaves=0;
    for(int a:legal){
        GameState t=s;
        t.step(a);
        assert(!t.done && t.phase==PHASE_PLACE && t.to_play==guard);
        int b=-1;
        for(auto [x,y]:pairs){
            if(s.board[x] || s.board[y]) continue;
            if(a==x){b=y;break;}
            if(a==y){b=x;break;}
            if(b==-1)b=x;
        }
        assert(b>=0 && !t.board[b]);
        t.step(b);
        assert(t.phase==PHASE_PLACE && t.to_play==-guard);
        if(t.done){
            assert(t.term_reason==TERM_RESERVE_EXHAUSTED && t.winner==guard);
            ++leaves;
        }else leaves+=prove(t,pairs,guard);
    }
    assert(leaves>0);
    return leaves;
}

GameState start(int stone){
    GameState s(7,17,17);
    for(int a:{0,1,2,5,3,8,4,10,19,12,20,16,29,17,30,28,41,31,46,40,stone,43})s.step(a);
    assert(s.to_play==BLACK && s.reserve_black==6 && s.reserve_white==6 && s.total_captures==0);
    return s;
}

int main(){
    auto loss=prove(start(45),initial,WHITE);
    GameState s=start(27);
    s.step(34);  // G5
    assert(s.to_play==WHITE);
    std::vector<int> replies;
    s.legal_actions(replies);
    assert(replies.size()==26);
    GameState common=s;
    for(int a:replies){
        GameState t=s;
        t.step(a);
        assert(t.to_play==BLACK && t.phase==PHASE_PLACE);
        t.step(a==13?48:13);  // G7 if G2 was blocked
        assert(t.phase==PHASE_REMOVE);
        t.step(a);
        assert(t.phase==PHASE_PLACE && t.to_play==BLACK);
        t.step(24); // D4
        assert(t.phase==PHASE_PLACE && t.to_play==WHITE && !t.done);
        assert(t.reserve_black==8 && t.reserve_white==5 && t.total_captures==1);
        if(a==replies.front())common=t;
        // Replay is independent of the previous white response after removal.
        assert(t.board==common.board && t.on_board_black==common.on_board_black &&
               t.on_board_white==common.on_board_white && t.last_place_idx==common.last_place_idx);
    }
    auto win=prove(common,after,BLACK);
    std::cout<<"White win, D7: "<<loss<<" leaves. Black win, G4: "
             <<replies.size()<<" replies -> one board, "<<win<<" leaves.\n";
}
