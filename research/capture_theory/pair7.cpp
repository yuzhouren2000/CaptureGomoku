#ifdef NDEBUG
#error "proof checks require assertions"
#endif

#include <algorithm>
#include <array>
#include <string>
#include <map>
#include <tuple>
#include <vector>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <ctime>
#include <iomanip>
using namespace std;
using V=uint64_t;
using Pair=pair<int,int>;
static V all=(V(1)<<49)-1, cover, coord[49], cells[64], center;
static V b(int x){return V(1)<<x;}
static int pop(V v){return __builtin_popcountll(v);}
static int low(V v){return __builtin_ctzll(v);}
#define EACH(a,msk) for(V a##_mask=(msk),a;a##_mask&&((a=low(a##_mask)),true);a##_mask&=a##_mask-1)
static int lines=0;
static string name(int a){return string(1,'A'+a%7)+char('1'+a/7);}
static string print(V v){string r;EACH(x,v)r+=name(x);return r;}
static int id(string a){return (a[1]-'1')*7+(a[0]-'A');}
static V parse(string a){V p=0;for(int i=0;i<(int)a.size()-1;i+=2)p|=b(id(a.substr(i,2)));return p;}
V grp[28];int ng;
static V alive(V blocks) {V left=cover; EACH(x,blocks)left&=~coord[x];return left;}
static void init(){
    for(auto d:vector<Pair>{{0,1},{1,0},{1,1},{1,-1}}){
        map<int,V> cases;
        for(int y=0;y<7;y++)for(int x=0;x<7;x++){
            auto [dy,dx]=d;
            if(y+4*dy>=7||x+4*dx>=7||x+4*dx<0)continue;
            for(int j=0;j<5;j++){int q=(y+j*dy)*7+x+j*dx;coord[q]|=b(lines); cells[lines]|=b(q);}
            cases[y*dx-x*dy]|=b(lines);
            lines++;
        }
        for(auto [k,q]:cases)grp[ng++]=q;
    }
    assert(lines==60&&ng==24);
    for(int x=0;x<49;x++)if(abs(x/7-3)<=1||abs(x%7-3)<=1)center|=b(x);
    cover=(V(1)<<lines)-1;
}
static int random_n(mt19937_64& gen,int max){return gen()%max;}
int choose(V available,mt19937_64& gen){
    int k=random_n(gen,pop(available));
    EACH(x,available)if(k--==0)return x;
    abort();
}
#include <numeric>
#include <immintrin.h>
#include <chrono>
#include <bit>
#include <memory>
using clk=std::chrono::steady_clock;
struct Option{
    V used,safe,pairs[2];
    bool operator<(const Option& o)const {
        return tie(used,safe)<tie(o.used,o.safe);
    }
};
struct Category{
    vector<Option> v;
    V mandatory=all;
    int minCells=99, minCenter=99;
};
struct Group{
    V cells=0,ref;
    Category cat[8*128];
    void build(V mask){
        ref=mask;
        EACH(i,ref) cells|=::cells[i];
        vector<Option> candidates;
        EACH(x,cells)EACH(y,cells){
            if(x>=y || !(coord[x]&coord[y]&ref))continue;
            V left=b(x)|b(y);V shield=coord[x]&coord[y];
            candidates.push_back({left,shield,{left,0}});
            EACH(a,cells&~left)EACH(b1,cells&~left){
                if(a>=b1 || a<x || !(coord[a]&coord[b1]&ref))continue;
                V right=b(a)|b(b1); V other=coord[a]&coord[b1];
                if(!(other&~shield&ref)||!(shield&~other&ref))continue;
                candidates.push_back({left|right,shield|other,{left,right}});
            }
        }
        for(int m=1;m<(1<<pop(ref));m++){
            for(int t=0;t<(1<<pop(cells));t++){
                V empty=_pdep_u64(t,cells);
                V req=_pdep_u64(m,ref);
                auto &z=cat[128*m+t];
                for(int size:{2,4})for(auto v:candidates){
                    if(pop(v.used)!=size||v.used&~empty||req&~v.safe) continue;
                    bool redundant=false;
                    for(auto e:z.v)if(!(e.used&~v.used)){redundant=true;break;}
                    if(redundant)continue;
                    z.v.push_back(v);
                    z.mandatory&=v.used;
                    z.minCells=min(z.minCells,size); z.minCenter=min(z.minCenter,pop(v.used&center));
                }
                sort(z.v.begin(),z.v.end(),[](auto x,auto y){
                    // Prefer short pairs and groups with inexpensive peripheral endpoints.
                    int sx=pop(x.used)*10+pop(x.used&center), sy=pop(y.used)*10+pop(y.used&center);
                    if(sx!=sy)return sx<sy;
                    return x.used<y.used;
                });
            }
        }
    }
};
static Group groups[24];
void build(){init();for(int i=0;i<ng;i++)groups[i].build(grp[i]);}
struct Solver{
    int wleft=15,maxnodes=100,spent=0,limit=19,nodes=0;
    V active=0,unhit=0,free0=0,white=0,black=0,fixed=0;
    V solution[26]={};int goal[24];
    int zindex[24];int order[24];int numlines=0;
    bool final(V used,V guard){
        V rem=free0^used,forbid=0;
        while(guard){
            int q=-1,high=0;
            EACH(x,rem){
                int score=pop(guard&coord[x]);
                if(score>high){high=score;q=x;}
            }
            if(q<0||pop(forbid)>=limit)return false;
            forbid|=b(q);guard&=~coord[q];
        }
        fixed=forbid;
        return true;
    }
    bool run(V free,V guard,int depth,int np){
        if(++nodes>=maxnodes)return false;
        if(depth==numlines){
            solution[np]=0;
            return final(free0&~free,guard);
        }
        // Any sole remaining unpaired member of a vulnerable white segment must stay out of all pairs.
        V avoid=0;
        EACH(g,guard){
            V s=cells[g]&free;
            if(!s)return false;
            if(!(s&(s-1)))avoid|=s;
        }
        auto valid=free&~avoid;
        const Category* best=nullptr;
        int select=-1,mincost=1000,lb=0,lc=0;
        V mandatory=0;
        for(int j=depth;j<numlines;j++){
            int i=order[j];
            const Group& G=groups[i];
            const auto& cat=G.cat[zindex[i]+_pext_u64(valid,G.cells)];
            int n=cat.v.size();
            if(n==0||(cat.mandatory&mandatory))return false;
            mandatory|=cat.mandatory;
            lb+=cat.minCells;lc+=cat.minCenter;
            if(n<mincost){best=&cat;select=j;mincost=n;}
        }
        if(lb>pop(valid)||lc>pop(valid&center))return false;
        swap(order[depth],order[select]);
        for(const auto& opt:best->v){
            if(nodes>=maxnodes)break;
            if(opt.used&(mandatory&~best->mandatory))continue;
            solution[np]=opt.pairs[0];solution[np+1]=opt.pairs[1];
            if(run(free^opt.used,guard&~opt.safe,depth+1,np+1+(opt.pairs[1]!=0)))return true;
        }
        swap(order[depth],order[select]);
        return false;
    }
    bool test(V B,V W,int r=15,int cutoff=100){
        black=B;white=W;maxnodes=cutoff;nodes=0;
        active=alive(W);unhit=alive(B);free0=all&~(B|W);
        limit=49-2*r-pop(W)+pop(B);wleft=r-pop(B);
        if(wleft<5){
            EACH(g,active)if(pop(cells[g]&free0)>wleft)active^=b(g);
            EACH(g,unhit)if(pop(cells[g]&free0)>wleft)unhit^=b(g);
        }
        numlines=0;
        for(int i=0;i<ng;i++)if(active&grp[i]){
            order[numlines++]=i;
            zindex[i]=128*_pext_u64(active,grp[i]);
        }
        if(2*numlines>pop(free0))return false;
        return run(free0,unhit,0,0);
    }
    void show() const{
        V used=0;V guard=0;
        for(int i=0;i<24&&solution[i];i++){
            int x=low(solution[i]),y=low(solution[i]^b(x));
            assert(!((used|white|black)&solution[i]));used|=solution[i];
            cout<<name(x)<<"-"<<name(y)<<" ";
            guard|=coord[x]&coord[y];
        }
        assert(!(active&~guard));
        assert(!(unhit&~guard&alive(fixed)));
        assert(!(used&fixed));
        cout<<"ban="<<print(fixed)<<endl;
    }
};
vector<Pair> rank7(V B,V W,bool full=false){
    V free=all&~(B|W);V must=0,need=alive(W);
    int weight[50]={};
    static const int weights[6]={1,3,10,60,10000,20000};
    EACH(i,need){
        V cells0=cells[i]&free;
        int n=pop(cells0);
        if(n==0)return {};
        if(n==1)must|=cells0;
        EACH(q,cells0)weight[q]+=weights[5-n];
    }
    if(pop(must)>=2)return {};
    vector<Pair> rank;
    EACH(q,must?must:free){
        bool risk=false;EACH(l,coord[q])if(!(cells[l]&~(W|b(q)))){risk=true;break;}
        if(!risk)rank.emplace_back(-weight[q],q);
    }
    sort(rank.begin(),rank.end());return rank;
}

// Independent leaf check using plain set inclusion, no search heuristics.
static void check_leaf(V B, V W, int r, const Solver& c) {
    assert(!(B&W) && (pop(B)==pop(W)||pop(B)+1==pop(W)));
    V used=B|W|c.fixed;
    assert(!(c.fixed&(B|W)) && pop(c.fixed)<=49-2*r-pop(W)+pop(B));
    assert(!(used&~all));
    for(int i=0;c.solution[i];i++){
        V p=c.solution[i];
        assert(i<24 && pop(p)==2 && !(p&used) && !(p&~all));
        used|=p;
    }
    for(int j=0;j<60;j++){
        V line=cells[j];
        bool pair=false;
        for(int i=0;c.solution[i];i++)if(!(c.solution[i]&~line)){pair=true;break;}
        assert((line&W)||pair);
        assert((line&(B|c.fixed))||pair);
        assert((line&~B)&&(line&~W));
    }
}
unsigned long long counts[26],hit[26],tried[26],leaves[26],undo_[26],nw[26];
int R=15,cap=96,tries=12,look=1,rootdepth=1,nsteps=0,limit=1000000;
int maxdepth=7;
int seed=0;
int gate[26]={};
int maxban=0;
V smB[26],smW[26];
static auto starttime=clk::now();
static double secs(){return chrono::duration<double>(clk::now()-starttime).count();}
void stat(){
    cout<<setprecision(5)<<secs()<<"s steps="<<nsteps<<" forbid="<<maxban;
    for(int i=1;i<=R;i++){
        if(!counts[i])continue;
        cout<<" d"<<i<<"="<<hit[i]<<"/"<<counts[i]<<"("<<tried[i]<<":"<<undo_[i]<<")";
    }
    cout<<endl;
}
static auto tryNow(V B,V W,const vector<Pair>& rank,int count,int budget,bool log=false){
    Solver c;int d=pop(B);
    for(int i=0;i<min(count,(int)rank.size());i++){
        if(log)++tried[d];
        if(c.test(B,W|b(rank[i].second),R,budget)){
            if(log){
                check_leaf(B,W|b(rank[i].second),R,c);
                maxban=max(maxban,pop(c.fixed));
            }
            return i;
        }
    }
    return -1;
}
static int chooseW(V B,V W,const vector<Pair>& rank,int num){
    mt19937_64 rng(20261225+B+W);
    int top=1000,winner=0;
    for(int j=0;j<min(num,(int)rank.size());j++){
        V W1=W|b(rank[j].second);
        V empty=all^(B|W1);
        int fails=0;
        int n=pop(B)==2?18:10;
        while(empty&&n-->0){
            int a=choose(empty,rng);empty^=b(a);
            V B1=B|b(a);
            auto options=rank7(B1,W1);
            if(options.empty()){fails+=100;break;}
            if(tryNow(B1,W1,options,5,48)<0)fails++;
            if(fails>=top)break;
        }
        if(fails<top){top=fails;winner=j;if(!top)break;}
    }
    return winner;
}
bool solve(V B,V W,int force=-1){
    int d=pop(B);
    ++counts[d];smB[d]=B;smW[d]=W;
    ++nsteps;
    if(nsteps>limit)return false;
    if(nsteps%200000==0){stat();cout<<print(B)<<" "<<print(W)<<endl;}
    auto rank=rank7(B,W);
    if(rank.empty())return false;
    if(force>=0){assert(d==1 && force<49 && !(b(force)&(B|W)));rank={{0,force}};}
    if(d>=3-seed){
        int pick=tryNow(B,W,rank,tries,cap,true);
        if(pick>=0){++hit[d];return true;}
    }
    if(d==R)return true;
    if(d>=maxdepth)return false;
    if(d>=3-seed&&int(rank.size())>tries){
        vector<Pair> rest(rank.begin()+tries,rank.end());
        if(tryNow(B,W,rest,49,cap,true)>=0){++hit[d];return true;}
    }
    if(d==2-seed&&look>1&&rank.size()>1){
        int pick=chooseW(B,W,rank,look);
        swap(rank[0],rank[pick]);
    }
    int front=nsteps,cutoffs[]={20000000,20000000,480000,12000,1200,500,300,180,100,100,100};
    int maxch=0;
    for(auto [score,q]:rank){
        if(d>=2-seed&&(++maxch>16||nsteps-front>cutoffs[min(d+seed,10)]))break;

        V W1=W|b(q);
        assert(!(B&W1)&&pop(W1)==d+seed);
        for(int j=0;j<60;j++)assert((cells[j]&~B)&&(cells[j]&~W1));
        V checked=0;
        bool ok=true;
        V empty=all^(B|W1);
        int first=gate[d];
        if(empty&b(first)){
            checked|=b(first);
            if(!solve(B|b(first),W1))ok=false;
            empty^=b(first);
        }
        V hard=0;
        if(d>=3)EACH(g,alive(W1))if(pop(cells[g]&B)>=3)hard|=cells[g]&empty;
        if(ok)EACH(a,hard){
            checked|=b(a);
            if(!solve(B|b(a),W1)){
                gate[d]=a;
                ok=false;
                break;
            }
        }
        if(ok)EACH(a,empty&~hard){
            checked|=b(a);
            if(!solve(B|b(a),W1)){
                gate[d]=a;
                ok=false;
                break;
            }
        }
        if(nsteps>limit)return false;
        if(ok){assert(checked==(all&~(B|W1)));++leaves[d];nw[d]+=q;if(d<=rootdepth)cout<<print(B)<<"+"<<print(W)<<" -> "<<name(q)<<" "<<nsteps<<endl;return true;}
        ++undo_[d];
        if(d<=rootdepth){cout<<"redo "<<name(q)<<" "<<nsteps<<" ";stat();}
    }
    return false;
}
// B denotes the side moving first in each remaining round. For the
// second test group it is White and W is Black with the D4 stone.
int main(int argc,char**argv){
    assert(argc==10);
    build();
    V B=parse(argv[1]),W=parse(argv[2]);
    if(argc>4)look=atoi(argv[4]);
    if(argc>5)R=atoi(argv[5]);
    if(argc>6)limit=atoi(argv[6]);
    if(argc>7)tries=atoi(argv[7]);
    if(argc>8)cap=atoi(argv[8]);
    if(argc>9)maxdepth=atoi(argv[9]);
    seed=1+pop(W)-pop(B);
    rootdepth=pop(B);
    assert((seed==0||(seed==1 && W==b(24) && !(W&B))) && rootdepth==1 && maxdepth<=8 && R>=13 && R<=18);
    bool ok=solve(B,W,argv[3][0]=='-'?-1:id(argv[3]));
    cout<<argv[1]<<" "<<argv[2]<<" "<<argv[3]<<" ok="<<ok<<" ";stat();
    return ok ? 0 : 1;
}
