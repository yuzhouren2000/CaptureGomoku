// One outstanding leaf per independent root. Uses the repository's SearchTree unchanged.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "../../cpp/mcts.hpp"
namespace py = pybind11;
using namespace cg;

py::list search(std::vector<GameState> roots, py::function eval, int sims, int sym,
                float cpuct, float fpu, int top, bool rotate, std::vector<std::vector<int>> allowed) {
    if (roots.empty()) return py::list();
    int b=roots.size(), n=roots[0].n, nn=n*n, width=nn+20;
    if(!allowed.empty() && int(allowed.size())!=b) throw std::invalid_argument("bad action sets");
    if (sims<1 || sym<0 || sym>=8) throw std::invalid_argument("bad sims/symmetry");
    std::mt19937_64 rng(42); // no noise
    std::vector<SearchTree> forest(b);
    for(int i=0;i<b;++i) {
        if (roots[i].n!=n || roots[i].done) throw std::invalid_argument("root sizes or terminal root");
        forest[i].reset(roots[i]);
    }
    std::vector<std::vector<int>> paths(b);
    std::vector<float> perm(width);
    std::vector<int> ids(b);
    std::vector<int> nneval(b);
    std::vector<int> depth(b);
    for(int sim=0;sim<sims;++sim) {
        int k=0;
        for(int i=0;i<b;++i) {
            if(forest[i].select_leaf(paths[i],cpuct,fpu,false,false)) ids[k++]=i;
            depth[i]=std::max(depth[i],int(paths[i].size())-1);
        }
        if(!k) continue;
        int transform = rotate ? (sym+sim*5)%8 : sym;
        py::array_t<float> sp({k,14,n,n}), gf({k,24});
        py::array_t<int64_t> ph(k), lp(k);
        for(int j=0;j<k;++j) {
            int i=ids[j];
            const auto& s=forest[i].get_or_build_state(paths[i].back());
            lp.mutable_data()[j]=s.encode_features_d4(transform, sp.mutable_data()+j*14*nn, gf.mutable_data()+j*24);
            ph.mutable_data()[j]=s.phase;
            ++nneval[i];
        }
        auto result=eval(sp,gf,ph,lp).cast<py::tuple>();
        auto logits=result[0].cast<py::array_t<float,py::array::c_style|py::array::forcecast>>();
        auto val=result[1].cast<py::array_t<float,py::array::c_style|py::array::forcecast>>();
        if(logits.size()!=k*width || val.size()!=k) throw std::runtime_error("NN output shape");
        for(int j=0;j<k;++j) {
            int i=ids[j];
            auto& tr=forest[i];
            if(!std::isfinite(val.data()[j])) throw std::runtime_error("NN value nonfinite");
            unpermute_logits_d4(transform,n,logits.data()+j*width,perm.data());
            if(sim==0 && !allowed.empty()) {
                std::vector<float> masked(width,-std::numeric_limits<float>::infinity());
                if(allowed[i].empty()) throw std::invalid_argument("empty restriction");
                for(int a:allowed[i]) masked.at(a)=perm.at(a);
                perm.swap(masked);
            }
            tr.expand_node(paths[i].back(),perm.data(),width,false,0,0,rng);
            if(sim==0 && !allowed.empty()) {
                // A zero-prior unvisited child could still win via FPU. Remove forbidden
                // edges before the first descent while the tree contains only root+children.
                auto& r=tr.nodes[0];
                int end=1;
                for(int c=1;c<=r.num_children;++c)
                    if(std::isfinite(perm.at(tr.nodes[c].action_from_parent)))
                        tr.nodes[end++]=tr.nodes[c];
                if(end!=int(allowed[i].size())+1) throw std::invalid_argument("illegal root restriction");
                r.num_children=end-1;
                tr.nodes.resize(end);
                tr.state_idx.resize(end);
            }
            tr.backpropagate(paths[i],val.data()[j],false);
        }
    }
    py::list result;
    for(int i=0;i<b;++i) {
        auto& nodes=forest[i].nodes;
        const auto& root=nodes[0];
        auto order=[&](int a,int b){
            if (nodes[a].visits!=nodes[b].visits) return nodes[a].visits>nodes[b].visits;
            if (nodes[a].prior!=nodes[b].prior) return nodes[a].prior>nodes[b].prior;
            return a<b;
        };
        std::vector<int> ids(root.num_children);
        std::iota(ids.begin(),ids.end(),root.child_start);
        std::sort(ids.begin(),ids.end(),order);
        py::list ranked;
        int sum=0;
        for(auto id:ids) {
            const auto& c=nodes[id];
            sum+=c.visits;
            if(top>0 && int(py::len(ranked))>=top) continue;
            std::vector<int> pv={c.action_from_parent};
            for(int cur=id;nodes[cur].num_children>0 && pv.size()<18;) {
                int b=nodes[cur].child_start;
                for(int j=b+1;j<nodes[cur].child_start+nodes[cur].num_children;j++) if(order(j,b)) b=j;
                if(!nodes[b].visits) break;
                pv.push_back(nodes[b].action_from_parent);
                cur=b;
            }
            ranked.append(py::make_tuple(c.action_from_parent,c.visits,c.prior,c.visits ? c.value_sum/c.visits : 0.0,pv));
        }
        if(sum!=sims-1 || root.visits!=sims) throw std::runtime_error("bad visit count");
        result.append(py::make_tuple(root.value_sum/root.visits,ranked,nneval[i],depth[i]));
    }
    return result;
}

#ifdef CG_CHOICES
PYBIND11_MODULE(_choices, m) {
#else
PYBIND11_MODULE(_theory, m) {
#endif
    m.def("search",&search,py::arg("roots"),py::arg("eval"),py::arg("sims"),py::arg("sym"),
          py::arg("cpuct"),py::arg("fpu"),py::arg("top"),py::arg("rotate"),
          py::arg("allowed")=std::vector<std::vector<int>>{});
}
