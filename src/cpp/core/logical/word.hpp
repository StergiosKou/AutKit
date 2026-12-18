// Query-local SLP certificates over original logical-group generators.
#pragma once
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "tableau.hpp"

namespace logical_group {
// SLP nodes are topologically ordered. Leaves always name ORIGINAL inputs.
enum class Op : std::uint8_t { identity=0,generator=1,product=2,inverse=3 };
struct Node {
  Op op=Op::identity; Id a=0,b=0;
  bool operator==(const Node& n) const noexcept { return op==n.op && a==n.a && b==n.b; }
};
struct NodeHash { std::size_t operator()(const Node& n) const noexcept { return std::size_t(splitmix64(U64(n.a)|(U64(n.b)<<32))^splitmix64(U64(n.op))); } };
struct Word {
  std::vector<Node> nodes;
  Id root=0;
  template<std::size_t W> Tableau<W> evaluate(const std::vector<Tableau<W>>& inputs,std::size_t k,bool exact,Budget* budget=nullptr) const {
    if(nodes.empty() || root>=nodes.size()) throw std::invalid_argument("invalid SLP root");
    // Wide tableaus are expensive: retain a node only until its last use.
    // One-word slots avoid a heap allocation per node. Wider slots use
    // pointers to avoid reserving a full packed-sign array for every node.
    std::vector<std::size_t> uses(nodes.size(),0);++uses[root];
    for(std::size_t i=0;i<nodes.size();++i) {
      if(budget) budget->poll(i);
      auto n=nodes[i];
      if((n.op==Op::product&&(n.a>=i||n.b>=i))||(n.op==Op::inverse&&n.a>=i)) throw std::invalid_argument("SLP is not a DAG");
      if(n.op==Op::product){++uses[n.a];++uses[n.b];}
      else if(n.op==Op::inverse)++uses[n.a];
    }
    using T=Tableau<W>;
    using Slot=std::conditional_t<W==1,T,std::unique_ptr<T>>;
    std::vector<Slot> vals(nodes.size());
    const auto value=[&](Id i)->T& {
      if constexpr(W==1)return vals[i];else return *vals[i];
    };
    const auto save=[&](Id i,auto&& t){
      if constexpr(W==1)vals[i]=std::forward<decltype(t)>(t);
      else vals[i]=std::make_unique<T>(std::forward<decltype(t)>(t));
    };
    const auto clear=[&](Id i){if constexpr(W==1)vals[i]=T{};else vals[i].reset();};
    const auto release=[&](Id i){if(--uses[i]==0)clear(i);};
    for(std::size_t i=0;i<nodes.size();++i) {
      if(budget) budget->poll(i);
      const auto n=nodes[i];
      switch(n.op) {
        case Op::identity: save(Id(i),T::identity(k,exact));break;
        case Op::generator: save(Id(i),inputs.at(n.a));break;
        case Op::product:
          if(budget) budget->tick(true);
          save(Id(i),value(n.a).then(value(n.b),budget));
          release(n.a);release(n.b);break;
        case Op::inverse:
          if(budget) budget->tick(true);
          save(Id(i),value(n.a).inverse(budget));release(n.a);break;
        default: throw std::invalid_argument("invalid SLP operation");
      }
      if(!uses[i])clear(Id(i));
    }
    return std::move(value(root));
  }
};
struct Arena {
  std::vector<Node> nodes{{Op::identity,0,0}};
  // Generator leaves of each node's expanded word (saturating).
  std::vector<U64> leaves{0};
  std::unordered_map<Node,Id,NodeHash> known;
  std::size_t limit;
  explicit Arena(std::size_t l):limit(l){known.emplace(nodes[0],0);}
  Id add(Node n){
    auto it=known.find(n);if(it!=known.end())return it->second;
    if(nodes.size()>=limit)throw ResourceLimit("SLP node limit exceeded");
    const U64 cap=std::numeric_limits<U64>::max()/2;
    leaves.push_back(n.op==Op::generator?1:n.op==Op::inverse?leaves[n.a]:n.op==Op::product?std::min(cap,leaves[n.a]+leaves[n.b]):0);
    auto i=Id(nodes.size());nodes.push_back(n);known.emplace(n,i);return i;
  }
  Id inv(Id a){if(!a)return 0;if(nodes[a].op==Op::inverse)return nodes[a].a;return add({Op::inverse,a,0});}
  Id mul(Id a,Id b){
    if(!a) return b;
    if(!b) return a;
    if((nodes[a].op==Op::inverse&&nodes[a].a==b)||(nodes[b].op==Op::inverse&&nodes[b].a==a))return 0;
    return add({Op::product,a,b});
  }
  // Build a query-local certificate: no mutation of compiled data or shared cache.
  Word word(const std::vector<Id>& roots,std::size_t max_nodes,Budget* budget=nullptr) const {
    std::unordered_set<Id> seen;std::vector<Id> stack=roots;
    stack.push_back(0);
    std::size_t visits=0;
    while(!stack.empty()) {
      if(budget) budget->poll(visits++);
      auto i=stack.back();stack.pop_back();
      if(!seen.insert(i).second)continue;
      if(seen.size()>max_nodes)throw ResourceLimit("query certificate node limit");
      auto n=nodes[i];
      if(n.op==Op::product){stack.push_back(n.a);stack.push_back(n.b);}
      if(n.op==Op::inverse)stack.push_back(n.a);
    }
    std::vector<Id> sorted(seen.begin(),seen.end());std::sort(sorted.begin(),sorted.end());
    std::unordered_map<Id,Id> map;Word out;out.nodes.reserve(sorted.size()+roots.size());
    for(auto old:sorted){
      if(budget) budget->poll(out.nodes.size());
      auto n=nodes[old];
      if(n.op==Op::inverse||n.op==Op::product)n.a=map.at(n.a);
      if(n.op==Op::product)n.b=map.at(n.b);
      map.emplace(old,Id(out.nodes.size()));out.nodes.push_back(n);
    }
    for(auto old:roots)if(old){
      if(!out.root)out.root=map.at(old);
      else {if(out.nodes.size()>=max_nodes)throw ResourceLimit("query certificate node limit");
        out.nodes.push_back({Op::product,out.root,map.at(old)});out.root=Id(out.nodes.size()-1);}
    }
    return out;
  }
};
}  // namespace logical_group
