// Exact upper bounds on the basic orbits of a stabilizer chain of
// symplectic tableaus, from the subspaces the generators preserve.
//
// For the base e_0, e_1, ... (the unit labels), an element of the group
// fixing e_0..e_{j-1} maps e_j to a label v that
//   - has the symplectic products of e_j with e_0..e_{j-1},
//   - lies outside U_j = span(e_0..e_{j-1}),
//   - for every invariant subspace W: lies in e_j + W when e_j is in W + U_j,
//     and outside W + U_j otherwise.
// The labels meeting these conditions bound the orbit; with no invariant
// subspace they number |Sp(2k, 2)|'s orbit sizes. The conditions are
// necessary, so a level whose orbit reaches its bound has its full orbit.
#pragma once
#include <algorithm>
#include <limits>
#include <vector>
#include "tableau.hpp"

namespace logical_group {
// A subspace of GF(2)^d in reduced echelon form: each pivot bit is set in its
// own row only, so one pass reduces a vector and equal subspaces have equal
// rows once sorted by pivot.
template<std::size_t W> struct Subspace {
  std::vector<Bits<W>> rows;
  std::vector<std::size_t> pivots;
  Bits<W> reduce(Bits<W> v) const noexcept {
    for(std::size_t r=0;r<rows.size();++r)if(v.bit(pivots[r]))v^=rows[r];
    return v;
  }
  bool contains(const Bits<W>& v) const noexcept {return reduce(v)==Bits<W>{};}
  bool add(Bits<W> v){
    v=reduce(v);
    std::size_t p=0;
    for(;p<64*W&&!v.bit(p);++p){}
    if(p==64*W)return false;
    for(auto& r:rows)if(r.bit(p))r^=v;
    std::size_t at=std::size_t(std::lower_bound(pivots.begin(),pivots.end(),p)-pivots.begin());
    rows.insert(rows.begin()+std::ptrdiff_t(at),v);pivots.insert(pivots.begin()+std::ptrdiff_t(at),p);
    return true;
  }
  std::size_t dim() const noexcept {return rows.size();}
  bool operator==(const Subspace& o) const noexcept {return rows==o.rows;}
  bool includes(const Subspace& o) const noexcept {
    for(const auto& r:o.rows)if(!contains(r))return false;
    return true;
  }
};

// The partner label of i (X_q and Z_q pair up): B(v, e_i) is bit partner(i) of v.
inline std::size_t partner(std::size_t i,std::size_t k) noexcept {return i<k?i+k:i-k;}

template<std::size_t W> Subspace<W> sum(Subspace<W> a,const Subspace<W>& b){
  for(const auto& r:b.rows)a.add(r);
  return a;
}
// The symplectic complement {x : B(x, w) = 0 for w in s}, in dimension 2k.
template<std::size_t W> Subspace<W> perp(const Subspace<W>& s,std::size_t k){
  // B(x, w) = x . J(w): solve against the rows J(w).
  Subspace<W> f;
  for(const auto& r:s.rows){
    Bits<W> j;
    for(std::size_t i=0;i<2*k;++i)if(r.bit(i))j.set(partner(i,k));
    f.add(j);
  }
  Subspace<W> out;
  std::size_t next=0;
  for(std::size_t c=0;c<2*k;++c){
    if(next<f.pivots.size()&&f.pivots[next]==c){++next;continue;}
    Bits<W> x;x.set(c);
    for(std::size_t r=0;r<f.rows.size();++r)if(f.rows[r].bit(c))x.set(f.pivots[r]);
    out.add(x);
  }
  return out;
}
template<std::size_t W> Subspace<W> meet(const Subspace<W>& a,const Subspace<W>& b,std::size_t k){
  return perp(sum(perp(a,k),perp(b,k)),k);
}

// The smallest subspace containing v that the generators preserve.
template<std::size_t W> Subspace<W> spin(const std::vector<Tableau<W>>& gens,const Bits<W>& v,std::size_t k,Budget& budget){
  Subspace<W> s;
  if(!s.add(v))return s;
  std::vector<Bits<W>> queue{v};
  for(std::size_t q=0;q<queue.size()&&s.dim()<2*k;++q){
    budget.poll(q);
    for(const auto& g:gens){
      budget.tick(false);
      const auto w=g.act({queue[q],false}).bits;
      if(s.add(w))queue.push_back(w);
    }
  }
  return s;
}

// Invariant subspaces of a generator set: the submodule each seed label
// generates (the unit labels first), the symplectic complements, and their
// sums and intersections, up to `cap` subspaces (proper and nonzero; fewer
// only weakens the bounds).
template<std::size_t W> std::vector<Subspace<W>> invariant_subspaces(const std::vector<Tableau<W>>& gens,std::size_t k,
                                                                    const std::vector<Bits<W>>& seeds,
                                                                    std::size_t cap,Budget& budget){
  std::vector<Subspace<W>> family;
  const auto d=2*k;
  const auto keep=[&](const Subspace<W>& s){
    if(!s.dim()||s.dim()==d||family.size()>=cap)return false;
    for(const auto& f:family)if(f==s)return false;
    family.push_back(s);return true;
  };
  std::vector<Bits<W>> all;
  for(std::size_t i=0;i<d;++i){Bits<W> e;e.set(i);all.push_back(e);}
  all.insert(all.end(),seeds.begin(),seeds.end());
  for(const auto& v:all){
    if(family.size()>=cap)break;
    const auto s=spin(gens,v,k,budget);
    keep(s);keep(perp(s,k));
  }
  for(std::size_t a=0;a<family.size()&&family.size()<cap;++a)
    for(std::size_t b=0;b<a&&family.size()<cap;++b){
      budget.check_time();
      keep(sum(family[a],family[b]));keep(meet(family[a],family[b],k));
    }
  return family;
}

// The labels that bound the orbit of base label j under the subgroup fixing
// e_0..e_{j-1}: v in e_j + L (L = U_j^perp meet the subspaces W with e_j in
// W + U_j) outside every W + U_j with e_j not in it. Calls fn(v) for each in
// a Gray-code walk of e_j + L until fn returns false; returns false without
// walking when L has more than `max_bits` dimensions.
template<std::size_t W,class Fn> bool for_each_candidate(const std::vector<Subspace<W>>& family,std::size_t k,std::size_t j,
                                                       std::size_t max_bits,Budget& budget,Fn&& fn){
  Subspace<W> u;
  for(std::size_t l=0;l<j;++l){Bits<W> e;e.set(l);u.add(e);}
  Bits<W> ej;ej.set(j);
  Subspace<W> lin=perp(u,k);
  std::vector<Subspace<W>> out{u};
  for(const auto& w:family){
    auto x=sum(w,u);
    if(x.contains(ej))lin=meet(lin,w,k);
    else out.push_back(std::move(x));
  }
  // Keep the excluded subspaces the coset meets, and only the maximal ones.
  std::vector<Subspace<W>> live;
  for(std::size_t a=0;a<out.size();++a){
    if(!sum(out[a],lin).contains(ej))continue;
    bool covered=false;
    for(std::size_t b=0;b<out.size()&&!covered;++b)
      covered=b!=a&&out[b].includes(out[a])&&(b<a||!(out[a]==out[b]));
    if(!covered)live.push_back(out[a]);
  }
  const auto m=lin.dim();
  if(m>max_bits||m>=63)return false;
  // Each excluded subspace tracks the reduction of the current label, which
  // is linear in the walk.
  const auto n=live.size();
  std::vector<Bits<W>> cur(n),step(n*m);
  for(std::size_t x=0;x<n;++x){
    cur[x]=live[x].reduce(ej);
    for(std::size_t b=0;b<m;++b)step[x*m+b]=live[x].reduce(lin.rows[b]);
  }
  const auto inside=[&]{for(std::size_t x=0;x<n;++x)if(cur[x]==Bits<W>{})return true;return false;};
  Bits<W> v=ej;
  if(!inside()&&!fn(v))return true;
  const std::size_t total=std::size_t(1)<<m;
  for(std::size_t t=1;t<total;++t){
    budget.poll(t);
    const auto b=std::size_t(trailing(U64(t)));
    for(std::size_t x=0;x<n;++x)cur[x]^=step[x*m+b];
    v^=lin.rows[b];
    if(!inside()&&!fn(v))return true;
  }
  return true;
}
// The number of those labels, counted up to just past `limit`; SIZE_MAX
// (Group's npos) when L has more than `max_bits` dimensions.
template<std::size_t W> std::size_t orbit_bound(const std::vector<Subspace<W>>& family,std::size_t k,std::size_t j,
                                                std::size_t limit,std::size_t max_bits,Budget& budget){
  std::size_t count=0;
  if(!for_each_candidate(family,k,j,max_bits,budget,[&](const Bits<W>&){return ++count<=limit;}))
    return std::numeric_limits<std::size_t>::max();
  return count;
}
}  // namespace logical_group
