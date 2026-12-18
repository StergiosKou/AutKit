// Deterministic Schreier-Sims compilation and exact constructive queries.
#pragma once
#include <map>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "../algebra/big_integer.hpp"
#include "orbit_bounds.hpp"
#include "word.hpp"

namespace logical_group {
// Exact group orders can exceed uint64. Only multiply by bounded orbit sizes.
inline std::string decimal_product(const std::vector<std::size_t>& factors) {
  for (auto f : factors) {
    if (f > std::numeric_limits<Id>::max()) throw std::overflow_error("orbit too large");
  }
  return big_integer::product_u64(factors.begin(), factors.end()).str();
}

struct Statistics {
  std::string order;
  std::vector<std::size_t> orbit_lengths;
  std::size_t strong_generators=0,passes=0,slp_nodes=0;
  U64 work=0,products=0,actions=0,schreier_candidates=0,probes=0;
  // bound_levels: the deepest levels whose orbits reach their bounds, which
  // certifies them without Schreier generators; orbit_bound: all of them.
  std::size_t bound_levels=0;
  bool orbit_bound=false;
  // False for the statistics of a compilation a limit stopped (no order).
  bool complete=true;
};
// The statistics of the last compilation or extension this thread saw stop
// at a limit, with its k and phase mode; `set` is false before any.
struct StoppedStatistics {Statistics stats;std::size_t k=0;bool exact=false,set=false;};
inline StoppedStatistics& stopped_statistics() noexcept {thread_local StoppedStatistics s;return s;}
struct Answer {
  bool member=false,word_verified=false;
  std::size_t failure_level=std::numeric_limits<std::size_t>::max();
  Word word;
};

// Open-addressing index from the labels of an orbit to their positions in
// the orbit's label list (linear probing, at most half full).
template<std::size_t W> class OrbitIndex {
 public:
  static constexpr Id none=std::numeric_limits<Id>::max();
  Id find(const std::vector<Point<W>>& points,const Point<W>& p) const noexcept {
    if(slots_.empty())return none;
    const std::size_t mask=slots_.size()-1;
    for(std::size_t h=PointHash<W>{}(p)&mask;;h=(h+1)&mask){
      const Id s=slots_[h];
      if(s==none||points[s]==p)return s;
    }
  }
  // Indexes points[id], which is not indexed yet.
  void insert(const std::vector<Point<W>>& points,Id id){
    if(2*(size_+1)>slots_.size())reserve(points,size_+1);
    place(points[id],id);++size_;
  }
  // Room for n labels without rehashing.
  void reserve(const std::vector<Point<W>>& points,std::size_t n){
    std::size_t want=std::max<std::size_t>(16,slots_.size());
    while(want<2*n)want*=2;
    if(want==slots_.size())return;
    std::vector<Id> old(want,none);old.swap(slots_);
    for(auto s:old)if(s!=none)place(points[s],s);
  }
 private:
  std::vector<Id> slots_;
  std::size_t size_=0;
  void place(const Point<W>& p,Id id) noexcept {
    const std::size_t mask=slots_.size()-1;
    std::size_t h=PointHash<W>{}(p)&mask;
    while(slots_[h]!=none)h=(h+1)&mask;
    slots_[h]=id;
  }
};

template<std::size_t W> class Group {
 public:
  using T=Tableau<W>;using P=Point<W>;
  struct Element {T action;Id word;};
  // `inverse` is the position of the strong generator that inverts this one.
  // `table` (unsigned tableaus up to eight words, k <= 256): the images of
  // every byte of a label, so an action is one lookup per nonzero byte.
  struct Strong {std::size_t level;Element e;std::size_t inverse;std::vector<Bits<W>> table;};
  struct Level {
    std::vector<P> points;
    OrbitIndex<W> index;
    // Schreier tree: point q > 0 is the image of point parent[q] under the
    // strong generator via[q]; its transversal element is the product of
    // the generators on the path from the base point.
    std::vector<Id> parent,via;
    // Stored levels also keep every transversal element and its inverse.
    bool stored=true,promoted=false;
    std::vector<T> transversals,inverses;
    std::vector<std::size_t> generators;
    // Generator positions by word length.
    std::vector<std::size_t> order;
    // Strong generators scanned and generators applied to every point.
    std::size_t scanned_strong=0,expanded=0;
    // Labels before closed_upto were closed under the generators before
    // `expanded`; labels before `cursor` were expanded under the generators
    // present then.
    std::size_t closed_upto=0,cursor=0;
    // Memory charged to the orbit limits, in labels stored with transversals.
    std::size_t units=0;
    std::vector<U64> present;
    // checked[q]: the Schreier pairs (point q, generator < checked[q]) already sifted.
    std::vector<Id> checked;
  };
 private:
  static constexpr std::size_t npos=std::numeric_limits<std::size_t>::max();
  static constexpr Id none=OrbitIndex<W>::none;
  // Orbits up to kStoredLabels keep their transversal elements; larger ones
  // keep their Schreier trees (and count their bounds once, see
  // add_point). Growth from missing labels: kPullTries generators per label,
  // kPullYield as in extend_level. Orbits past kFrameLabels count as equal
  // in choose_frame.
  static constexpr std::size_t kStoredLabels=4096,kPullTries=16,kPullYield=16;
  static constexpr std::size_t kFrameLabels=std::size_t(1)<<16;
  // Orbits past kStoredLabels with at most 2^kPresenceBits labels (and
  // signs) keep a presence bitset over all labels, a cache-resident filter
  // in front of the index.
  static constexpr std::size_t kPresenceBits=27;
  // Bytes of a label kept by its Schreier tree alone: the label, its parent,
  // generator and Schreier-pair counter, and up to four index slots (orbits
  // with a known bound reserve their size, so their vectors do not grow
  // past it).
  static constexpr std::size_t kTreeLabelBytes=sizeof(Point<W>)+3*sizeof(Id)+4*sizeof(Id);
  // Before scanning a level with more than kProbeMinPairs Schreier pairs,
  // the ascent probes Schreier pairs of the levels above (see verify_level).
  static constexpr std::size_t kProbeMinPairs=std::size_t(1)<<14,kProbeShare=64;
  std::vector<T> originals_;
  std::size_t k_;bool signed_;
  T identity_;
  Budget budget_;
  Arena arena_;
  std::vector<Strong> strong_;
  std::unordered_map<T,std::size_t,TableauHash<W>> known_;
  std::vector<Level> levels_;
  Statistics stats_;
  std::size_t total_units_=0;
  // bound_[i]: the orbit of base label i under the pointwise stabilizer of
  // the earlier base labels in the full group (npos when it is too large to
  // count). With invariant subspaces, levels are compared with their bound
  // from orbit_bounds.hpp: stop_[i] is that bound once counted (npos
  // before), and seen_[i] the orbit size last found to reach it (or not).
  std::vector<std::size_t> bound_,stop_,seen_;
  std::vector<char> reached_,fixed_;
  std::vector<Subspace<W>> family_;
  // Labels outside the group's orbit of e_0, which seed further invariant
  // subspaces (a submodule holding no unit label).
  std::vector<Bits<W>> seeds_;
  static constexpr std::size_t kSeeds=8,kSeedTries=256;
  static constexpr U64 kSeedScan=U64(1)<<22;
  // Seeds labels the group's orbit of e_0 misses (among the first kSeedScan
  // labels, the first kSeedTries outside the subspaces spun so far, keeping at
  // most kSeeds whose submodule is proper).
  void seed_subspaces(){
    if(levels_.empty()||levels_[0].points.empty())return;
    const auto& l=levels_[0];
    if(l.points.size()==bound_[0])return;
    const auto d=2*k_;
    const U64 end=d>=64?kSeedScan:std::min<U64>(kSeedScan,U64(1)<<d);
    std::vector<Subspace<W>> spun;
    std::size_t tries=0;
    const auto skip_pow2=[&](U64& v){
      if((v&(v-1))!=0)return false;
      for(const auto& s:spun){
        bool all_bits=true;
        for(U64 bit=1;bit<=v;bit<<=1){
          P q;q.bits.words[0]=bit;
          if(!s.contains(q.bits)){all_bits=false;break;}
        }
        if(all_bits){v=(v<<1)-1;return true;}
      }
      return false;
    };
    for(U64 v=1;v<end&&seeds_.size()<kSeeds&&tries<kSeedTries;++v){
      budget_.poll(std::size_t(v));
      if(skip_pow2(v))continue;
      P p;p.bits.words[0]=v;
      if(lookup(l,p)!=none)continue;
      if(signed_){p.sign=true;if(lookup(l,p)!=none)continue;}
      bool known=false;
      for(const auto& s:spun)if(s.contains(p.bits)){known=true;break;}
      if(known)continue;
      ++tries;
      spun.push_back(spin(originals_,p.bits,k_,budget_));
      if(spun.back().dim()==d)break;  // every label lies in it
      if(std::find(seeds_.begin(),seeds_.end(),p.bits)==seeds_.end())seeds_.push_back(p.bits);
      skip_pow2(v);
    }
  }
  // Bounds count at most 2^kBoundBits labels; at most kFamily invariant
  // subspaces are kept.
  static constexpr std::size_t kBoundBits=26,kFamily=32;
  struct Step {const T* tab;std::size_t strong;};
  std::vector<Step> factors_;
  // Levels below pinned_ keep their transversal elements: a sift holds
  // pointers to them in factors_.
  std::size_t pinned_=0;
  // The levels and transversal positions a sift divided by.
  std::vector<std::pair<std::size_t,Id>> trail_;
  // The chain runs in an internal frame: input coordinate i (X_q is q, Z_q is
  // k+q) is internal coordinate frame_[i], and unframe_ inverts it.
  std::vector<std::size_t> frame_,unframe_;
  T reframe(const T& a,const std::vector<std::size_t>& map) const {
    if(map.empty()) return a;
    T out(a.k,a.signed_mode);
    for(std::size_t i=0;i<2*k_;++i){
      const auto& src=a.rows[i];auto& dst=out.rows[map[i]];
      for(std::size_t w=0;w<W;++w)for(U64 todo=src.words[w];todo;todo&=todo-1)dst.set(map[64*w+trailing(todo)]);
      if(a.signs.bit(i))out.signs.set(map[i]);
    }
    return out;
  }
  static std::size_t root(std::vector<std::size_t>& classes,std::size_t i){
    while(classes[i]!=i)i=classes[i]=classes[classes[i]];
    return i;
  }
  // The basis label a point is, or npos.
  static std::size_t basis_label(const P& p){
    if(p.sign)return npos;
    std::size_t at=npos;
    for(std::size_t w=0;w<W;++w)if(p.bits.words[w]){
      if(at!=npos||(p.bits.words[w]&(p.bits.words[w]-1)))return npos;
      at=64*w+trailing(p.bits.words[w]);
    }
    return at;
  }
  // Orbit size of basis label i under the inputs, counted up to `cap`. The
  // basis labels it reaches join the class of i.
  std::size_t label_orbit(std::size_t i,std::size_t cap,std::vector<std::size_t>& classes,std::size_t& count){
    P b;b.bits.set(i);
    std::vector<P> queue{b};OrbitIndex<W> seen;seen.insert(queue,0);
    for(std::size_t q=0;q<queue.size();++q){
      budget_.poll(q);
      for(const auto& g:originals_){
        const auto beta=action(g,queue[q]);
        if(seen.find(queue,beta)!=none)continue;
        queue.push_back(beta);seen.insert(queue,Id(queue.size()-1));
        const auto j=basis_label(beta);
        if(j!=npos){const auto a=root(classes,i),c=root(classes,j);if(a!=c){classes[c]=a;--count;}}
        if(queue.size()>=cap)return cap;
      }
    }
    return queue.size();
  }
  // Base order: the first base label is the one with the smallest orbit
  // under the whole group (the first level stores one transversal element
  // per orbit point), and the qubits follow in increasing orbit size of
  // their first label. The frame is a qubit permutation, preceded in
  // symplectic mode by the exchange of every X and Z label when the smallest
  // orbit belongs to a Z label; both are symplectic, and the sign-free
  // exchange is applied only where signs are not tracked.
  void choose_frame(){
    const auto d=2*k_;
    if(d<2||originals_.empty())return;
    // Orbits are counted up to a cap that grows fourfold until one of them
    // closes, so the work is a small multiple of the smallest orbit; a closed
    // orbit caps the others in its round. Unit labels an orbit reaches share
    // its size, so each orbit is counted once; orbits past kFrameLabels
    // count as equal (the base order then matters little). An orbit of every nonzero
    // label means a transitive group, and once one orbit holds every unit
    // label all orbits are equal: the base order does not matter.
    const auto limit=std::min(budget_.limits.max_orbit,kFrameLabels);
    const double labels=std::ldexp(1.0,int(std::min<std::size_t>(d,1000)))-1.0;
    std::vector<std::size_t> size(d,0),classes(d),exact(d,npos);
    for(std::size_t i=0;i<d;++i)classes[i]=i;
    std::size_t count=d;
    for(std::size_t cap=std::min<std::size_t>(1024,limit);;cap=std::min(limit,cap*4)){
      std::size_t best=cap;
      for(std::size_t i=0;i<d;++i){
        const auto r=root(classes,i);
        if(exact[r]==npos){
          const auto n=label_orbit(i,best,classes,count);
          if(count==1)return;
          if(n<best)exact[root(classes,i)]=n;
        }
        const auto e=exact[root(classes,i)];
        size[i]=e==npos?best:std::min(e,best);
        if(e!=npos&&e<best){best=e;if(double(best)>=labels)return;}
      }
      if(best<cap||cap>=limit)break;
    }
    const auto first=std::size_t(std::min_element(size.begin(),size.end())-size.begin());
    const bool swap=!signed_&&first>=k_;
    std::vector<std::size_t> qubits(k_);
    for(std::size_t q=0;q<k_;++q)qubits[q]=q;
    std::stable_sort(qubits.begin(),qubits.end(),[&](std::size_t a,std::size_t b){
      const auto la=swap?size[a+k_]:size[a],lb=swap?size[b+k_]:size[b];return la<lb;});
    std::vector<std::size_t> place(k_);
    for(std::size_t r=0;r<k_;++r)place[qubits[r]]=r;
    frame_.assign(d,0);unframe_.assign(d,0);bool identity=true;
    for(std::size_t i=0;i<d;++i){
      const auto x=swap?(i<k_?i+k_:i-k_):i;
      frame_[i]=x<k_?place[x]:k_+place[x-k_];unframe_[frame_[i]]=i;identity=identity&&frame_[i]==i;
    }
    if(identity){frame_.clear();unframe_.clear();}
  }
  // The full group fixing base labels 0..i-1 (symplectic matrices, with
  // every sign vector in signed mode) moves base label i to every label of
  // the same symplectic products with the earlier base labels outside their
  // span (Witt's theorem): X_i (i < k) to the 2^(2k-i) - 2^i labels that
  // commute with X_0..X_{i-1}, Z_j to the 2^(k-j) labels Z_j + sum_{m>=j} X_m.
  void compute_bounds(){
    bound_.assign(2*k_,npos);
    for(std::size_t i=0;i<2*k_;++i){
      const auto e=2*k_-i;
      if(e+(signed_?1:0)>=63)continue;
      auto u=std::size_t(1)<<e;
      if(i<k_)u-=std::size_t(1)<<i;
      bound_[i]=signed_?2*u:u;
    }
    family_.clear();seeds_.clear();family_ready_=false;
    stop_=bound_;seen_.assign(2*k_,npos);reached_.assign(2*k_,0);
    fixed_.assign(2*k_,1);
    for(std::size_t i=0;i<2*k_;++i)
      for(const auto& g:originals_)
        if((signed_&&g.signs.bit(i))||g.rows[i]!=identity_.rows[i]){fixed_[i]=0;break;}
  }
  // The invariant subspaces, once a level other than the first grows past
  // kStoredLabels or a level has more than kFamilyPairs Schreier pairs to
  // scan: before that the orbits are small and the scans cheap, so the
  // subspaces would cost more than they save. The first level is complete
  // by then (it is built first), so its missed labels seed subspaces too.
  bool family_ready_=false,inputs_ready_=false;
  static constexpr std::size_t kFamilyPairs=std::size_t(1)<<16;
  void ensure_family(){
    if(!inputs_ready_||family_ready_)return;
    family_ready_=true;
    seed_subspaces();
    family_=invariant_subspaces(originals_,k_,seeds_,kFamily,budget_);
    if(family_.empty())return;
    stop_.assign(2*k_,npos);seen_.assign(2*k_,npos);reached_.assign(2*k_,0);
    // Levels already past kStoredLabels count their bounds now (they are
    // charged by them).
    for(std::size_t j=0;j<levels_.size();++j)
      if(levels_[j].points.size()>=kStoredLabels)stop_[j]=counted_bound(j,npos);
  }
  // The invariant-subspace bound of level j, counted up to `limit`.
  // Bounds are counted only up to twice what the orbit limits hold at the
  // tree rate: a larger bound could never be reached, and its count would
  // cost as much as the orbit.
  std::size_t counted_bound(std::size_t j,std::size_t limit){
    const double fit=2.0*double(std::min(budget_.limits.max_orbit,budget_.limits.max_total_orbit))*
                     double(label_bytes())/double(kTreeLabelBytes)/(signed_?2.0:1.0);
    std::size_t bits=0;
    while(bits<kBoundBits&&std::ldexp(1.0,int(bits+1))<=fit)++bits;
    const auto c=orbit_bound(family_,k_,j,limit,bits,budget_);
    return c==npos?npos:signed_?2*c:c;
  }
  // Keeps the invariant subspaces the inputs from `first` on preserve (they
  // stay invariant under the larger group); when one is dropped the bounds
  // are counted afresh.
  void retain_invariant(std::size_t first){
    for(std::size_t i=0;i<2*k_;++i)if(fixed_[i])
      for(std::size_t g=first;g<originals_.size();++g)
        if((signed_&&originals_[g].signs.bit(i))||originals_[g].rows[i]!=identity_.rows[i]){fixed_[i]=0;break;}
    if(!family_ready_||family_.empty())return;
    std::vector<Subspace<W>> kept;
    for(const auto& w:family_){
      bool preserved=true;
      for(std::size_t g=first;g<originals_.size()&&preserved;++g)
        for(const auto& r:w.rows)if(!w.contains(action(originals_[g],{r,false}).bits)){preserved=false;break;}
      if(preserved)kept.push_back(w);
    }
    if(kept.size()==family_.size())return;
    family_=std::move(kept);
    stop_=family_.empty()?bound_:std::vector<std::size_t>(2*k_,npos);
    seen_.assign(2*k_,npos);reached_.assign(2*k_,0);
    if(!family_.empty())
      for(std::size_t j=0;j<levels_.size();++j)
        if(levels_[j].points.size()>=kStoredLabels)stop_[j]=counted_bound(j,npos);
  }
  // Level i's orbit is as large as its bound: it is the full orbit of the
  // group's pointwise stabilizer.
  bool saturated(std::size_t i){
    const auto n=levels_[i].points.size();
    if(family_.empty()||n==stop_[i])return n==bound_[i]||n==stop_[i];
    if(stop_[i]!=npos)return false;
    if(seen_[i]!=n){seen_[i]=n;reached_[i]=counted_bound(i,n)==n;}
    return reached_[i];
  }
  // Levels i.. have orbits as large as their bounds: they form a complete
  // chain of the group's pointwise stabilizer of the earlier base labels,
  // since their transversal products are that many distinct members of it.
  bool saturated_from(std::size_t i){
    for(std::size_t j=levels_.size();j-->i;)if(!saturated(j))return false;
    return true;
  }
  T product(const T& a,const T& b){budget_.tick(true);return a.then(b,&budget_);}
  // r <- r then b, through a scratch tableau.
  void multiply(T& r,const T& b,T& scratch){budget_.tick(true);r.then_into(b,scratch,&budget_);std::swap(r,scratch);}
  T inverse(const T& a){budget_.tick(true);return a.inverse(&budget_);}
  P action(const T& a,P p){budget_.tick(false);return a.act(p);}
  // The action of strong generator s.
  P apply(std::size_t s,const P& p){
    if constexpr(W<=8){
      const auto& t=strong_[s].table;
      if(!t.empty()){
        budget_.tick(false);
        P r;
        for(std::size_t w=0;w<W;++w)
          for(U64 x=p.bits.words[w],c=w*8;x;++c,x>>=8)
            if(const auto b=x&255U) r.bits^=t[c*256+b];
        return r;
      }
    }
    return action(strong_[s].e.action,p);
  }
  void add_strong(Element e){
    if(e.action.is_identity() || known_.count(e.action)) return;
    // Original IDs are retained even when identities or duplicates are discarded.
    auto inv=inverse(e.action);
    const auto push=[&](Element x){
      if(strong_.size()>=budget_.limits.max_strong||strong_.size()>=none)throw ResourceLimit("strong generator limit");
      auto lev=x.action.first_moved();
      if(lev>=2*k_)throw std::logic_error("nonidentity fixed faithful base");
      known_.emplace(x.action,strong_.size());
      std::vector<Bits<W>> table;
      if constexpr(W<=8)if(!signed_){
        const auto bytes=(2*k_+7)/8;
        table.assign(bytes*256,Bits<W>{});
        for(std::size_t c=0;c<bytes;++c)for(std::size_t b=1;b<256;++b){
          const auto low=std::size_t(trailing(U64(b))),row=8*c+low;
          table[c*256+b]=table[c*256+(b&(b-1))];
          if(row<2*k_)table[c*256+b]^=x.action.rows[row];
        }
      }
      strong_.push_back({lev,std::move(x),strong_.size(),std::move(table)});
      return strong_.size()-1;
    };
    const auto a=push(std::move(e));
    const auto it=known_.find(inv);
    if(it!=known_.end()){strong_[a].inverse=it->second;return;}
    const auto b=push({std::move(inv),arena_.inv(strong_[a].e.word)});
    strong_[a].inverse=b;strong_[b].inverse=a;
  }
  std::size_t label_bytes() const {return 2*(64+16*k_*W)+8*W+80;}  // a stored label (Python's Limits model)
  std::size_t tree_units(std::size_t points) const {
    const auto lb = label_bytes();
    if (points > (npos - (lb - 1)) / kTreeLabelBytes) return npos;
    return (points * kTreeLabelBytes + lb - 1) / lb;
  }
  // A Schreier-tree label costs its own size only on a level whose whole
  // bound fits the orbit limits at that size: such an orbit can reach its
  // bound and certify itself. Any other orbit is decided by Schreier
  // generators, as stored orbits are, and counts a stored label per label,
  // so a level that cannot finish stops as early as a stored one would.
  bool tree_rate(const Level& l) const {
    const auto b=stop_[std::size_t(&l-levels_.data())];
    return b!=npos&&tree_units(b)<=budget_.limits.max_orbit&&tree_units(b)<=budget_.limits.max_total_orbit;
  }
  std::size_t presence_units(const Level& l) const {
    return (l.present.size()*sizeof(U64)+label_bytes()-1)/label_bytes();
  }
  std::size_t units_for(const Level& l,std::size_t points) const {
    const auto extra=presence_units(l);
    if(l.stored||!tree_rate(l))return points+extra;
    return tree_units(points)+extra;
  }
  U64 presence_key(const P& p) const noexcept {return p.bits.words[0]|(U64(p.sign)<<(2*k_));}
  // Whether p is in the orbit (the bitset alone when present).
  bool present(const Level& l,const P& p) const noexcept {
    if constexpr(W==1)if(!l.present.empty()){
      const auto x=presence_key(p);
      return (l.present[x>>6]>>(x&63))&1U;
    }
    return l.index.find(l.points,p)!=none;
  }
  Id lookup(const Level& l,const P& p) const noexcept {
    if constexpr(W==1)if(!l.present.empty()){
      const auto x=presence_key(p);
      if(!((l.present[x>>6]>>(x&63))&1U))return none;
    }
    return l.index.find(l.points,p);
  }
  // Adds the presence bitset to a large level when it fits the orbit limits.
  void add_presence(Level& l){
    if constexpr(W==1){
      const auto bits=2*k_+(signed_?1:0);
      if(!l.present.empty()||bits>kPresenceBits)return;
      const std::size_t words=std::max<std::size_t>(1,(std::size_t(1)<<bits)/64);
      const std::size_t extra=(words*sizeof(U64)+label_bytes()-1)/label_bytes();
      if(extra>budget_.limits.max_orbit || l.units>budget_.limits.max_orbit-extra)return;
      const auto u=l.units+extra;
      if(!fits(l,u))return;
      l.present.assign(words,0);
      const auto next_units=units_for(l,l.points.size());
      total_units_=(total_units_-l.units)+next_units;
      l.units=next_units;
      for(const auto& p:l.points){const auto x=presence_key(p);l.present[x>>6]|=U64(1)<<(x&63);}
    }else{(void)l;}
  }
  bool fits(const Level& l,std::size_t units) const {
    return units<=budget_.limits.max_orbit&&units<=budget_.limits.max_total_orbit&&
           total_units_-l.units<=budget_.limits.max_total_orbit-units;
  }
  // Charges level `l` for `points` labels before they are stored. A level
  // past kStoredLabels drops its transversal elements rather than exceed a
  // limit.
  void charge(Level& l,std::size_t points){
    if(points>=none)throw ResourceLimit("basic orbit limit");
    if(l.stored&&points>kStoredLabels&&(!l.promoted||!fits(l,points+presence_units(l)))){
      l.stored=l.promoted=false;
      std::vector<T>().swap(l.transversals);std::vector<T>().swap(l.inverses);
    }
    const auto u=units_for(l,points);
    if(u>budget_.limits.max_orbit)throw ResourceLimit("basic orbit limit");
    // Other levels drop the transversal elements they keep for their scans
    // before the total limit stops the compilation.
    for(auto& o:levels_){
      if(u<=budget_.limits.max_total_orbit&&total_units_-l.units<=budget_.limits.max_total_orbit-u)break;
      if(&o==&l||!o.promoted||std::size_t(&o-levels_.data())<pinned_)continue;
      o.stored=o.promoted=false;
      std::vector<T>().swap(o.transversals);std::vector<T>().swap(o.inverses);
      const auto v=units_for(o,o.points.size());total_units_=(total_units_-o.units)+v;o.units=v;
    }
    if(u>budget_.limits.max_total_orbit||total_units_-l.units>budget_.limits.max_total_orbit-u)
      throw ResourceLimit("total orbit limit");
    total_units_=(total_units_-l.units)+u;l.units=u;
  }
  // Keeps the transversal elements of a level whose Schreier pairs are
  // scanned, when they fit the orbit limits.
  void promote(Level& l){
    const auto u=l.points.size()+presence_units(l);
    if(l.stored||!fits(l,u))return;
    total_units_=(total_units_-l.units)+u;l.units=u;
    l.stored=l.promoted=true;
    l.transversals.reserve(l.points.size());l.inverses.reserve(l.points.size());
    l.transversals.push_back(T{});l.inverses.push_back(T{});
    for(std::size_t q=1;q<l.points.size();++q){
      const auto& s=strong_[l.via[q]].e.action;
      l.transversals.push_back(l.parent[q]?product(l.transversals[l.parent[q]],s):s);
      l.inverses.push_back(inverse(l.transversals.back()));
    }
  }
  // The strong generators on the Schreier-tree path from point q back to
  // the base point (last edge first).
  template<class Fn> static void trace(const Level& l,std::size_t q,Fn&& fn){
    for(;q;q=l.parent[q])fn(std::size_t(l.via[q]));
  }
  // The transversal element of point q of level `lev`.
  T transversal(std::size_t lev,std::size_t q,Budget* budget) const {
    const auto& l=levels_[lev];
    if(!q)return identity_;
    if(l.stored)return l.transversals[q];
    std::vector<std::size_t> path;trace(l,q,[&](std::size_t s){path.push_back(s);});
    T t=strong_[path.back()].e.action,scratch;
    for(std::size_t j=path.size()-1;j-->0;){
      if(budget)budget->tick(true);
      t.then_into(strong_[path[j]].e.action,scratch,budget);std::swap(t,scratch);
    }
    return t;
  }
  // One strong generator of each inverse pair.
  bool primary(std::size_t s) const noexcept {return strong_[s].inverse>=s;}
  // A factor of a word: strong generator `s`, or its inverse.
  struct Factor {std::size_t s;bool inverse;};
  // Appends a factor to a product, cancelling it against a trailing inverse
  // (an involution is its own inverse).
  void push_reduced(std::vector<Factor>& seq,Factor f) const {
    if(!seq.empty()){
      const auto& b=seq.back();
      if((b.s==f.s&&b.inverse!=f.inverse)||(b.inverse==f.inverse&&strong_[b.s].inverse==f.s)){seq.pop_back();return;}
    }
    seq.push_back(f);
  }
  Id word_of(const std::vector<Factor>& seq){
    Id w=0;
    for(const auto& f:seq)w=arena_.mul(w,f.inverse?arena_.inv(strong_[f.s].e.word):strong_[f.s].e.word);
    return w;
  }
  // First level of the saturated suffix: levels from it on form a complete
  // chain of the group's pointwise stabilizer, so an element of the group
  // that fixes the base labels before it sifts to the identity.
  std::size_t certified(){
    auto m=levels_.size();
    while(m>0&&saturated(m-1))--m;
    return m;
  }
  // Sifts the element factors_ (its factors in order) through the levels
  // from i up to `end` (certified()) by labels alone: each level needs the
  // image of its base label only, and the inverse transversal elements join
  // the factors (and their positions trail_). `at` is the position
  // of the image at level i when known. Returns the first level whose orbit
  // misses the image, or `end`.
  std::size_t sift_factors(std::size_t i,std::size_t end,Id at,bool known){
    std::size_t t=i;
    for(;t<end;++t){
      if((t>i||!known)&&fixed_[t])continue;
      const auto& lt=levels_[t];
      if(t>i||!known){
        budget_.tick(false);
        const auto& f0=*factors_[0].tab;
        P p{f0.rows[t],signed_&&f0.signs.bit(t)};
        for(std::size_t f=1;f<factors_.size();++f)
          p=factors_[f].strong!=npos?apply(factors_[f].strong,p):action(*factors_[f].tab,p);
        at=lookup(lt,p);
        if(at==none&&!closed(lt)){
          struct Pin {std::size_t& p;~Pin(){p=0;}} pin{pinned_};
          pinned_=t;
          if(pull_point(t,p))at=Id(lt.points.size()-1);
        }
      }
      if(at==none)break;
      if(!at)continue;
      if(lt.stored)factors_.push_back({&lt.inverses[at],lt.parent[at]?npos:strong_[lt.via[at]].inverse});
      else trace(lt,at,[&](std::size_t x){const auto inv=strong_[x].inverse;factors_.push_back({&strong_[inv].e.action,inv});});
      trail_.push_back({t,at});
    }
    return t;
  }
  // The sifted element (the product of the strong generators `seq`, then
  // the inverses along the trail) becomes a strong generator. Lazy word
  // assembly: the arena receives no relation that reduces to the identity.
  void keep_residue(std::vector<Factor> seq){
    T r=*factors_.front().tab,scratch;
    for(std::size_t f=1;f<factors_.size();++f)multiply(r,*factors_[f].tab,scratch);
    for(const auto& [t,at]:trail_)trace(levels_[t],at,[&](std::size_t x){push_reduced(seq,{x,true});});
    add_strong({std::move(r),word_of(seq)});
  }
  // The Schreier generator t_q s t_{qs}^{-1} of level i (point q, generator
  // position g), sifted from level i; a nonidentity residue at min_level or
  // below becomes a strong generator. Returns its level, or npos.
  std::size_t sift_schreier(std::size_t i,std::size_t q,std::size_t g,std::size_t end,std::size_t min_level=0){
    auto& l=levels_[i];
    const auto s=l.generators[g];
    const auto& sa=strong_[s].e.action;
    const auto bi=lookup(l,apply(s,l.points[q]));
    if(bi!=none&&bi&&l.via[bi]==s&&l.parent[bi]==q)return npos;  // a tree edge: the identity
    factors_.clear();trail_.clear();
    if(q){
      if(l.stored)factors_.push_back({&l.transversals[q],l.parent[q]?npos:std::size_t(l.via[q])});
      else{
        trace(l,q,[&](std::size_t x){factors_.push_back({&strong_[x].e.action,x});});
        std::reverse(factors_.begin(),factors_.end());
      }
    }
    factors_.push_back({&sa,s});
    const auto t=sift_factors(i,end,bi,true);
    if(t==end||t<min_level)return npos;
    std::vector<std::size_t> path;std::vector<Factor> seq;
    trace(l,q,[&](std::size_t x){path.push_back(x);});
    for(auto it=path.rbegin();it!=path.rend();++it)push_reduced(seq,{*it,false});
    push_reduced(seq,{s,false});
    keep_residue(std::move(seq));
    return t;
  }
  void add_point(std::size_t lev,const P& beta,std::size_t q,std::size_t s){
    auto& l=levels_[lev];
    charge(l,l.points.size()+1);
    l.points.push_back(beta);l.index.insert(l.points,Id(l.points.size()-1));
    l.parent.push_back(Id(q));l.via.push_back(Id(s));
    if constexpr(W==1)if(!l.present.empty()){const auto x=presence_key(beta);l.present[x>>6]|=U64(1)<<(x&63);}
    if(l.stored){
      l.transversals.push_back(q?product(l.transversals[q],strong_[s].e.action):strong_[s].e.action);
      l.inverses.push_back(inverse(l.transversals.back()));
    }
    if(l.points.size()==kStoredLabels){
      add_presence(l);
      if(lev>0)ensure_family();
      if(stop_[lev]==npos&&!family_.empty())stop_[lev]=counted_bound(lev,npos);
    }
    // An orbit at half its bound reserves the rest, so its vectors do not
    // grow past it.
    if(stop_[lev]!=npos&&l.points.size()>kStoredLabels&&2*l.points.size()==stop_[lev]+(stop_[lev]&1U)&&fits(l,units_for(l,stop_[lev]))){
      l.index.reserve(l.points,stop_[lev]);l.points.reserve(stop_[lev]);
      l.parent.reserve(stop_[lev]);l.via.reserve(stop_[lev]);
    }
  }
  // Adds label beta to an orbit when a generator maps a found label (one
  // before `older`, which bounds the tree depth by the passes) to it;
  // returns whether it did.
  bool pull_point(std::size_t lev,const P& beta,std::size_t older=npos,std::size_t tries=npos){
    auto& l=levels_[lev];
    // The latest generators first: residues of Schreier generators move
    // labels far.
    for(std::size_t o=l.generators.size();o-->0&&tries-->0;){
      const auto s=l.generators[o];
      const auto u=apply(strong_[s].inverse,beta);
      if(!present(l,u))continue;
      const auto at=lookup(l,u);
      if(at<older){add_point(lev,beta,at,s);return true;}
    }
    return false;
  }
  bool closed(const Level& l) const noexcept {return l.closed_upto==l.points.size()&&l.expanded==l.generators.size();}
  // Extend the orbit and Schreier tree of base point `lev` under the strong
  // generators that fix the earlier base points. Existing points keep their
  // transversal elements, so Schreier pairs checked before stay checked.
  //
  // The orbit grows breadth-first until half its bound is found, then from
  // the missing labels: each bound label not yet found looks for a found
  // preimage under one generator, far cheaper once most labels are found. A
  // level that reaches its bound holds every label any generator can reach;
  // otherwise every label found takes every generator.
  void extend_level(std::size_t lev){
    budget_.check_time();
    auto& l=levels_[lev];
    for(;l.scanned_strong<strong_.size();++l.scanned_strong)
      if(strong_[l.scanned_strong].level>=lev)l.generators.push_back(l.scanned_strong);
    // Trees take the generators with the shortest words first, which keeps
    // transversal words short.
    if(l.order.size()!=l.generators.size()){
      l.order.resize(l.generators.size());
      for(std::size_t g=0;g<l.order.size();++g)l.order[g]=g;
      std::stable_sort(l.order.begin(),l.order.end(),[&](std::size_t a,std::size_t b){
        return arena_.leaves[strong_[l.generators[a]].e.word]<arena_.leaves[strong_[l.generators[b]].e.word];});
    }
    if(l.points.empty()){
      charge(l,1);
      P b;b.bits.set(lev);
      l.points.push_back(b);l.index.insert(l.points,0);l.parent.push_back(0);l.via.push_back(0);
      // Root index 0 is the implicit identity: avoid a dense identity allocation
      // at every fixed base point, especially with many idle logical qubits.
      l.transversals.push_back(T{});l.inverses.push_back(T{});
    }
    const auto full=[&]{return l.points.size()==stop_[lev];};
    const auto half=[&]{return stop_[lev]!=npos&&2*l.points.size()>=stop_[lev];};
    const auto grow=[&](std::size_t q,std::size_t from,bool primaries){
      const auto alpha=l.points[q];  // a copy: the label list may reallocate
      for(std::size_t o=0;o<l.order.size()&&!full();++o){
        if(l.order[o]<from)continue;
        const auto s=l.generators[l.order[o]];
        // A finite orbit closed under s is closed under s^-1.
        if(primaries&&!primary(s))continue;
        const auto beta=apply(s,alpha);
        if(!present(l,beta))add_point(lev,beta,q,s);
      }
    };
    if(!full()){
      // Labels closed before take the generators added since; the labels
      // after them take every generator, breadth-first until half the bound
      // is found.
      for(std::size_t q=0;q<l.closed_upto&&!full();++q)grow(q,l.expanded,true);
      l.expanded=l.generators.size();
      // (Large orbits take one generator of each inverse pair.)
      for(;l.cursor<l.points.size()&&!full()&&!half();++l.cursor)grow(l.cursor,0,l.points.size()>kStoredLabels);
      // Then passes over the missing labels, each trying kPullTries
      // generators; a pass that finds fewer than 1/kPullYield of the labels
      // still missing hands over to a breadth-first batch, and so on until
      // the bound is reached or every label found has taken every generator.
      while(half()&&!full()&&l.cursor<l.points.size()){
        const auto missing=stop_[lev]-l.points.size(),before=l.points.size();
        for_each_candidate(family_,k_,lev,kBoundBits,budget_,[&](const Bits<W>& v){
          for(unsigned sign=0;sign<(signed_?2U:1U);++sign){
            const P beta{v,sign!=0};
            if(!present(l,beta))pull_point(lev,beta,before,kPullTries);
          }
          return !full();
        });
        if((l.points.size()-before)*kPullYield>=missing)continue;
        const auto batch=l.cursor+std::max<std::size_t>(kStoredLabels,(l.points.size()-l.cursor)/4);
        for(;l.cursor<l.points.size()&&l.cursor<batch&&!full();++l.cursor)grow(l.cursor,0,true);
      }
      for(;l.cursor<l.points.size()&&!full();++l.cursor)grow(l.cursor,0,true);
    }
    l.closed_upto=l.cursor=l.points.size();l.expanded=l.generators.size();
  }
  // Sift the unchecked Schreier generators of level `i` through the deeper
  // levels. A generator with a nonidentity residual becomes a strong
  // generator; returns its level, or `npos` when every Schreier generator
  // sifts to the identity or the levels from i have the full group's orbits.
  std::size_t verify_level(std::size_t i){
    auto& l=levels_[i];
    // A singleton orbit fixes this point already; its Schreier generators
    // are the same generators already present at the next level.
    if(l.points.size()<=1||saturated_from(i))return npos;
    if(!family_ready_&&(l.points.size()*l.generators.size()+stats_.schreier_candidates>kFamilyPairs)){
      ensure_family();
      if(saturated_from(i))return npos;
    }
    // Before scanning a large level whose lower levels are short of their
    // bounds, probe Schreier generators of the first level, which generate
    // the stabilizer of e_0: a strong generator missing deep down otherwise
    // costs a full scan of every level above it.
    if(i>0&&l.points.size()*l.generators.size()>kProbeMinPairs){
      // The Schreier pairs of the levels above, nearest level and shallowest
      // points first, up to 1/kProbeShare of the pairs of level i; only a
      // residue at level i or below changes what the scan checks.
      const auto end=certified();
      std::size_t budget=l.points.size()*l.generators.size()/kProbeShare;
      for(std::size_t q=0;budget;++q){
        bool any=false;
        for(std::size_t p=i;p-->0&&budget;){
          const auto& u=levels_[p];
          if(q>=u.points.size()||u.points.size()<2)continue;
          any=true;
          for(std::size_t g=0;g<u.generators.size()&&budget;++g){
            if(!primary(u.generators[g]))continue;
            --budget;++stats_.probes;
            const auto level=sift_schreier(p,q,g,end,i);
            if(level!=npos)return level;
          }
        }
        if(!any)break;
      }
    }
    l.checked.resize(l.points.size(),0);
    const auto end=certified();
    // A scan that has sifted as many pairs as the level has labels keeps the
    // transversal elements (when they fit): products then replace paths.
    std::size_t sifted=0;
    for(std::size_t q=0;q<l.points.size();++q){
      for(std::size_t g=l.checked[q];g<l.generators.size();++g){
        l.checked[q]=Id(g+1);  // a pair with a nonidentity residual is settled by the strong generator it adds
        // Schreier's lemma needs one of each inverse pair (finite groups).
        if(!primary(l.generators[g]))continue;
        if(++sifted==l.points.size())promote(l);
        ++stats_.schreier_candidates;
        const auto level=sift_schreier(i,q,g,end);
        if(level!=npos)return level;
      }
    }
    return npos;
  }
  // Schreier-Sims from the deepest base point up: levels below `i` form a
  // complete chain of their subgroup. A new strong generator at level `t`
  // (t > i, since it fixes the base points up to i) changes levels 0..t
  // only, so the levels below t stay complete and the ascent resumes at t.
  // Levels grow in place, so every orbit point and every Schreier pair is
  // processed once, however many strong generators are added.
  void complete(const std::vector<std::vector<Element>>& by_level){
    levels_.clear();levels_.resize(2*k_);
    for(std::size_t lev=2*k_;lev-->0;){
      extend_level(lev);
      for(const auto& e:by_level[lev]){
        if(known_.count(e.action))continue;
        const auto at=lookup(levels_[lev],P{e.action.rows[lev],signed_&&e.action.signs.bit(lev)});
        if(at==none){
          add_strong(e);
          extend_level(lev);
          continue;
        }
        const auto end=certified();
        factors_.clear();trail_.clear();
        factors_.push_back({&e.action,npos});
        const auto t=sift_factors(lev,end,at,true);
        if(t<end){
          T r=e.action,scratch;
          for(std::size_t f=1;f<factors_.size();++f)multiply(r,*factors_[f].tab,scratch);
          std::vector<Factor> seq;
          for(const auto& [tl,tat]:trail_)trace(levels_[tl],tat,[&](std::size_t x){push_reduced(seq,{x,true});});
          const auto before=strong_.size();
          add_strong({std::move(r),arena_.mul(e.word,word_of(seq))});
          if(strong_.size()>before){
            const auto r_lev=strong_[before].level;
            for(std::size_t j=r_lev+1;j-->lev;)extend_level(j);
          }
        }
      }
    }
    inputs_ready_=true;
    for(std::size_t j=1;j<levels_.size();++j)
      if(levels_[j].points.size()>=kStoredLabels){ensure_family();break;}
    ascend(2*k_);
  }
  // Level i reaches its bound by what is already counted (no new count:
  // this runs after a stop).
  bool known_saturated(std::size_t i) const noexcept {
    const auto n=levels_[i].points.size();
    return n==stop_[i]||n==bound_[i]||(seen_[i]==n&&reached_[i]);
  }
  // Records what a stopped compilation knows: the orbits found, the strong
  // generators, the probes and the levels certified by their bounds.
  void record_stop() noexcept {
    try{
      auto& out=stopped_statistics();
      stats_.complete=false;stats_.order.clear();
      stats_.orbit_lengths.clear();
      for(const auto& l:levels_)stats_.orbit_lengths.push_back(l.points.size());
      auto m=levels_.size();
      while(m>0&&known_saturated(m-1))--m;
      stats_.bound_levels=levels_.size()-m;
      stats_.orbit_bound=!levels_.empty()&&m==0;
      stats_.strong_generators=strong_.size();stats_.slp_nodes=arena_.nodes.size();
      stats_.work=budget_.work;stats_.products=budget_.products;stats_.actions=budget_.actions;
      out.stats=stats_;out.k=k_;out.exact=signed_;out.set=true;
    }catch(...){
      stopped_statistics().set=false;  // out of memory while recording: report none
    }
  }
  // The ascent of complete() from level `next`: the levels below it already
  // form a complete chain of their subgroup.
  void ascend(std::size_t next){
    ++stats_.passes;
    while(next>0){
      const auto i=next-1;
      extend_level(i);
      const auto t=verify_level(i);
      if(t==npos){next=i;continue;}
      ++stats_.passes;
      next=t+1;
    }
    budget_.check_time();
    stats_.orbit_lengths.clear();
    for(const auto& l:levels_)stats_.orbit_lengths.push_back(l.points.size());
    stats_.order=decimal_product(stats_.orbit_lengths);stats_.strong_generators=strong_.size();
    stats_.bound_levels=levels_.size()-certified();
    stats_.orbit_bound=stats_.bound_levels==levels_.size()&&!levels_.empty();
    stats_.slp_nodes=arena_.nodes.size();stats_.work=budget_.work;
    stats_.products=budget_.products;stats_.actions=budget_.actions;
  }
 public:
  Group(std::vector<T> inputs,std::size_t k,bool exact,Limits limits,Budget::Clock::time_point begun=Budget::Clock::now())
      : originals_(std::move(inputs)),k_(k),signed_(exact),identity_(T::identity(k,exact)),budget_(limits,begun),arena_(limits.max_slp){
    if(originals_.size()>limits.max_generators)throw ResourceLimit("input generator limit");
    for(std::size_t i=0;i<originals_.size();++i){
      budget_.check_time();auto& g=originals_[i];g.validate(&budget_);
      if(g.k!=k_||g.signed_mode!=signed_)throw std::invalid_argument("inconsistent generators");
    }
    try{
      choose_frame();
      for(auto& g:originals_)g=reframe(g,frame_);
      compute_bounds();
      std::vector<std::vector<Element>> by_level(2*k_);
      for(std::size_t i=0;i<originals_.size();++i){
        const auto w=arena_.add({Op::generator,Id(i),0});
        const auto lev=originals_[i].first_moved();
        if(lev<2*k_)by_level[lev].push_back({originals_[i],w});
      }
      complete(by_level);
    }catch(...){record_stop();throw;}
  }
  // Adds generators to the complete chain and completes it again under a
  // fresh budget. A new strong generator at level t changes levels 0..t
  // only, so the ascent resumes above the deepest one; existing orbit points
  // and checked Schreier pairs are kept.
  void extend(const std::vector<T>& inputs,Limits limits,Budget::Clock::time_point begun=Budget::Clock::now()){
    budget_=Budget(limits,begun);
    try{
      for(const auto& g:inputs){
        budget_.check_time();g.validate(&budget_);
        if(g.k!=k_||g.signed_mode!=signed_)throw std::invalid_argument("inconsistent generators");
      }
      if(originals_.size()+inputs.size()>limits.max_generators)throw ResourceLimit("input generator limit");
      if(arena_.nodes.size()>limits.max_slp)throw ResourceLimit("SLP node limit");
      arena_.limit=limits.max_slp;
      const auto old_originals=originals_.size();
      std::size_t next=0;
      for(const auto& g:inputs){
        const auto before=strong_.size();
        originals_.push_back(reframe(g,frame_));
        add_strong({originals_.back(),arena_.add({Op::generator,Id(originals_.size()-1),0})});
        for(auto s=before;s<strong_.size();++s)next=std::max(next,strong_[s].level+1);
      }
      if(!next)return;
      retain_invariant(old_originals);
      extend_level(0);
      for(std::size_t i=next;i-->1;)extend_level(i);
      ascend(next);
    }catch(const std::invalid_argument&){
      throw;
    }catch(...){record_stop();throw;}
  }
  void note_stop() noexcept{record_stop();}
  const Statistics& statistics() const noexcept{return stats_;}
  bool is_abelian(Budget* budget=nullptr) const {
    for(std::size_t i=0;i<originals_.size();++i)for(std::size_t j=i+1;j<originals_.size();++j) {
      if(budget)budget->tick(true);
      auto ab=originals_[i].then(originals_[j],budget);
      if(budget)budget->tick(true);
      if(ab!=originals_[j].then(originals_[i],budget))return false;
    }
    if(budget)budget->check_time();
    return true;
  }
  // Histogram {element order: count} over at most `limit` elements: each element's powers are
  // composed until the identity. Every element of a finite group reaches it.
  std::map<std::size_t,std::size_t> element_orders(std::size_t limit,Budget* budget=nullptr) const {
    std::map<std::size_t,std::size_t> histogram;
    for_each_element([&](const T& element){
      T power=element;
      std::size_t order=1;
      while(!power.is_identity()){
        if(budget)budget->tick(true);
        power=power.then(element,budget);
        ++order;
      }
      ++histogram[order];
    },limit,budget);
    if(budget)budget->check_time();
    return histogram;
  }
  // Visit every element exactly once as a product of transversal
  // representatives (deepest level first, matching the sift order). Stops
  // after `limit` elements; returns the number visited.
  template<class Fn> std::size_t for_each_element(Fn&& fn,std::size_t limit,Budget* budget=nullptr) const {
    const auto depth=levels_.size();
    std::vector<std::size_t> idx(depth,0);
    std::size_t count=0;
    for(;;){
      if(count>=limit) return count;
      if(budget) budget->check_time();
      T e=identity_;
      for(std::size_t i=depth;i-->0;){
        if(idx[i]){
          if(budget) budget->tick(true);
          e=e.then(transversal(i,idx[i],budget),budget);
        }
      }
      fn(reframe(e,unframe_));++count;
      std::size_t i=0;
      for(;i<depth;++i){
        if(++idx[i]<levels_[i].points.size()) break;
        idx[i]=0;
      }
      if(i==depth) return count;
    }
  }
  // Immutable after compile; independent concurrent queries have no shared writes.
  Answer membership(const T& target,bool with_word=true,bool verify=true,std::size_t max_certificate_nodes=1000000,Budget* budget=nullptr) const {
    target.validate(budget);
    if(target.k!=k_||target.signed_mode!=signed_)throw std::invalid_argument("target dimension/phase mismatch");
    const T framed=reframe(target,frame_);
    T r=framed,scratch;std::vector<std::size_t> trail;Answer out;
    const auto apply=[&](const T& b){if(budget)budget->tick(true);r.then_into(b,scratch,budget);std::swap(r,scratch);};
    for(std::size_t i=0;i<levels_.size();++i){
      if(budget) budget->tick(false);
      const auto& l=levels_[i];
      const auto t=lookup(l,P{r.rows[i],signed_&&r.signs.bit(i)});
      if(t==none){out.failure_level=i;return out;}
      if(!t)continue;
      if(l.stored){apply(l.inverses[t]);trace(l,t,[&](std::size_t s){trail.push_back(s);});}
      else trace(l,t,[&](std::size_t s){apply(strong_[strong_[s].inverse].e.action);trail.push_back(s);});
    }
    if(!r.is_identity())throw std::logic_error("faithful-base sift left a residue");
    out.member=true;
    if(with_word){
      // target = u_last ... u_0, and each transversal element is its path
      // from the base point: the trail reversed.
      std::vector<Factor> seq;seq.reserve(trail.size());
      for(auto it=trail.rbegin();it!=trail.rend();++it)push_reduced(seq,{*it,false});
      std::vector<Id> roots;roots.reserve(seq.size());
      for(const auto& f:seq)roots.push_back(strong_[f.s].e.word);
      out.word=arena_.word(roots,max_certificate_nodes,budget);
      if(verify){if(out.word.evaluate(originals_,k_,signed_,budget)!=framed)throw std::logic_error("SLP replay failed");out.word_verified=true;}
    }
    if(budget)budget->check_time();
    return out;
  }
};
}  // namespace logical_group
