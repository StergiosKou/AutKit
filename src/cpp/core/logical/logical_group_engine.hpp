// Byte-stack parsing and packed-width dispatch for the nanobind module.
#pragma once
#include <memory>
#include <stdexcept>
#include "group.hpp"

namespace logical_group {
inline constexpr std::size_t max_logical_qubits = 1024;
inline void validate_qubits(std::size_t k) {
  if(k > max_logical_qubits) throw std::invalid_argument("logical group supports 0 <= k <= 1024");
}

struct Engine {
  std::size_t k;
  bool exact;
  Engine(std::size_t kk,bool ee):k(kk),exact(ee){}
  virtual ~Engine() = default;
  virtual const Statistics& stats() const = 0;
  virtual bool is_abelian(Budget*) const = 0;
  virtual Answer query(const std::uint8_t*,const std::uint8_t*,bool,bool,std::size_t,Budget* = nullptr) const = 0;
  virtual std::size_t elements(std::vector<std::uint8_t>&,std::size_t,Budget* = nullptr) const = 0;
  virtual std::map<std::size_t,std::size_t> element_orders(std::size_t,Budget*) const = 0;
  virtual void extend(const std::uint8_t*,std::size_t,const std::uint8_t*,Limits) = 0;
};

// Extends `engine` in place. Refused input (std::invalid_argument) is raised
// before the chain changes; any other failure (a resource limit, bad_alloc)
// can leave the chain half-extended, so the engine is discarded.
inline void extend_or_discard(std::unique_ptr<Engine>& engine,const std::uint8_t* p,std::size_t count,
                              const std::uint8_t* signs,Limits limits) {
  try {
    engine->extend(p,count,signs,limits);
  } catch(const std::invalid_argument&) {
    throw;
  } catch(...) {
    engine.reset();
    throw;
  }
}

template<std::size_t W> struct EngineImpl final : Engine {
  Group<W> group;
  static std::vector<Tableau<W>> parse(const std::uint8_t* p,std::size_t count,std::size_t k,bool exact,
                                       const std::uint8_t* signs,Limits limits,Budget::Clock::time_point begun) {
    Budget budget(limits,begun);
    const auto d=2*k;
    if(count>limits.max_generators) throw ResourceLimit("input generator limit");
    if(d && count>std::numeric_limits<std::size_t>::max()/(d*d))
      throw std::invalid_argument("generator stack size overflow");
    std::vector<Tableau<W>> out;out.reserve(count);
    for(std::size_t i=0;i<count;++i) {
      budget.check_time();
      out.push_back(Tableau<W>::parse_bytes(d&&p?p+i*d*d:nullptr,k,exact,
                                          d&&signs?signs+i*d:nullptr,&budget));
    }
    return out;
  }
  EngineImpl(const std::uint8_t* p,std::size_t count,std::size_t k,bool exact,const std::uint8_t* signs,
             Limits limits,Budget::Clock::time_point begun)
      :Engine(k,exact),group(parse(p,count,k,exact,signs,limits,begun),k,exact,limits,begun){}
  const Statistics& stats() const override{return group.statistics();}
  bool is_abelian(Budget* budget) const override{return group.is_abelian(budget);}
  Answer query(const std::uint8_t* p,const std::uint8_t* signs,bool word,bool verify,std::size_t cap,
               Budget* budget=nullptr) const override {
    if(!cap || cap>std::numeric_limits<Id>::max()) throw std::invalid_argument("invalid certificate node cap");
    if(budget)budget->check_time();
    return group.membership(Tableau<W>::parse_bytes(p,k,exact,signs,budget),word,verify,cap,budget);
  }
  void extend(const std::uint8_t* p,std::size_t count,const std::uint8_t* signs,Limits limits) override {
    limits.validate();
    const auto begun=Budget::Clock::now();
    std::vector<Tableau<W>> parsed;
    try {
      parsed=parse(p,count,k,exact,signs,limits,begun);
    } catch(const std::invalid_argument&) {
      throw;
    } catch(...) {
      group.note_stop();
      throw;
    }
    group.extend(parsed,limits,begun);
  }
  std::map<std::size_t,std::size_t> element_orders(std::size_t limit,Budget* budget) const override {
    return group.element_orders(limit,budget);
  }
  std::size_t elements(std::vector<std::uint8_t>& out,std::size_t limit,Budget* budget=nullptr) const override {
    const auto d=2*k;
    // The enumeration visits the product of the orbit lengths, capped at limit.
    std::size_t total=1;
    for(const auto len:group.statistics().orbit_lengths){
      if(len && total>limit/len){total=limit;break;}
      total*=len;
    }
    total=std::min(total,limit);
    const std::size_t element_bytes=d*d+(exact?d:0);
    if(element_bytes && total<=(std::numeric_limits<std::size_t>::max()-out.size())/element_bytes)
      out.reserve(out.size()+total*element_bytes);
    return group.for_each_element([&](const Tableau<W>& t){
      for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)
        out.push_back(static_cast<std::uint8_t>(t.rows[i].bit(j)));
      if(exact)for(std::size_t i=0;i<d;++i)out.push_back(static_cast<std::uint8_t>(t.signs.bit(i)));
    },limit,budget);
  }
};

inline std::unique_ptr<Engine> create_engine(const std::uint8_t* p,std::size_t count,std::size_t k,bool exact,
                                             const std::uint8_t* signs,Limits limits) {
  validate_qubits(k);limits.validate();
  const auto begun=Budget::Clock::now();
  if(k<=32)return std::make_unique<EngineImpl<1>>(p,count,k,exact,signs,limits,begun);
  if(k<=64)return std::make_unique<EngineImpl<2>>(p,count,k,exact,signs,limits,begun);
  if(k<=128)return std::make_unique<EngineImpl<4>>(p,count,k,exact,signs,limits,begun);
  if(k<=256)return std::make_unique<EngineImpl<8>>(p,count,k,exact,signs,limits,begun);
  if(k<=512)return std::make_unique<EngineImpl<16>>(p,count,k,exact,signs,limits,begun);
  return std::make_unique<EngineImpl<32>>(p,count,k,exact,signs,limits,begun);
}
}  // namespace logical_group
