// Ordered queries on one immutable chain for the nanobind module.
#pragma once
#include "logical_group_engine.hpp"
#include <algorithm>
#include <exception>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace logical_group {
inline void validate_threads(int threads) {
  if(threads<1 || threads>1024)throw std::invalid_argument("threads must be in [1,1024]");
#if !defined(_OPENMP)
  if(threads!=1)throw std::invalid_argument("multiple threads require an OpenMP build");
#endif
}
struct Batch {
  std::vector<Answer> answers;
  std::exception_ptr error;
};
#if defined(_OPENMP)
// Keep the team in a separate, non-inlined function: Clang otherwise hoists
// __kmpc_global_thread_num into the serial entry, initializing OpenMP there.
template<class Run>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void query_parallel(const Run& run,std::size_t count,int workers,Limits limits,
                           Budget::Clock::time_point begun,SharedBudget& shared) {
  if(omp_in_parallel())workers=1;
  shared.workers=static_cast<std::size_t>(std::max(1,workers));
  const std::int64_t chunk=std::clamp<std::int64_t>(
      static_cast<std::int64_t>(count)/(4*static_cast<std::int64_t>(workers)),1,64);
#pragma omp parallel num_threads(workers)
  {
    Budget budget(limits,begun,&shared);
#pragma omp for schedule(dynamic,chunk) nowait
    for(std::int64_t i=0;i<static_cast<std::int64_t>(count);++i)run(std::size_t(i),budget);
    budget.release_shared_credit();
  }
}
#endif
inline Batch query_many(const Engine& engine,const std::uint8_t* targets,std::size_t count,
                        const std::uint8_t* signs,bool with_word,bool verify,std::size_t max_nodes,
                        Limits limits,int threads=1) {
  validate_threads(threads);limits.validate();
  if(!max_nodes || max_nodes>std::numeric_limits<Id>::max())throw std::invalid_argument("invalid certificate node cap");
  const auto d=2*engine.k;
  if(count>std::size_t(std::numeric_limits<std::int64_t>::max()) ||
     (d && count>std::numeric_limits<std::size_t>::max()/(d*d)))
    throw std::invalid_argument("target stack size overflow");
  if(d && count && !targets)throw std::invalid_argument("null target buffer");
  Batch out;
  out.answers.resize(count);
  if(!count)return out;
  SharedBudget shared;
  const auto begun=Budget::Clock::now();
  const auto run=[&](std::size_t i,Budget& budget) {
    if(shared.cancelled.load(std::memory_order_relaxed))return;
    try {
      out.answers[i]=engine.query(d?targets+i*d*d:nullptr,signs&&d?signs+i*d:nullptr,
                                  with_word,verify,max_nodes,&budget);
    } catch(...) {
      // Only the first failing worker owns the exception; no limit is ever
      // encoded as a nonmember.
      if(!shared.cancelled.exchange(true,std::memory_order_relaxed))out.error=std::current_exception();
    }
  };
  // Stay serial on trivial groups or batches too small to repay OpenMP team
  // launch, and scale workers to actual target count and work volume.
  int workers=1;
  if(threads>1 && count>=2U && !engine.stats().orbit_lengths.empty()) {
    const std::size_t k=static_cast<std::size_t>(engine.k);
    const std::size_t k2=k*k;
    const std::size_t work_cap=k2?(count>(std::numeric_limits<std::size_t>::max()/k2)
                                       ?static_cast<std::size_t>(threads)
                                       :(count*k2)/65536U)
                                  :0U;
    const std::size_t useful=std::min<std::size_t>(count,work_cap);
    if(useful>=2U) {
      workers=static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads),useful));
    }
  }
  if(workers==1) {
    Budget budget(limits,begun);
    for(std::size_t i=0;i<count && !shared.cancelled.load(std::memory_order_relaxed);++i)run(i,budget);
  } else {
#if defined(_OPENMP)
    query_parallel(run,count,workers,limits,begun,shared);
#endif
  }
  return out;
}
} // namespace logical_group
