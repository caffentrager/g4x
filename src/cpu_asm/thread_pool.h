#pragma once

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <climits>
#include <cstdint>

namespace g4x::cpu {

// Persistent spin-barrier thread pool pinned to Ryzen 5 5600 physical cores 0..5.
// Calling thread executes slice 0 on core 0; worker threads execute slices 1..(n-1).
// Zero mutex/futex overhead in the dispatch hot path.
class SpinPool {
 public:
  using TaskFn = void (*)(void* ctx, int tid, int nthreads);

  explicit SpinPool(int nthreads = 6) : nthreads_(nthreads < 1 ? 1 : (nthreads > 6 ? 6 : nthreads)) {
    pin_current_thread(0);
    if (nthreads_ > 1) {
      threads_ = new pthread_t[static_cast<size_t>(nthreads_ - 1)];
      args_ = new WorkerArg[static_cast<size_t>(nthreads_ - 1)];
      for (int i = 1; i < nthreads_; ++i) {
        args_[i - 1].pool = this;
        args_[i - 1].tid = i;
        pthread_create(&threads_[i - 1], nullptr, &SpinPool::worker_entry, &args_[i - 1]);
      }
      // Wait for all workers to enter spin loop
      while (ready_.load(std::memory_order_acquire) < nthreads_ - 1) {
        _mm_pause();
      }
    }
  }

  ~SpinPool() {
    if (nthreads_ > 1) {
      stop_.store(true, std::memory_order_release);
      epoch_.fetch_add(1, std::memory_order_seq_cst);
      if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_), FUTEX_WAKE_PRIVATE, INT_MAX,
                  nullptr, nullptr, 0);
      }
      for (int i = 1; i < nthreads_; ++i) {
        pthread_join(threads_[i - 1], nullptr);
      }
      delete[] threads_;
      delete[] args_;
    }
  }

  SpinPool(const SpinPool&) = delete;
  SpinPool& operator=(const SpinPool&) = delete;

  int num_threads() const { return nthreads_; }

  void parallel_for(TaskFn fn, void* ctx) {
    if (nthreads_ == 1) {
      fn(ctx, 0, 1);
      return;
    }
    fn_.store(fn, std::memory_order_relaxed);
    ctx_.store(ctx, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_), FUTEX_WAKE_PRIVATE, INT_MAX,
                nullptr, nullptr, 0);
    }

    fn(ctx, 0, nthreads_);

    const int workers = nthreads_ - 1;
    while (done_.load(std::memory_order_acquire) < workers) {
      _mm_pause();
    }
  }

 private:
  struct WorkerArg {
    SpinPool* pool;
    int tid;
  };

  static void pin_current_thread(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  }

  static void* worker_entry(void* raw) {
    auto* arg = static_cast<WorkerArg*>(raw);
    SpinPool* pool = arg->pool;
    const int tid = arg->tid;
    pin_current_thread(tid);
    pool->ready_.fetch_add(1, std::memory_order_release);

    uint32_t seen = 0;
    constexpr int kMaxIdleSpins = 1500000;  // ~20ms hot spin during active inference, then 0% CPU futex sleep
    for (;;) {
      uint32_t cur = pool->epoch_.load(std::memory_order_acquire);
      int spins = 0;
      while (cur == seen) {
        if (++spins < kMaxIdleSpins) {
          _mm_pause();
        } else {
          pool->sleeping_.fetch_add(1, std::memory_order_seq_cst);
          cur = pool->epoch_.load(std::memory_order_seq_cst);
          if (cur == seen && !pool->stop_.load(std::memory_order_acquire)) {
            ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&pool->epoch_), FUTEX_WAIT_PRIVATE,
                      seen, nullptr, nullptr, 0);
          }
          pool->sleeping_.fetch_sub(1, std::memory_order_relaxed);
          spins = 0;
        }
        cur = pool->epoch_.load(std::memory_order_acquire);
      }
      seen = cur;
      if (pool->stop_.load(std::memory_order_acquire)) break;

      TaskFn fn = pool->fn_.load(std::memory_order_relaxed);
      void* ctx = pool->ctx_.load(std::memory_order_relaxed);
      fn(ctx, tid, pool->nthreads_);
      pool->done_.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
  }

  int nthreads_ = 1;
  pthread_t* threads_ = nullptr;
  WorkerArg* args_ = nullptr;

  alignas(64) std::atomic<uint32_t> epoch_{0};
  alignas(64) std::atomic<int> sleeping_{0};
  alignas(64) std::atomic<int> ready_{0};
  alignas(64) std::atomic<int> done_{0};
  alignas(64) std::atomic<bool> stop_{false};
  alignas(64) std::atomic<TaskFn> fn_{nullptr};
  alignas(64) std::atomic<void*> ctx_{nullptr};
};

}  // namespace g4x::cpu
