/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "io_exec/contract_provider.hpp"
#include "io_exec/manager.hpp"
#include "io_exec/readahead_scheduler.hpp"
#include "io_exec/split_io.hpp"

#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/range.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sirius::io_exec {

namespace detail {
struct readahead_core;
}  // namespace detail

/// One split's interest in the ranges of one file, and the read-ahead issued
/// for it.
///
/// Installed before the split is published (@c readahead_driver::install):
/// it records what the split will read and allocates nothing.  @ref publish
/// makes it a candidate; @ref retire -- consumed, rejected at publication,
/// disposed, whichever comes first -- drops it, and with it the bytes staged
/// for it.
///
/// Thread safety: every member may be called concurrently.
class readahead_interest : public std::enable_shared_from_this<readahead_interest> {
 public:
  readahead_interest(std::weak_ptr<detail::readahead_core> core,
                     readahead_scheduler::source_id source,
                     std::shared_ptr<query_session> session,
                     split_source from,
                     std::vector<cucascade::io::range> ranges,
                     int gpu);
  /// Retires the interest.
  ~readahead_interest();
  readahead_interest(readahead_interest const&)            = delete;
  readahead_interest& operator=(readahead_interest const&) = delete;

  /// The split is visible to its consumer: read-ahead may issue for it from
  /// now on.  Never waits.  A second call, and a call after @ref retire, do
  /// nothing.
  void publish();

  /// The consumer has reached the split: nothing more is read ahead for it,
  /// and what was staged stays for the consumer.
  void overtake() noexcept;

  /// The consumer brought @p ranges to their destinations: what was staged
  /// for them goes back now, while the rest of the split is still being read.
  void consumed(std::span<cucascade::io::range const> ranges);

  /// Drop the interest.  Bytes not issued yet are forgotten at once; an
  /// extent on a driver finishes and is dropped then.  Idempotent.
  void retire() noexcept;
  [[nodiscard]] bool retired() const noexcept { return _retired.load(std::memory_order_acquire); }

  /// Extents read-ahead still has to issue for this split.
  [[nodiscard]] std::size_t pending() const { return _handle.pending_speculative(); }
  /// Coverage of the split's extents right now.
  [[nodiscard]] cucascade::io::handle_coverage coverage() const { return _handle.coverage(); }

 private:
  friend struct detail::readahead_core;

  /// Borrow once and issue one window.  Runs on the scheduler, never waits.
  [[nodiscard]] readahead_outcome issue(detail::readahead_core& core);

  std::weak_ptr<detail::readahead_core> _core;
  readahead_scheduler::source_id _source;
  std::shared_ptr<query_session> _session;
  int _gpu;
  split_handle _handle;
  std::atomic<bool> _retired{false};
  /// The scheduler's name for this interest; 0 until published.  Guarded by
  /// the core's mutex.
  std::uint64_t _id{0};
};

/// Read-ahead on the leased path, for every query of the runtime.
///
/// It joins the three pieces the leased path reads ahead with: the scheduler,
/// which decides whose turn it is and sleeps between events; the session,
/// which lends a unit and a window only out of what nothing protected could
/// use; and the split's handle, which issues what demand has not taken over.
/// A window that was borrowed returns its unit when the physical read is over;
/// its blocks stay with the extents read into them until the last split
/// interested in them retires.
///
/// Host-only, and usable without its thread (@ref run_pass) so that tests are
/// deterministic.
class readahead_driver {
 public:
  using source_id = readahead_scheduler::source_id;

  /// @param threaded start the scheduling thread; without it the owner calls
  ///        @ref run_pass
  readahead_driver(io_exec_manager& manager,
                   std::shared_ptr<contract_provider> provider,
                   bool threaded = true);
  /// Stops scheduling.  Interests may outlive the driver; they then only
  /// record and retire.
  ~readahead_driver();
  readahead_driver(readahead_driver const&)            = delete;
  readahead_driver& operator=(readahead_driver const&) = delete;

  /// Register one scan source: its query and its rank in the execution order
  /// (lower runs earlier).
  [[nodiscard]] source_id add_source(std::uint64_t query, std::uint64_t order);

  /// The source's remaining candidates are void: its query is over.
  void close_source(source_id source);

  /// Install a split's interest in @p ranges of @p from, for a task of @p gpu.
  /// Call it before the split is published, outside any publication gate: it
  /// registers interest and allocates nothing.  @p ranges are sorted by offset
  /// and do not overlap (@c normalize_ranges).
  [[nodiscard]] std::shared_ptr<readahead_interest> install(
    source_id source,
    std::shared_ptr<query_session> session,
    split_source from,
    std::vector<cucascade::io::range> ranges,
    int gpu);

  /// Stop scheduling and join the thread.  Idempotent.
  void stop() noexcept;

  /// One scheduling pass on the calling thread.  @return windows started.
  std::size_t run_pass();

  struct counters {
    /// Windows issued, and how they ended.
    std::uint64_t windows_started{0};
    std::uint64_t windows_completed{0};
    std::uint64_t windows_failed{0};
    /// Bytes the transport moved for read-ahead, gaps included.
    std::uint64_t physical_bytes{0};
    /// Interests installed, published and retired.
    std::uint64_t installed{0};
    std::uint64_t published{0};
    std::uint64_t retired{0};
    /// Attempts that found nothing to borrow.
    std::uint64_t refused{0};
    /// Attempts that threw; their splits stayed eligible.
    std::uint64_t attempts_failed{0};
    /// Scheduling passes: one per wake-up, never one per elapsed interval.
    std::uint64_t passes{0};
  };
  [[nodiscard]] counters stats() const;

  /// Published interests that still have something to issue.
  [[nodiscard]] std::size_t eligible() const;

 private:
  std::shared_ptr<detail::readahead_core> _core;
  std::unique_ptr<readahead_scheduler> _scheduler;
};

}  // namespace sirius::io_exec
