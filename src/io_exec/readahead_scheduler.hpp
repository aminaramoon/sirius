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

#include "io_exec/manager.hpp"
#include "io_exec/types.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

namespace sirius::io_exec {

/// What one attempt to read ahead for a split came to.
enum class readahead_outcome : std::uint8_t {
  /// Capacity was borrowed and one window issued; the split may have more.
  started,
  /// Nothing is left to read ahead for this split.
  finished,
  /// Nothing could be borrowed.  The split stays eligible, exactly where it was.
  no_capacity,
};

/// A published split, as the scheduler needs it.
struct readahead_split {
  std::uint64_t id{0};
  transport_id transport{};
  int gpu{0};
};

/// Decides which published split reads ahead next, and when to look again.
///
/// It replaces the two fixed strategies (eager, opportunistic) and their timed
/// re-checks with two events: a split was published, and capacity came back.
/// Between events it sleeps.  The choice among candidates:
///   - queries take turns, so one query's backlog cannot hold all the spare
///     capacity;
///   - within a query the source that executes earliest goes first, sources of
///     the same rank taking turns;
///   - a source with nothing eligible is passed over, open or not: it never
///     blocks the sources behind it;
///   - an attempt that finds no capacity leaves the split eligible and the
///     transport alone until capacity changes.
///
/// Host-only, and usable without its thread (@ref run_pass) so that tests are
/// deterministic.
class readahead_scheduler {
 public:
  using source_id = std::uint64_t;

  /// Try once to borrow capacity and issue read-ahead for a split.  Runs with
  /// no scheduler lock held and must not wait for capacity.
  using starter = std::function<readahead_outcome(readahead_split const&)>;

  /// @param threaded start the scheduling thread; without it the owner calls
  ///        @ref run_pass
  readahead_scheduler(io_exec_manager& manager, starter start, bool threaded = true);
  ~readahead_scheduler();
  readahead_scheduler(readahead_scheduler const&)            = delete;
  readahead_scheduler& operator=(readahead_scheduler const&) = delete;

  /// Register one scan source: its query and its rank in the execution order
  /// (lower runs earlier).
  [[nodiscard]] source_id add_source(std::uint64_t query, std::uint64_t order);

  /// A split of @p source became eligible.  Its handle is installed already.
  void publish(source_id source, readahead_split split);

  /// The split is no longer a candidate: consumed, rejected or disposed.
  void retire(source_id source, std::uint64_t split);

  /// The source publishes nothing more and its remaining candidates are void.
  void close_source(source_id source);

  /// Stop scheduling and join the thread.  Idempotent.
  void stop() noexcept;

  /// One scheduling pass on the calling thread: issue everything that can be
  /// issued right now.  @return splits for which work was started.
  std::size_t run_pass();

  struct counters {
    /// Passes run: one per wake-up, never one per elapsed interval.
    std::uint64_t passes{0};
    std::uint64_t attempts{0};
    std::uint64_t started{0};
    std::uint64_t refused{0};
  };
  [[nodiscard]] counters stats() const;

  /// Splits still eligible, over every source.
  [[nodiscard]] std::size_t eligible() const;

 private:
  struct source {
    std::uint64_t query{0};
    std::uint64_t order{0};
    std::uint64_t served{0};
    std::deque<readahead_split> splits;
  };

  void loop();
  void wake() noexcept;

  io_exec_manager& _manager;
  starter _start;

  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::map<source_id, source> _sources;
  source_id _next_source{0};
  /// When each query was last served, for taking turns.
  std::map<std::uint64_t, std::uint64_t> _query_served;
  std::uint64_t _tick{0};
  /// Bumped by every event that could make a pass useful.
  std::uint64_t _wake{0};
  bool _stop{false};
  counters _counters{};

  std::shared_ptr<void> _capacity_listener;
  std::thread _thread;
};

}  // namespace sirius::io_exec
