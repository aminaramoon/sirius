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

#include "io_exec/readahead_driver.hpp"
#include "io_exec/split_io.hpp"

#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/read_route.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <vector>

/// The route of a split's datasource on the leased path.
///
/// A read route (the bulk Parquet route) hands the manager one vectored read
/// per file.  Every other reader of a split -- cuDF's general Parquet reader,
/// the native decoder -- calls the datasource, one read per column chunk or
/// segment.  Bound to the datasource (@c cucascade::io::datasource::bind_route),
/// a @c split_route takes those calls: each becomes part of a demand read of
/// the query, admitted like the bulk read is, on the driver assigned to the
/// task's GPU, into a window the query backed.
namespace sirius::io_exec {

/// One way a read may take: a driver of the source's backend and the copy that
/// brings what it staged to the destinations.
struct read_path {
  split_source from;
  cucascade::io::copy_kind kind{cucascade::io::copy_kind::host_to_device};
  /// Whether this is the host path of a backend whose drivers read into device
  /// memory, taken for a file such a driver cannot reach.
  bool bounce{false};
};

/// The outcome of @ref read_over_paths.
struct path_read {
  demand_read_stats stats;
  /// Index of the path that carried the read.
  std::size_t path{0};
};

/// Read @p request over the first of @p paths that has a complete path for it.
///
/// A driver refuses a file it cannot reach when the read is submitted, before
/// a byte moved (@c io_exec_errc::not_supported); the read then takes the next
/// path.  @p on_refused runs after the first path refused, and
/// @c request.consumed is not told about what later paths deliver: nothing was
/// staged ahead for a source its direct driver cannot read.  @c request.kind is
/// taken from the path.
///
/// @return the read, or nothing when every path refused -- no byte moved, no
///         grant is held, and the caller reads where such a file always was
///         read.
/// @throws whatever @c demand_reader::read throws other than that refusal.
[[nodiscard]] std::optional<path_read> read_over_paths(
  demand_reader& reader,
  std::span<read_path const> paths,
  demand_read_request request,
  std::function<void()> const& on_refused = {});

/// The threads the routed reads of one query wait on.
///
/// A demand read waits: for admission, for its physical read, for its copies.
/// A route must not (@c cucascade::io::read_route::read never blocks on I/O),
/// so it hands the wait to one of these.  They are waiters, not parallelism: a
/// thread blocked here holds no unit and no window, and what is on a driver at
/// once is bounded by the query's grant, not by this pool.  Threads start as
/// they are needed, up to the bound, and live until the executor closes.
///
/// Thread safety: every member may be called from any thread, except that
/// @ref close and the destructor must not run on one of the executor's own
/// threads.
class read_executor {
 public:
  explicit read_executor(std::size_t max_threads = 32);
  /// Closes the executor.
  ~read_executor();
  read_executor(read_executor const&)            = delete;
  read_executor& operator=(read_executor const&) = delete;

  /// Queue @p job.
  /// @return false, with nothing queued, once the executor is closed.
  /// @throws std::system_error if no thread exists and none could be started;
  ///         nothing is queued then.
  [[nodiscard]] bool submit(std::function<void()> job);

  /// Stop taking jobs, run what is queued, and join the threads.  Idempotent;
  /// of two concurrent calls one waits for the threads.
  void close() noexcept;

  /// Threads started so far.
  [[nodiscard]] std::size_t threads() const;

 private:
  void run();

  std::size_t const _max_threads;
  mutable std::mutex _mutex;
  std::condition_variable _wake;
  std::deque<std::function<void()>> _jobs;
  std::vector<std::thread> _threads;
  std::size_t _idle{0};
  bool _closed{false};
};

/// What the routes of one query count, shared by all of them.
struct route_counters {
  /// Reads the leased path delivered, and the demand reads they were batched
  /// into.
  std::atomic<std::size_t> leased{0};
  std::atomic<std::size_t> batches{0};
  /// Reads the host path of a direct-to-device backend delivered.
  std::atomic<std::size_t> bounced{0};
  /// Reads the query has no path for, handed to @c split_route_config::unrouted.
  std::atomic<std::size_t> unrouted{0};
};

/// What a @c split_route reads with.
struct split_route_config {
  std::shared_ptr<query_session> session;
  std::shared_ptr<contract_provider> provider;
  /// Copies to device destinations.  Host destinations are copied inline.
  std::shared_ptr<cucascade::io::copy_engine> device_copies;
  /// Where the reads wait.  Weak: the query owns the executor and closes it
  /// when it ends; a read that arrives later is refused.
  std::weak_ptr<read_executor> executor;
  /**
   * @brief The paths of one read of @p object for a task on @p gpu, in the order they are tried.
   *
   * Called on a thread of the executor.  Empty when the query has nothing for the read: no
   * driver leased for the GPU, no window backed for it, or -- for host destinations -- no driver
   * that fills host memory.  Required.
   */
  std::function<std::vector<read_path>(
    std::shared_ptr<const cucascade::io::io_object> const& object, int gpu, bool to_device)>
    paths;
  /**
   * @brief The read where the query has no path for it.  Required.
   *
   * It must not go back to the datasource the route is bound to.  The request's storage, if it
   * had any attached, is named by its destinations as well; the callee keeps the request alive
   * until the operation it returns completes.
   */
  std::function<std::shared_ptr<cucascade::io::managed_read_operation>(cucascade::io::routed_read)>
    unrouted;
  /// The GPU of the calling thread, for a read into host memory: it decides
  /// the arena the read stages in.  Called inside @c read().  Unset: such
  /// reads are unrouted.
  std::function<int()> current_gpu;
  /// The standing interest of the split in this source, or null.  Looked up
  /// per demand read, on a thread of the executor.
  std::function<std::shared_ptr<readahead_interest>()> interest;
  /// Ends the reads still waiting, with @c admission_cancelled.
  std::stop_token stop;
  std::shared_ptr<route_counters> counters;
  /// What the datasource reports as @c supports_device_read while bound.
  bool device_reads{true};
};

/**
 * @brief The reads of one source of a split, admitted through the query's session.
 *
 * Reads that arrive while one is running are taken together by the next: a reader that asks for
 * a row group's column chunks one call at a time gets one demand read for the first chunk and
 * one for all the others, laid out over whole windows like a vectored read.  At most one demand
 * read of the source runs at a time, so the source's reads never compete with each other for a
 * window.
 *
 * A read of a source the split announced to read-ahead (@c split_route_config::interest) joins
 * what was staged for it extent by extent and returns it window by window, as the bulk read
 * does; the interest itself ends with the split, not with a read.
 *
 * Thread safety: @ref read may be called from any thread, concurrently.
 */
class split_route final : public cucascade::io::read_route,
                          public std::enable_shared_from_this<split_route> {
 public:
  /// @throws std::invalid_argument if a required part of @p config is missing
  [[nodiscard]] static std::shared_ptr<split_route> create(split_route_config config);

  [[nodiscard]] std::shared_ptr<cucascade::io::managed_read_operation> read(
    cucascade::io::routed_read request) override;

  [[nodiscard]] bool supports_device_read() const noexcept override { return _config.device_reads; }

 private:
  struct pending_read {
    cucascade::io::routed_read request;
    std::shared_ptr<cucascade::io::managed_read_operation> operation;
    int gpu{-1};
  };

  explicit split_route(split_route_config config) : _config(std::move(config)) {}

  /// Run demand reads until nothing is pending.  On a thread of the executor.
  void drain() noexcept;
  /// One demand read per destination kind, stream and GPU of @p batch.  Every
  /// operation of the batch is settled or handed on when this returns.
  void run(std::vector<pending_read>& batch) noexcept;
  /// @throws only before any read of @p group was handed on or delivered
  void run_group(std::span<pending_read*> group);
  /// Give each read of @p group to the unrouted read.
  void hand_on(std::span<pending_read*> group) noexcept;

  split_route_config _config;
  std::shared_ptr<cucascade::io::copy_engine> _host_copies{
    std::make_shared<cucascade::io::host_copy_engine>()};
  std::mutex _mutex;
  std::vector<pending_read> _pending;
  bool _draining{false};
};

}  // namespace sirius::io_exec
