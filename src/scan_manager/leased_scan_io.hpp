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

#include "io/leased_reads.hpp"
#include "io_exec/readahead_driver.hpp"
#include "io_exec/split_route.hpp"
#include "scan_manager/io_exec_runtime.hpp"

#include <cucascade/io/execution/copy.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace sirius::scan_manager {

/// The leased reads of one query, as its splits carry them to the read routes.
///
/// A vectored device read of a covered source becomes one demand read through
/// the I/O execution manager: per window, execution on the driver assigned to
/// the task's GPU and a pinned window of that GPU's NUMA node are taken
/// together, the transport reads straight into the window, execution goes back
/// as soon as the physical read is validated, and the bytes are copied to the
/// device on the caller's stream while the next window reads.
///
/// Every other read of a covered source -- the general cuDF reader's chunk
/// reads, the native decoder's host reads -- reaches the same admission through
/// a route bound to the split's datasource (@ref bind): the reads of a source
/// that arrive together are one demand read, exactly like the vectored one.
///
/// With a read-ahead driver it also carries each split's standing interest:
/// installed before the split is published, published with it, told when the
/// consumer arrives and what it consumed, and retired when the read of its
/// source is over or the split is disposed, whichever comes first.
///
/// Thread safety: every member may be called concurrently.
class leased_scan_io final : public io::leased_reads {
 public:
  /// @param manager   the runtime's manager, which admits metadata reads; it
  ///                  outlives every query
  /// @param readahead the runtime's read-ahead for the leased path, or null
  ///                  when this query does not read ahead
  leased_scan_io(std::shared_ptr<query_io> io,
                 std::shared_ptr<cucascade::io::copy_engine> copies,
                 io_exec::io_exec_manager& manager,
                 std::shared_ptr<io_exec::readahead_driver> readahead = nullptr);
  /// Cancels reads still waiting for admission; reads in flight finish, and
  /// the routed ones are waited for.  A datasource that outlives the query
  /// keeps its route, and a read it issues then fails as cancelled.
  ~leased_scan_io() override;

  /// Register a scan operator with read-ahead: @p order is its rank in the
  /// query's execution order (lower runs earlier).  Call it before the
  /// operator's splits are published; an operator never registered is ranked
  /// by its id.
  void add_operator(std::size_t operator_id, std::uint64_t order);

  [[nodiscard]] std::unique_ptr<cudf::io::datasource::buffer> metadata_read(
    cucascade::io::datasource& source,
    std::size_t offset,
    std::size_t size,
    std::stop_token stop) override;

  [[nodiscard]] std::shared_ptr<io::split_interest> install(
    std::shared_ptr<cucascade::io::datasource> const& source,
    std::span<cucascade::io::range const> ranges,
    std::optional<int> gpu,
    std::size_t operator_id) override;

  [[nodiscard]] bool covers(cucascade::io::datasource const& source) const noexcept override;

  void bind(std::shared_ptr<cucascade::io::datasource> const& source) override;

  [[nodiscard]] std::future<std::size_t> device_read_ranges_async(
    std::shared_ptr<cucascade::io::datasource> source,
    std::span<cucascade::io::slice const> slices,
    ::cuda::stream_ref stream) override;

  /// Wake every read of this query that is waiting for admission, with
  /// @c admission_cancelled, and void what is still queued for read-ahead.
  /// Idempotent.
  void cancel() noexcept;

  /// Metadata reads admitted on protected capacity, and metadata reads of a
  /// covered source that took none: served from bytes the backend held, or
  /// read as an ordinary host read because the driver carries no metadata
  /// capacity to admit them on.
  [[nodiscard]] std::size_t metadata_reads_admitted() const noexcept
  {
    return _metadata_admitted.load();
  }
  [[nodiscard]] std::size_t metadata_reads_local() const noexcept { return _metadata_local.load(); }

  /// Reads that went through the host drivers of a backend whose own drivers
  /// read into device memory: a file without a cuFile handle, or a read into
  /// host memory.
  [[nodiscard]] std::size_t reads_bounced() const noexcept { return _routes->bounced.load(); }
  /// Reads of a covered source the query had no path for after all: a file
  /// every driver refused, a routed read on a GPU the query backs no window
  /// for, a routed read into host memory where no driver fills host memory.
  /// They were read through the context as an unleased read.
  [[nodiscard]] std::size_t reads_unrouted() const noexcept { return _routes->unrouted.load(); }

  /// Sources whose reads were bound to the query's route, the reads that
  /// arrived through it and were delivered on the leased path, and the demand
  /// reads those were batched into.
  [[nodiscard]] std::size_t sources_bound() const noexcept { return _bound.load(); }
  [[nodiscard]] std::size_t routed_reads() const noexcept { return _routes->leased.load(); }
  [[nodiscard]] std::size_t routed_batches() const noexcept { return _routes->batches.load(); }

  /// Whether this query reads ahead on the leased path.
  [[nodiscard]] bool reads_ahead() const noexcept { return _readahead != nullptr; }
  /// Interests installed for this query's splits.
  [[nodiscard]] std::size_t interests_installed() const noexcept { return _installed.load(); }

  /// Vectored reads handed to the leased path, and vectored reads of a covered
  /// source that went to the datasource because the task's GPU has no leased
  /// driver or window.
  [[nodiscard]] std::size_t leased_reads_issued() const noexcept { return _leased.load(); }
  [[nodiscard]] std::size_t managed_reads_issued() const noexcept { return _managed.load(); }

 private:
  /// The interests of the query's splits by source, shared with the reads in
  /// flight and with the interests themselves.
  struct interest_table;

  std::shared_ptr<query_io> _io;
  std::shared_ptr<cucascade::io::copy_engine> _copies;
  io_exec::io_exec_manager* _manager;
  std::shared_ptr<io_exec::readahead_driver> _readahead;
  std::shared_ptr<interest_table> _interests;
  /// Where the routed reads wait.  Owned here alone, so that it is closed --
  /// and its threads joined -- by the query, never by one of its own reads.
  std::shared_ptr<io_exec::read_executor> _executor;
  std::shared_ptr<io_exec::route_counters> _routes;
  std::stop_source _stop;
  std::atomic<std::size_t> _bound{0};
  std::atomic<std::size_t> _leased{0};
  std::atomic<std::size_t> _managed{0};
  std::atomic<std::size_t> _installed{0};
  std::atomic<std::size_t> _metadata_admitted{0};
  std::atomic<std::size_t> _metadata_local{0};
};

}  // namespace sirius::scan_manager
