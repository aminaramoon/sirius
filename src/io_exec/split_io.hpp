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

#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/range.hpp>

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <vector>

/// Split I/O on the leased path: how a split's ranges become bytes at their
/// destinations once the manager admitted the read.
///
/// The per-extent state -- who produces an extent, who joins it, who pins it --
/// is cuCascade's (@c read_handle over a @c read_registry).  What lives here is
/// Sirius' side of it: when a split's interest is installed and retired, which
/// grant a read runs on, and how a split larger than one window advances.
namespace sirius::io_exec {

/// Where the bytes of a split come from.
struct split_source {
  transport_id transport{};
  std::shared_ptr<cucascade::io::rx_context> rx;
  /// Shared by every split of the query that reads this backend, so that
  /// read-ahead and demand meet on the same extents.  Its extent size is the
  /// block size of the windows read into.
  std::shared_ptr<cucascade::io::read_registry> registry;
  /// The object and the generation of its bytes.
  cucascade::io::object_generation object;
  std::shared_ptr<const cucascade::io::io_object> io_object;
  std::size_t object_size{std::numeric_limits<std::size_t>::max()};
};

/// @p wanted as a split handle and a demand read take it: sorted by offset,
/// overlapping ranges merged, empty ones dropped, everything cut at
/// @p object_size.
[[nodiscard]] std::vector<cucascade::io::range> normalize_ranges(
  std::span<cucascade::io::range const> wanted,
  std::size_t object_size = std::numeric_limits<std::size_t>::max());

/// The bytes of @p from that are not in @p what.  Both are sorted by offset
/// and do not overlap; so is the result.
[[nodiscard]] std::vector<cucascade::io::range> subtract_ranges(
  std::span<cucascade::io::range const> from, std::span<cucascade::io::range const> what);

/// A split's standing interest in its ranges.
///
/// Installed before the split is published, so read-ahead knows what the split
/// will read; it registers the ranges and allocates nothing.  Retired exactly
/// once -- when the split is consumed, rejected at publication, or disposed --
/// however many paths get there.
///
/// It subscribes to an extent only once read-ahead issued it, and only to
/// extents read-ahead itself produces.  cuCascade keeps an extent, and the
/// block it sits in, for as long as a handle subscribes to it; a standing
/// subscription to bytes a demand read staged in its own window would keep
/// that guaranteed window out of the pool until this split is consumed, which
/// may be never if the read that needs the window comes first.  So what
/// demand reads, demand alone holds, and what read-ahead staged sits in
/// optional windows nobody was promised.
class split_handle {
 public:
  /// @param ranges    sorted by offset, not overlapping (@ref normalize_ranges)
  /// @param speculate whether read-ahead may produce this split; when false
  ///                  the handle only records the split's ranges
  split_handle(split_source source, std::vector<cucascade::io::range> ranges, bool speculate);
  ~split_handle();
  split_handle(split_handle const&)            = delete;
  split_handle& operator=(split_handle const&) = delete;

  [[nodiscard]] split_source const& source() const noexcept { return _source; }
  [[nodiscard]] std::span<cucascade::io::range const> ranges() const noexcept { return _ranges; }

  /// Extents read-ahead may still issue: not issued, not consumed, and the
  /// consumer has not reached the split.
  [[nodiscard]] std::size_t pending_speculative() const;

  /// Issue as much read-ahead as @p grant's window holds, on the grant's
  /// units, into the grant's blocks.  Extents somebody else produces already
  /// -- a demand read that got there first -- are left to them.
  /// @return the operation -- the caller releases the grant's execution when
  ///         it completes -- or null when nothing is left to issue: demand took
  ///         the bytes, the split was retired, or the grant carries no window.
  [[nodiscard]] std::shared_ptr<cucascade::io::rx_operation> start_speculative(
    speculative_grant const& grant, contract_provider const& provider);

  /// The consumer has reached the split.  Nothing more is issued for it: what
  /// is left it reads itself, and the capacity goes to splits still ahead.
  /// What was staged stays for the consumer.
  void overtake() noexcept;

  /// The consumer brought @p ranges to their destinations.  Bytes staged for
  /// them are dropped, so their blocks go back while the rest of the split is
  /// still being read; bytes not issued yet are no longer read ahead.
  void consumed(std::span<cucascade::io::range const> ranges);

  /// Drop the split's interest.  Unissued bytes are forgotten at once; an
  /// extent on a driver finishes and is dropped then.  Idempotent.
  void retire() noexcept;
  [[nodiscard]] bool retired() const noexcept;

  /// Coverage of the extents read-ahead issued for the split and the consumer
  /// has not taken yet.
  [[nodiscard]] cucascade::io::handle_coverage coverage() const;

 private:
  /// One window read-ahead issued: the split's bytes in it the consumer has
  /// not taken, and the subscription that keeps them staged.
  struct piece {
    std::vector<cucascade::io::range> ranges;
    cucascade::io::read_handle interest;
  };

  split_source _source;
  std::vector<cucascade::io::range> _ranges;
  bool _speculate;
  mutable std::mutex _mutex;
  /// What read-ahead may still issue.  Sorted, not overlapping.
  std::vector<cucascade::io::range> _remaining;
  std::vector<piece> _pieces;
  bool _overtaken{false};
  bool _retired{false};
};

/// One demand read: ranges of a source to bring to their destinations.
struct demand_read_request {
  /// What has to be read: sorted by offset, not overlapping.
  std::span<cucascade::io::range const> ranges;
  /// Where the bytes go.  Each destination lies within @ref ranges.
  std::span<cucascade::io::logical_destination const> destinations;
  /// The GPU of the task, which decides the window's arena.
  int gpu{0};
  cucascade::io::copy_kind kind{cucascade::io::copy_kind::host_to_device};
  /// The stream the copies are ordered on, resolved by the caller.
  cucascade::io::stream_handle stream{nullptr};
  int device{-1};
  copy_mode mode{copy_mode::window_batched};
  /// Times a range whose read failed is issued again before the failure is
  /// reported.
  std::size_t max_retries{1};
  /// Most execution units one window's read may hold: the guaranteed one, and
  /// as many more as the window has operations of the transport's target size
  /// and nothing protected could use (@c demand_grant::try_widen).
  std::size_t max_units{8};
  /// Told, once the copies of a window retired, which of @ref ranges reached
  /// their destinations.  The split's standing interest takes this
  /// (@c split_handle::consumed) to let go of what it staged for them.  Must
  /// not block; an exception it throws is swallowed.
  std::function<void(std::span<cucascade::io::range const>)> consumed{};
  std::stop_token stop{};
};

struct demand_read_stats {
  /// Windows this call read into.
  std::size_t windows{0};
  std::size_t physical_ops{0};
  /// Bytes the transport moved for this call, gaps and over-read included.
  std::size_t physical_bytes{0};
  /// Bytes copied to the destinations.
  std::size_t copied_bytes{0};
  /// Copy requests queued.
  std::size_t copies{0};
  /// Windows whose extents all came from another producer or were ready
  /// already, so that no execution was taken for them.
  std::size_t joined_windows{0};
  std::size_t retries{0};
  /// Units added to the guaranteed one, summed over the windows read.
  std::size_t extra_units{0};
};

/// Reads splits for one query on the leased path.
///
/// A read advances window by window.  For each window it takes a grant --
/// execution and a backed window together, waiting fairly and cancellably
/// while it holds neither -- reads into the window, returns execution the
/// moment the physical read is over, copies out, and only then lets the window
/// go.  Between windows it holds nothing, so a long split cannot keep a unit
/// or a second window away from anyone.
///
/// "Nothing" includes its interest in the extents: a read that has to wait
/// for admission first withdraws its claims and its subscriptions, and
/// registers them again once it was admitted.  A subscription to an extent
/// another read completed keeps that read's window out of the pool, and the
/// waiting read may be waiting for exactly that window.
///
/// Thread safety: @ref read may be called concurrently from several tasks.
class demand_reader {
 public:
  demand_reader(std::shared_ptr<query_session> session,
                std::shared_ptr<contract_provider> provider,
                std::shared_ptr<cucascade::io::copy_engine> copies);

  /// Bring @p request.ranges of @p source to their destinations.
  /// @throws admission_cancelled if @p request.stop fired or the session
  ///         closed; admission_refused if the session has no window for the
  ///         GPU; the transport's error once retries are used up.  Whatever
  ///         is thrown, no grant, claim or copy is left behind.
  demand_read_stats read(split_source const& source, demand_read_request const& request);

 private:
  std::shared_ptr<query_session> _session;
  std::shared_ptr<contract_provider> _provider;
  std::shared_ptr<cucascade::io::copy_engine> _copies;
};

/// One vectored read as its caller states it, turned into what a demand read
/// takes.  A caller names destinations in any order, and a range may pass the
/// end of the object; a demand read wants its ranges sorted and disjoint.
struct bulk_read_plan {
  /// The union of what is wanted, sorted by offset and not overlapping.
  std::vector<cucascade::io::range> ranges;
  /// The destinations that lie in the object, in file order, clipped at its end.
  std::vector<cucascade::io::logical_destination> destinations;
  /// Bytes the destinations receive: what the read returns when it succeeds.
  std::size_t bytes{0};
};

/// Plan @p wanted against an object of @p object_size bytes.  A destination
/// that starts at or past the end is dropped, one that crosses it is clipped,
/// exactly as a backend clips a range that passes the end of its object.
[[nodiscard]] bulk_read_plan plan_bulk_read(
  std::span<cucascade::io::logical_destination const> wanted, std::size_t object_size);

/// One metadata read of the scan path: footer bytes on a metadata-store miss.
struct metadata_read_request {
  std::shared_ptr<const cucascade::io::io_object> io_object;
  cucascade::io::range file;
  /// Where the bytes go; at least @c file.size bytes.  The buffer is the
  /// caller's: its size is what the manager accounts against the metadata
  /// buffer budget for as long as the returned grant lives.
  cucascade::io::owned_span storage;
  std::stop_token stop{};
};

/// The outcome of @ref read_metadata.  Keep @c grant for as long as the
/// result buffer is in use: releasing it returns the buffer's budget.  The
/// unit the read ran on is already back, so holding the grant delays no other
/// metadata read on its transport.
struct metadata_read_result {
  cucascade::io::staged_result staged;
  protected_grant grant;
};

/// Read footer bytes as an ordinary host read under protected metadata
/// capacity: it waits only for other metadata, never for scan traffic, and
/// its result buffer is admitted with it.
/// @throws admission_cancelled, admission_refused
[[nodiscard]] metadata_read_result read_metadata(io_exec_manager& manager,
                                                 contract_provider const& provider,
                                                 transport_id transport,
                                                 metadata_read_request request);

}  // namespace sirius::io_exec
