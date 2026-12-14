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

#include "io_exec/split_io.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <utility>

namespace sirius::io_exec {

namespace {

namespace cio = cucascade::io;

/// How long one wait on a completion lasts before the stop token is looked at
/// again.  A completion wakes the waiter at once; this only bounds how late a
/// cancellation is noticed.
constexpr auto k_wait_slice = std::chrono::milliseconds(20);

/// The leading part of @p ranges that touches at most @p extents extents of
/// @p extent_bytes each, and how far it got.
struct window_piece {
  std::vector<cio::range> ranges;
  /// Index of the first range not wholly taken, and the bytes of it taken.
  std::size_t next{0};
  std::size_t next_offset{0};
};

[[nodiscard]] window_piece cut_window(std::span<cio::range const> ranges,
                                      std::size_t first,
                                      std::size_t skip,
                                      std::size_t extents,
                                      std::size_t extent_bytes)
{
  window_piece piece;
  piece.next        = first;
  piece.next_offset = skip;
  std::size_t used  = 0;
  // Extent index one past the last extent already counted, so a range that
  // starts in the extent the previous one ended in does not count it twice.
  std::size_t counted_end = 0;
  while (piece.next < ranges.size()) {
    auto const& whole = ranges[piece.next];
    if (piece.next_offset >= whole.size) {
      ++piece.next;
      piece.next_offset = 0;
      continue;
    }
    auto const begin       = whole.offset + piece.next_offset;
    auto const end         = whole.end();
    auto const first_index = std::max(begin / extent_bytes, counted_end);
    auto const last_index  = (end - 1) / extent_bytes + 1;
    auto const wanted      = last_index > first_index ? last_index - first_index : 0;
    auto const room        = extents - used;
    if (wanted <= room) {
      piece.ranges.push_back({begin, end - begin});
      used += wanted;
      counted_end = std::max(counted_end, last_index);
      ++piece.next;
      piece.next_offset = 0;
      continue;
    }
    if (room != 0) {
      // Take the range up to the last extent boundary the window still holds.
      auto const cut = (first_index + room) * extent_bytes;
      piece.ranges.push_back({begin, cut - begin});
      piece.next_offset += cut - begin;
    }
    break;
  }
  return piece;
}

/// Extents of @p extent_bytes that @p ranges touch.  Sorted ranges that share
/// an extent count it once.
[[nodiscard]] std::size_t extents_touched(std::span<cio::range const> ranges,
                                          std::size_t extent_bytes)
{
  std::size_t count       = 0;
  std::size_t counted_end = 0;
  for (auto const& part : ranges) {
    if (part.size == 0) { continue; }
    auto const first = std::max(part.offset / extent_bytes, counted_end);
    auto const last  = (part.end() - 1) / extent_bytes + 1;
    if (last > first) {
      count += last - first;
      counted_end = last;
    }
  }
  return count;
}

/// What is left of @p ranges once the piece @p taken was cut from its front.
[[nodiscard]] std::vector<cio::range> rest_after(std::span<cio::range const> ranges,
                                                 window_piece const& taken)
{
  std::vector<cio::range> rest;
  if (taken.next >= ranges.size()) { return rest; }
  auto const& partial = ranges[taken.next];
  rest.reserve(ranges.size() - taken.next);
  rest.push_back({partial.offset + taken.next_offset, partial.size - taken.next_offset});
  rest.insert(
    rest.end(), ranges.begin() + static_cast<std::ptrdiff_t>(taken.next) + 1, ranges.end());
  return rest;
}

/// The parts of @p destinations that lie in @p ranges.
[[nodiscard]] std::vector<cio::logical_destination> clip_destinations(
  std::span<cio::logical_destination const> destinations, std::span<cio::range const> ranges)
{
  std::vector<cio::logical_destination> out;
  for (auto const& destination : destinations) {
    for (auto const& part : ranges) {
      auto const common = cio::intersect(destination.file, part);
      if (common.empty()) { continue; }
      out.push_back({common, destination.dst + (common.offset - destination.file.offset)});
    }
  }
  return out;
}

/// Wait for @p operation.  Cancellation withdraws interest; a physical read
/// already on the transport still runs to its end, and is waited for, because
/// the transport may still write into the window.
void wait_for_read(cio::rx_context& rx,
                   std::shared_ptr<cio::rx_operation> const& operation,
                   std::stop_token const& stop,
                   bool fixed_driver)
{
  std::stop_callback const on_stop(stop, [&operation] { operation->cancel(); });
  while (!operation->ready()) {
    if (fixed_driver) {
      static_cast<void>(operation->wait_for(k_wait_slice));
    } else {
      static_cast<void>(rx.run_until_complete(*operation, k_wait_slice));
    }
  }
}

/// Wait for @p copy to retire.  Never abandoned: its sources are the window.
void wait_for_copy(cio::copy_engine& engine, cio::copy_operation const& copy)
{
  while (!copy.ready()) {
    if (engine.poll() == 0) { static_cast<void>(copy.wait_for(k_wait_slice)); }
  }
}

}  // namespace

// ---- ranges -----------------------------------------------------------------

std::vector<cio::range> normalize_ranges(std::span<cio::range const> wanted,
                                         std::size_t object_size)
{
  std::vector<cio::range> ranges;
  ranges.reserve(wanted.size());
  for (auto const& part : wanted) {
    if (part.size == 0 || part.offset >= object_size) { continue; }
    ranges.push_back({part.offset, std::min(part.size, object_size - part.offset)});
  }
  std::ranges::sort(ranges, {}, [](cio::range const& r) { return r.offset; });
  std::vector<cio::range> merged;
  merged.reserve(ranges.size());
  for (auto const& part : ranges) {
    if (!merged.empty() && part.offset < merged.back().end()) {
      auto& last = merged.back();
      last.size  = std::max(last.end(), part.end()) - last.offset;
    } else {
      merged.push_back(part);
    }
  }
  return merged;
}

std::vector<cio::range> subtract_ranges(std::span<cio::range const> from,
                                        std::span<cio::range const> what)
{
  std::vector<cio::range> out;
  out.reserve(from.size());
  std::size_t next = 0;
  for (auto const& part : from) {
    auto begin     = part.offset;
    auto const end = part.end();
    // Both are sorted: whatever ended before this part cannot touch a later one.
    while (next < what.size() && what[next].end() <= begin) {
      ++next;
    }
    for (auto at = next; at < what.size() && what[at].offset < end && begin < end; ++at) {
      if (what[at].offset > begin) { out.push_back({begin, what[at].offset - begin}); }
      begin = std::max(begin, what[at].end());
    }
    if (begin < end) { out.push_back({begin, end - begin}); }
  }
  return out;
}

// ---- split_handle -----------------------------------------------------------

split_handle::split_handle(split_source source, std::vector<cio::range> ranges, bool speculate)
  : _source(std::move(source)),
    _ranges(std::move(ranges)),
    _speculate(speculate && _source.registry != nullptr)
{
  if (_speculate) { _remaining = _ranges; }
}

split_handle::~split_handle() { retire(); }

std::size_t split_handle::pending_speculative() const
{
  std::lock_guard lock(_mutex);
  if (_retired || _overtaken || !_speculate) { return 0; }
  return extents_touched(_remaining, _source.registry->extent_bytes());
}

std::shared_ptr<cio::rx_operation> split_handle::start_speculative(
  speculative_grant const& grant, contract_provider const& provider)
{
  std::lock_guard lock(_mutex);
  if (_retired || _overtaken || !_speculate || !_source.rx) { return nullptr; }
  if (!grant || !grant.storage()) { return nullptr; }
  auto const lease = provider.lease_of(grant.execution());
  if (!lease) { return nullptr; }
  auto const window       = contract_provider::to_backed_window(grant.storage());
  auto const extent_bytes = _source.registry->extent_bytes();
  if (window.blocks() == 0 || window.block_bytes() < extent_bytes) { return nullptr; }

  while (!_remaining.empty()) {
    auto const cut = cut_window(_remaining, 0, 0, window.blocks(), extent_bytes);
    if (cut.ranges.empty()) { break; }
    // Whether or not this piece turns out to be ours to read, it is no longer
    // a candidate: either it is issued below, or somebody else produces it.
    auto rest = rest_after(_remaining, cut);

    auto ranges = cut.ranges;
    cio::read_handle interest(_source.registry, _source.object, ranges, _source.object_size);
    static_cast<void>(interest.claim(cio::claim_kind::speculative));
    // Subscribe only to what this read produces.  An extent somebody else
    // claimed, reads or completed -- a demand read that got there first -- is
    // theirs: staying subscribed to it would keep their window out of the pool
    // until this split is consumed.
    auto const all_mine = [](cio::read_handle const& handle) {
      auto const views = handle.extents();
      return !views.empty() &&
             std::ranges::all_of(views, [](cio::extent_view const& v) { return v.mine; });
    };
    if (!all_mine(interest)) {
      std::vector<cio::range> ours;
      for (auto const& view : interest.extents()) {
        if (!view.mine) { continue; }
        for (auto const& part : ranges) {
          if (auto const common = cio::intersect(part, view.file); !common.empty()) {
            ours.push_back(common);
          }
        }
      }
      ranges = normalize_ranges(ours);
      // Replacing the handle withdraws the first one: its claims go back, and
      // the narrower one takes them again.  If a demand read slipped in
      // between, the piece is left to it.
      interest = ranges.empty() ? cio::read_handle{}
                                : cio::read_handle(
                                    _source.registry, _source.object, ranges, _source.object_size);
      if (!interest || interest.claim(cio::claim_kind::speculative) == 0 || !all_mine(interest)) {
        _remaining = std::move(rest);
        continue;
      }
    }

    auto operation = interest.start(*_source.rx, lease, window, _source.io_object);
    _remaining     = std::move(rest);
    if (!operation) { continue; }
    _pieces.push_back({std::move(ranges), std::move(interest)});
    return operation;
  }
  return nullptr;
}

void split_handle::overtake() noexcept
{
  std::lock_guard lock(_mutex);
  _overtaken = true;
  _remaining.clear();
}

void split_handle::consumed(std::span<cio::range const> ranges)
{
  auto const done = normalize_ranges(ranges);
  if (done.empty()) { return; }
  // Dropped after the lock: letting go of an extent returns its block.
  std::vector<piece> finished;
  {
    std::lock_guard lock(_mutex);
    if (_retired) { return; }
    _remaining = subtract_ranges(_remaining, done);
    for (auto it = _pieces.begin(); it != _pieces.end();) {
      it->ranges = subtract_ranges(it->ranges, done);
      if (it->ranges.empty()) {
        finished.push_back(std::move(*it));
        it = _pieces.erase(it);
      } else {
        ++it;
      }
    }
  }
}

void split_handle::retire() noexcept
{
  std::vector<piece> dropped;
  {
    std::lock_guard lock(_mutex);
    if (_retired) { return; }
    _retired = true;
    _remaining.clear();
    dropped.swap(_pieces);
  }
  // Each subscription is withdrawn here, outside the lock.
}

bool split_handle::retired() const noexcept
{
  std::lock_guard lock(_mutex);
  return _retired;
}

cio::handle_coverage split_handle::coverage() const
{
  std::lock_guard lock(_mutex);
  cio::handle_coverage total;
  for (auto const& issued : _pieces) {
    auto const part = issued.interest.observe();
    total.extents += part.extents;
    total.unstarted += part.unstarted;
    total.queued += part.queued;
    total.reading += part.reading;
    total.ready += part.ready;
    total.failed += part.failed;
    total.mine += part.mine;
    total.total_bytes += part.total_bytes;
    total.ready_bytes += part.ready_bytes;
  }
  return total;
}

// ---- demand_reader ----------------------------------------------------------

demand_reader::demand_reader(std::shared_ptr<query_session> session,
                             std::shared_ptr<contract_provider> provider,
                             std::shared_ptr<cio::copy_engine> copies)
  : _session(std::move(session)), _provider(std::move(provider)), _copies(std::move(copies))
{
  if (!_session || !_provider || !_copies) {
    throw std::invalid_argument("demand_reader needs a session, a provider and a copy engine");
  }
}

bulk_read_plan plan_bulk_read(std::span<cio::logical_destination const> wanted,
                              std::size_t object_size)
{
  bulk_read_plan plan;
  plan.destinations.reserve(wanted.size());
  for (auto const& destination : wanted) {
    if (destination.file.size == 0 || destination.file.offset >= object_size) { continue; }
    auto clipped      = destination;
    clipped.file.size = std::min(destination.file.size, object_size - destination.file.offset);
    plan.bytes += clipped.file.size;
    plan.destinations.push_back(clipped);
  }
  std::ranges::stable_sort(
    plan.destinations, {}, [](cio::logical_destination const& d) { return d.file.offset; });
  plan.ranges.reserve(plan.destinations.size());
  for (auto const& destination : plan.destinations) {
    auto const begin = destination.file.offset;
    auto const end   = begin + destination.file.size;
    // Destinations that share bytes are read once; ranges that only touch
    // stay separate, which costs nothing: adjacent extents fuse anyway.
    if (!plan.ranges.empty() && begin < plan.ranges.back().end()) {
      auto& last = plan.ranges.back();
      last.size  = std::max(last.end(), end) - last.offset;
    } else {
      plan.ranges.push_back({begin, destination.file.size});
    }
  }
  return plan;
}

demand_read_stats demand_reader::read(split_source const& source,
                                      demand_read_request const& request)
{
  if (!source.rx || !source.registry) {
    throw admission_refused("the split's source has no leased read context");
  }
  auto const extent_bytes = source.registry->extent_bytes();
  auto const geometry     = _session->geometry(source.transport, request.gpu);
  if (geometry.blocks == 0 || geometry.block_bytes < extent_bytes) {
    throw admission_refused("the query has no backed window that holds an extent of this source");
  }
  auto const capabilities    = source.rx->capabilities();
  bool const fixed_driver    = capabilities.fixed_driver;
  auto const target_op_bytes = capabilities.target_op_bytes;

  demand_read_stats stats;
  // What still has to reach its destinations, in file order.
  std::vector<cio::range> missing(request.ranges.begin(), request.ranges.end());
  std::size_t first          = 0;
  std::size_t skip           = 0;
  std::size_t retries_so_far = 0;

  while (first < missing.size()) {
    if (request.stop.stop_requested()) { throw admission_cancelled("the read was cancelled"); }
    auto const piece = cut_window(missing, first, skip, geometry.blocks, extent_bytes);
    if (piece.ranges.empty()) { break; }

    // This window's interest.  Destroying it cancels it, which is what
    // releases its claims and its hold on the window on every path out.
    cio::read_handle handle(source.registry, source.object, piece.ranges, source.object_size);
    // Take over whatever is not on a driver yet: unstarted extents, extents
    // read-ahead only queued, failed extents with attempts left.  Extents
    // being read are joined; ready ones are pinned below.
    auto mine = handle.promote();

    demand_grant grant;
    if (mine != 0) {
      // Execution and a backed window, together, without waiting if they are
      // there.
      grant = _session->try_acquire(source.transport, request.gpu);
      if (!grant) {
        // It has to wait, and a waiting read holds nothing: no unit, no
        // window, and not its interest in the extents either.  A subscription
        // to an extent another read completed keeps that read's window out of
        // the pool -- possibly the very window this read is waiting for.
        handle.cancel();
        grant  = _session->acquire(source.transport, request.gpu, request.stop);
        handle = cio::read_handle(source.registry, source.object, piece.ranges, source.object_size);
        mine   = handle.promote();
        // Others produced everything while this read waited: it joins them.
        if (mine == 0) { grant.release(); }
      }
    }
    if (mine != 0) {
      // One unit is guaranteed.  The read is worth as many as it has
      // operations of the transport's target size: whatever of that nothing
      // protected could use is added to the same lease, and goes back with it.
      if (auto const target = target_op_bytes; target != 0 && request.max_units > 1) {
        auto const operations = (mine * extent_bytes + target - 1) / target;
        if (auto const wanted = std::min(operations, request.max_units); wanted > 1) {
          stats.extra_units += grant.try_widen(wanted - 1);
        }
      }
      auto operation = handle.start(*source.rx,
                                    _provider->lease_of(grant.execution()),
                                    contract_provider::to_backed_window(grant.storage()),
                                    source.io_object);
      if (operation) {
        wait_for_read(*source.rx, operation, request.stop, fixed_driver);
        auto const& result = operation->result();
        stats.physical_ops += result.physical_ops;
        stats.physical_bytes += result.physical_bytes;
        ++stats.windows;
      }
      // The physical read is over: the unit goes back now, while the bytes
      // stay in the window for the copies.
      grant.release_execution();
    } else {
      ++stats.joined_windows;
    }

    // Join what others produce.  The handle settles when its own extents did,
    // never when a whole producer did.
    while (!handle.wait_for(k_wait_slice)) {
      if (request.stop.stop_requested()) { throw admission_cancelled("the read was cancelled"); }
      if (!fixed_driver) { static_cast<void>(source.rx->progress()); }
    }
    if (request.stop.stop_requested()) { throw admission_cancelled("the read was cancelled"); }

    // Every pinned extent is this call's own reference to shared, immutable
    // storage: it stays valid until the copies below retired.
    auto pinned             = handle.pin();
    auto const destinations = clip_destinations(request.destinations, piece.ranges);
    auto const queue_copy   = [&](std::span<cio::staged_extent const> extents) {
      cio::copy_request copy;
      copy.plan = cio::plan_copies(extents, destinations);
      // A destination outside these extents is not a failure of this copy.
      copy.plan.uncovered.clear();
      if (copy.plan.segments.empty()) { return; }
      copy.sources.reserve(extents.size());
      for (auto const& extent : extents) {
        copy.sources.push_back(extent.storage);
      }
      copy.kind        = request.kind;
      copy.stream      = request.stream;
      copy.device      = request.device;
      auto const bytes = copy.plan.bytes;
      auto const done  = _copies->submit(std::move(copy));
      ++stats.copies;
      wait_for_copy(*_copies, *done);
      if (auto const& outcome = done->result(); !outcome.ok()) {
        std::rethrow_exception(outcome.error);
      }
      stats.copied_bytes += bytes;
    };
    if (request.mode == copy_mode::immediate) {
      for (auto const& extent : pinned) {
        queue_copy(std::span<cio::staged_extent const>(&extent, 1));
      }
    } else {
      queue_copy(pinned);
    }

    // What no valid extent held has to be read again.
    cio::staged_result covered;
    covered.extents = std::move(pinned);
    std::vector<cio::range> uncovered;
    for (auto const& part : piece.ranges) {
      auto const gaps = covered.uncovered(part);
      uncovered.insert(uncovered.end(), gaps.begin(), gaps.end());
    }
    auto const failure = handle.error();

    // The copies retired: nothing reads the window any more.  Dropping the
    // pins, the interest and the grant lets it go back to the pool.
    covered.extents.clear();
    handle.cancel();
    if (request.consumed) {
      // The split's standing interest lets go of what it staged for these
      // bytes, so the blocks return while the rest of the split is still read.
      try {
        if (uncovered.empty()) {
          request.consumed(piece.ranges);
        } else {
          auto const done = subtract_ranges(piece.ranges, normalize_ranges(uncovered));
          request.consumed(done);
        }
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // Only bookkeeping: the interest is retired with the split at the latest.
      }
    }
    grant.release();

    if (!uncovered.empty()) {
      if (retries_so_far >= request.max_retries) {
        if (failure) { std::rethrow_exception(failure); }
        throw std::runtime_error("a demand read left requested bytes uncovered");
      }
      ++retries_so_far;
      ++stats.retries;
    }
    // Continue with what this window did not cover, then the rest.
    std::vector<cio::range> next = std::move(uncovered);
    if (piece.next < missing.size()) {
      auto const& partial = missing[piece.next];
      next.push_back({partial.offset + piece.next_offset, partial.size - piece.next_offset});
      next.insert(
        next.end(), missing.begin() + static_cast<std::ptrdiff_t>(piece.next) + 1, missing.end());
    }
    missing = std::move(next);
    first   = 0;
    skip    = 0;
  }
  return stats;
}

// ---- metadata ---------------------------------------------------------------

metadata_read_result read_metadata(io_exec_manager& manager,
                                   contract_provider const& provider,
                                   transport_id transport,
                                   metadata_read_request request)
{
  auto const rx = provider.rx_of(transport);
  if (!rx) { throw admission_refused("the transport has no read context of the contract"); }

  metadata_read_result out;
  // Capacity and the result buffer are admitted together, before any I/O.
  out.grant = manager.acquire_metadata(
    transport, metadata_kind::host_read, request.storage.size, request.stop);

  cio::rx_request read;
  read.object = std::move(request.io_object);
  read.extents.push_back({request.file, std::move(request.storage), 0});
  // An ordinary host read, on metadata capacity: under the grant's lease it
  // runs on the driver's control pool, or on the unit the manager set aside
  // where the driver has no such pool.
  auto const lease     = provider.lease_of(out.grant.execution());
  auto const operation = lease ? rx->submit(lease, std::move(read))
                               : rx->submit_unleased(std::move(read), cio::traffic_class::metadata);
  wait_for_read(*rx, operation, request.stop, rx->capabilities().fixed_driver);
  out.staged = operation->result();
  // The read is off its transport: the unit goes to the next metadata read
  // now, while the buffer stays accounted for as long as the caller keeps it.
  out.grant.release_execution();
  if (request.stop.stop_requested() && !out.staged.ok()) {
    throw admission_cancelled("the metadata read was cancelled");
  }
  return out;
}

}  // namespace sirius::io_exec
