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

#include "scan_manager/leased_scan_io.hpp"

#include "io_exec/split_io.hpp"
#include "io_exec/split_route.hpp"

#include <rmm/cuda_device.hpp>

#include <cucascade/exec/try.hpp>
#include <cucascade/io/cufile/cufile_reactor.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/execution/types.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>

#include <algorithm>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::scan_manager {

namespace {

/// The object of @p source, kept alive by the datasource that owns it.
[[nodiscard]] std::shared_ptr<const cucascade::io::io_object> object_of(
  std::shared_ptr<cucascade::io::datasource> const& source)
{
  return {source, &source->get_io_object()};
}

/// Where the bytes of @p object come from on @p route.
[[nodiscard]] io_exec::split_source source_on(
  query_io::route route, std::shared_ptr<const cucascade::io::io_object> const& object)
{
  io_exec::split_source from;
  from.transport = route.transport;
  from.rx        = std::move(route.rx);
  from.registry  = std::move(route.registry);
  // The key of this object's version: bytes of another version never share an extent.
  from.object      = {object->identity_cache_key(), 0};
  from.object_size = object->size();
  from.io_object   = object;
  return from;
}

/// Whether a driver that reads straight into device memory has no path for
/// @p object: a file its context opened without a cuFile handle.  Such a file
/// is read through the context's host drivers and copied.
[[nodiscard]] bool needs_bounce(cucascade::io::io_object const& object) noexcept
{
  auto const* file = dynamic_cast<cucascade::io::cufile::cufile_io_object const*>(&object);
  return file != nullptr && !file->cufile_registered();
}

/// The paths of one read of @p object for a task on @p gpu, in the order they
/// are tried; empty when the query has none for it.
///
/// The driver assigned to the GPU comes first.  Where that driver reads
/// straight into device memory, the context's host drivers stand behind it --
/// a pinned window the query backed at admission, then a copy -- for a file it
/// cannot reach, and they are the only path of a read into host memory.
[[nodiscard]] std::vector<io_exec::read_path> paths_for(
  query_io& io,
  cucascade::io::ioctx const& io_ctx,
  std::shared_ptr<const cucascade::io::io_object> const& object,
  int gpu,
  bool to_device)
{
  namespace cio = cucascade::io;
  std::vector<io_exec::read_path> paths;
  if (!object || gpu < 0) { return paths; }
  // Nothing was guaranteed to this GPU on this backend if it has no driver
  // the query leased, or the query backs no window for it.
  auto primary = io.route_for(io_ctx, gpu);
  if (!primary) { return paths; }
  auto const staged = to_device ? cio::copy_kind::host_to_device : cio::copy_kind::host_to_host;
  if (primary->storage != io_exec::storage_kind::device) {
    paths.push_back({source_on(std::move(*primary), object), staged, false});
    return paths;
  }
  // Known before anything is asked of the direct driver: a file without a
  // handle and a read into host memory never go to it.
  if (to_device && !needs_bounce(*object)) {
    paths.push_back({source_on(std::move(*primary), object), cio::copy_kind::device_to_device});
  }
  if (auto bounce = io.route_for(io_ctx, gpu, query_io::route_kind::bounce)) {
    paths.push_back({source_on(std::move(*bounce), object), staged, true});
  } else if (!to_device) {
    paths.clear();
  }
  return paths;
}

/// A read of a covered source the query has no path for, through the source's
/// context as an unleased read.  Never through the datasource: a bound one
/// would send it straight back to its route.
[[nodiscard]] std::shared_ptr<cucascade::io::managed_read_operation> read_unrouted(
  cucascade::io::ioctx& io_ctx, cucascade::io::routed_read request)
{
  namespace cio  = cucascade::io;
  auto operation = std::make_shared<cio::managed_read_operation>();
  std::vector<cio::slice> slices;
  slices.reserve(request.destinations.size());
  for (auto const& destination : request.destinations) {
    if (destination.file.size == 0 || destination.dst == nullptr) { continue; }
    slices.emplace_back(destination.file.offset, destination.file.size, destination.dst);
  }
  if (slices.empty() || !request.object) {
    static_cast<void>(operation->complete({}));
    return operation;
  }
  auto const& object = *request.object;
  auto read          = [&] {
    if (request.kind == cio::copy_kind::host_to_host) {
      return io_ctx.host_readv_async_io(object, slices, cio::io_req_hint{});
    }
    // The backend takes the device of the destinations from the submitting
    // thread, which here is not the task's.
    std::optional<rmm::cuda_set_device_raii> on_device;
    if (request.device >= 0) { on_device.emplace(rmm::cuda_device_id{request.device}); }
    return io_ctx.device_readv_async_io(
      object, slices, ::cuda::stream_ref{static_cast<cudaStream_t>(request.stream)});
  }();
  // The request -- the object, and storage attached to the read -- lives until
  // nothing of the read touches a destination any more.
  std::move(read).install_callback(
    [operation, keep = std::move(request)](cucascade::exec::try_t<std::size_t>&& outcome) mutable {
      cio::managed_read_result result;
      if (outcome.has_exception()) {
        result.error = std::move(outcome).exception();
      } else {
        result.bytes = std::move(outcome).value();
      }
      try {
        static_cast<void>(operation->complete(std::move(result)));
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // The result was delivered; a consumer's callback failed on its own.
      }
    });
  return operation;
}

/// A host read of @p source that is not scan traffic: bytes the backend holds,
/// a footer no metadata capacity could admit.  A source bound to the query's
/// route sends every call to it, as a demand read, so such a read goes through
/// the source's context instead.
[[nodiscard]] std::unique_ptr<cudf::io::datasource::buffer> local_host_read(
  cucascade::io::datasource& source, std::size_t offset, std::size_t size)
{
  auto const io_ctx = source.io_ctx();
  if (source.route() == nullptr || !io_ctx) { return source.host_read(offset, size); }
  auto const& object = source.get_io_object();
  size               = offset < object.size() ? std::min(size, object.size() - offset) : 0;
  std::vector<std::uint8_t> bytes(size);
  if (size != 0) {
    bytes.resize(io_ctx->host_read_async(object, offset, size, bytes.data()).get());
  }
  return cudf::io::datasource::buffer::create(std::move(bytes));
}

/// Whether a host read of @p object is answered from bytes the backend already
/// holds: the trailing window an object-store open fetched with the size.
[[nodiscard]] bool held_by_backend(cucascade::io::io_object const& object,
                                   std::size_t offset,
                                   std::size_t size) noexcept
{
  auto const* rest = dynamic_cast<cucascade::io::rest::rest_io_object const*>(&object);
  if (rest == nullptr || !rest->stash()) { return false; }
  return offset >= rest->stash_window_lo() && size <= object.size() &&
         offset <= object.size() - size;
}

/// Footer bytes read on metadata capacity.  The grant lives as long as the
/// bytes do, which is what keeps them accounted against the metadata budget.
class metadata_bytes final : public cudf::io::datasource::buffer {
 public:
  explicit metadata_bytes(std::size_t size) : _bytes(size) {}
  [[nodiscard]] std::size_t size() const override { return _bytes.size(); }
  [[nodiscard]] std::uint8_t const* data() const override { return _bytes.data(); }
  [[nodiscard]] std::uint8_t* writable() noexcept { return _bytes.data(); }
  void keep(io_exec::protected_grant grant) noexcept { _grant = std::move(grant); }

 private:
  std::vector<std::uint8_t> _bytes;
  io_exec::protected_grant _grant;
};

}  // namespace

struct leased_scan_io::interest_table {
  std::mutex mutex;
  /// A split owns its datasources, so a datasource names one split's part of a
  /// file.  Weak: the split's own handle is what keeps an interest alive.
  std::unordered_map<cucascade::io::datasource const*, std::weak_ptr<io_exec::readahead_interest>>
    by_source;
  /// The scheduler's source for each scan operator.
  std::unordered_map<std::size_t, io_exec::readahead_driver::source_id> operators;

  [[nodiscard]] std::shared_ptr<io_exec::readahead_interest> find(
    cucascade::io::datasource const* source)
  {
    std::lock_guard lock(mutex);
    auto const it = by_source.find(source);
    return it == by_source.end() ? nullptr : it->second.lock();
  }

  /// Forget @p source if @p interest is still what is recorded for it.
  void forget(cucascade::io::datasource const* source,
              std::shared_ptr<io_exec::readahead_interest> const& interest) noexcept
  {
    std::lock_guard lock(mutex);
    auto const it = by_source.find(source);
    if (it == by_source.end()) { return; }
    auto const recorded = it->second.lock();
    if (!recorded || recorded == interest) { by_source.erase(it); }
  }
};

namespace {

/// A split's interest as the scan input holds it.
class leased_split_interest final : public io::split_interest {
 public:
  leased_split_interest(
    std::shared_ptr<io_exec::readahead_interest> interest,
    std::function<void(std::shared_ptr<io_exec::readahead_interest> const&)> forget) noexcept
    : _interest(std::move(interest)), _forget(std::move(forget))
  {
  }
  ~leased_split_interest() override { retire(); }

  void publish() override { _interest->publish(); }
  void overtake() noexcept override { _interest->overtake(); }
  void retire() noexcept override
  {
    _interest->retire();
    try {
      _forget(_interest);
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // Only a stale table entry is left behind; it is weak and found expired.
    }
  }

 private:
  std::shared_ptr<io_exec::readahead_interest> _interest;
  std::function<void(std::shared_ptr<io_exec::readahead_interest> const&)> _forget;
};

}  // namespace

leased_scan_io::leased_scan_io(std::shared_ptr<query_io> io,
                               std::shared_ptr<cucascade::io::copy_engine> copies,
                               io_exec::io_exec_manager& manager,
                               std::shared_ptr<io_exec::readahead_driver> readahead)
  : _io(std::move(io)),
    _copies(std::move(copies)),
    _manager(&manager),
    _readahead(std::move(readahead)),
    _interests(std::make_shared<interest_table>()),
    _executor(std::make_shared<io_exec::read_executor>()),
    _routes(std::make_shared<io_exec::route_counters>())
{
}

leased_scan_io::~leased_scan_io()
{
  cancel();
  // Routed reads still waiting were just cancelled; one on a driver finishes.
  // Nothing of this query reads through a route once this returns.
  _executor->close();
}

void leased_scan_io::cancel() noexcept
{
  _stop.request_stop();
  if (!_readahead) { return; }
  // The query is over: what is still queued for read-ahead is void.  Splits
  // that are alive retire their own interests as they are disposed.
  try {
    std::lock_guard lock(_interests->mutex);
    for (auto const& [operator_id, source] : _interests->operators) {
      _readahead->close_source(source);
    }
    _interests->operators.clear();
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // The session closes with the query, which ends read-ahead for it anyway.
  }
}

void leased_scan_io::add_operator(std::size_t operator_id, std::uint64_t order)
{
  if (!_readahead || _stop.stop_requested()) { return; }
  std::lock_guard lock(_interests->mutex);
  if (_interests->operators.contains(operator_id)) { return; }
  _interests->operators.emplace(operator_id,
                                _readahead->add_source(_io->session()->query(), order));
}

bool leased_scan_io::covers(cucascade::io::datasource const& source) const noexcept
{
  auto const io_ctx = source.io_ctx();
  return io_ctx && _io->leases(*io_ctx);
}

void leased_scan_io::bind(std::shared_ptr<cucascade::io::datasource> const& source)
{
  if (!source || source->route() != nullptr || _stop.stop_requested()) { return; }
  auto io_ctx = source->io_ctx();
  if (!io_ctx || !_io->leases(*io_ctx)) { return; }

  io_exec::split_route_config config;
  config.session       = _io->session();
  config.provider      = _io->provider();
  config.device_copies = _copies;
  config.executor      = _executor;
  // The route is the datasource's: nothing it holds may own the datasource,
  // or this object, back.
  config.paths = [io = _io, io_ctx](std::shared_ptr<const cucascade::io::io_object> const& object,
                                    int gpu,
                                    bool to_device) {
    return paths_for(*io, *io_ctx, object, gpu, to_device);
  };
  config.unrouted = [io_ctx](cucascade::io::routed_read request) {
    return read_unrouted(*io_ctx, std::move(request));
  };
  // A read into host memory stages on the node of the GPU its thread works
  // for, the device current there when the read is issued.
  config.current_gpu = [] { return rmm::get_current_cuda_device().value(); };
  config.interest    = [table = _interests, key = source.get()] { return table->find(key); };
  config.stop        = _stop.get_token();
  config.counters    = _routes;
  // What readers ask before they choose between a device and a host read:
  // unchanged by the binding.
  config.device_reads = source->supports_device_read();
  source->bind_route(io_exec::split_route::create(std::move(config)));
  _bound.fetch_add(1, std::memory_order_relaxed);
}

std::unique_ptr<cudf::io::datasource::buffer> leased_scan_io::metadata_read(
  cucascade::io::datasource& source, std::size_t offset, std::size_t size, std::stop_token stop)
{
  auto const& object = source.get_io_object();
  auto const io_ctx  = source.io_ctx();
  auto const transport =
    io_ctx && !_stop.stop_requested() ? _io->metadata_transport(*io_ctx) : std::nullopt;
  // Bytes the backend holds cost no I/O, so there is nothing to admit; a read
  // that starts past the end is the datasource's to answer.
  if (!transport || size == 0 || offset >= object.size() || held_by_backend(object, offset, size)) {
    _metadata_local.fetch_add(1, std::memory_order_relaxed);
    return local_host_read(source, offset, size);
  }
  size = std::min(size, object.size() - offset);

  auto bytes = std::make_unique<metadata_bytes>(size);
  io_exec::metadata_read_request request;
  // The read is waited for before this returns, and the datasource outlives
  // the call: neither the object nor the buffer needs an owner of its own.
  request.io_object =
    std::shared_ptr<const cucascade::io::io_object>(std::shared_ptr<void>{}, &object);
  request.file    = {offset, size};
  request.storage = cucascade::io::owned_span{
    bytes->writable(), size, {}, {cucascade::io::storage_kind::host_pageable, -1, -1}};
  // The caller's token and the query's both end the wait.
  std::stop_source either;
  std::stop_callback const on_caller(stop, [&either] { either.request_stop(); });
  std::stop_callback const on_query(_stop.get_token(), [&either] { either.request_stop(); });
  request.stop = either.get_token();

  io_exec::metadata_read_result result;
  try {
    result = io_exec::read_metadata(*_manager, *_io->provider(), *transport, std::move(request));
  } catch (io_exec::admission_refused const&) {
    // The driver carries no metadata capacity -- one too small to set a unit
    // aside for it.  Nothing was granted and no byte moved, so the footer is
    // read as it always was rather than failing the scan.
    _metadata_local.fetch_add(1, std::memory_order_relaxed);
    return local_host_read(source, offset, size);
  }
  if (!result.staged.ok()) { std::rethrow_exception(result.staged.error); }
  // A footer is parsed whole: bytes that did not arrive are an error here,
  // exactly as a short read is to the datasource.
  if (!result.staged.covers({offset, size})) {
    throw std::runtime_error("[io_exec] metadata read of " + object.object_path() +
                             " returned fewer bytes than asked for");
  }
  bytes->keep(std::move(result.grant));
  _metadata_admitted.fetch_add(1, std::memory_order_relaxed);
  return bytes;
}

std::shared_ptr<io::split_interest> leased_scan_io::install(
  std::shared_ptr<cucascade::io::datasource> const& source,
  std::span<cucascade::io::range const> ranges,
  std::optional<int> gpu,
  std::size_t operator_id)
{
  // Without a GPU there is no arena to stage in, and so nothing to read ahead.
  if (!_readahead || !source || !gpu.has_value() || _stop.stop_requested()) { return nullptr; }
  auto const io_ctx = source->io_ctx();
  if (!io_ctx) { return nullptr; }
  auto route = _io->route_for(*io_ctx, *gpu);
  if (!route) { return nullptr; }
  // Read-ahead stages into look-ahead windows of pinned host memory.  A driver
  // that reads into device slots has none: its slots are the demand windows.
  if (route->storage == io_exec::storage_kind::device) { return nullptr; }
  auto wanted = io_exec::normalize_ranges(ranges, source->get_io_object().size());
  if (wanted.empty()) { return nullptr; }

  io_exec::readahead_driver::source_id scheduled = 0;
  {
    std::lock_guard lock(_interests->mutex);
    auto it = _interests->operators.find(operator_id);
    if (it == _interests->operators.end()) {
      it = _interests->operators
             .emplace(operator_id, _readahead->add_source(_io->session()->query(), operator_id))
             .first;
    }
    scheduled = it->second;
  }
  auto interest = _readahead->install(scheduled,
                                      _io->session(),
                                      source_on(std::move(*route), object_of(source)),
                                      std::move(wanted),
                                      *gpu);
  {
    std::lock_guard lock(_interests->mutex);
    _interests->by_source[source.get()] = interest;
  }
  _installed.fetch_add(1, std::memory_order_relaxed);
  return std::make_shared<leased_split_interest>(
    interest,
    [table = _interests,
     key   = source.get()](std::shared_ptr<io_exec::readahead_interest> const& retired) {
      table->forget(key, retired);
    });
}

std::future<std::size_t> leased_scan_io::device_read_ranges_async(
  std::shared_ptr<cucascade::io::datasource> source,
  std::span<cucascade::io::slice const> slices,
  ::cuda::stream_ref stream)
{
  // The destinations belong to the device current on the calling thread; the
  // read runs elsewhere, so both are resolved here and passed along.
  int const gpu     = rmm::get_current_cuda_device().value();
  auto const io_ctx = source->io_ctx();
  // Where the read goes, and where it goes if the direct driver has no path
  // for this file.  Resolved here, so the choice is the task's.
  std::vector<io_exec::read_path> paths;
  if (io_ctx) { paths = paths_for(*_io, *io_ctx, object_of(source), gpu, true); }
  // The consumer is here.  Whatever read-ahead staged for this source is
  // joined below; nothing more is issued for it.
  auto interest = _interests->find(source.get());
  if (interest) { interest->overtake(); }
  if (paths.empty()) {
    // Nothing was guaranteed to this GPU on this backend -- it has no driver
    // the query leased, the query backs no window for it, or no driver of it
    // can reach the file -- so the read goes where it always went, and what
    // was staged for it goes back.
    if (interest) {
      interest->retire();
      _interests->forget(source.get(), interest);
    }
    _managed.fetch_add(1, std::memory_order_relaxed);
    return source->device_read_ranges_async(slices, stream);
  }
  _leased.fetch_add(1, std::memory_order_relaxed);

  std::vector<cucascade::io::logical_destination> wanted;
  wanted.reserve(slices.size());
  for (auto const& slice : slices) {
    wanted.push_back({slice.rng, slice.dst});
  }
  auto plan = io_exec::plan_bulk_read(wanted, source->get_io_object().size());

  // One thread per vectored read, as the datasource's own async read has: a
  // split reads its files side by side, and each read waits for admission
  // holding nothing.
  return std::async(
    std::launch::async,
    [io        = _io,
     copies    = _copies,
     interests = _interests,
     counters  = _routes,
     interest  = std::move(interest),
     stop      = _stop.get_token(),
     paths     = std::move(paths),
     plan      = std::move(plan),
     gpu,
     stream = static_cast<cucascade::io::stream_handle>(stream.get()),
     source = std::move(source)]() -> std::size_t {
      // The read of this source is over when this returns,
      // however it returns: the split's interest in it ends.
      struct retire_on_exit {
        std::shared_ptr<interest_table> const& table;
        std::shared_ptr<io_exec::readahead_interest> const& interest;
        cucascade::io::datasource const* key;
        ~retire_on_exit()
        {
          if (!interest) { return; }
          interest->retire();
          table->forget(key, interest);
        }
      } const done{interests, interest, source.get()};

      if (plan.destinations.empty()) { return 0; }
      io_exec::demand_reader reader(io->session(), io->provider(), copies);
      io_exec::demand_read_request request;
      request.ranges       = plan.ranges;
      request.destinations = plan.destinations;
      request.gpu          = gpu;
      request.stream       = stream;
      request.device       = gpu;
      request.stop         = stop;
      if (interest) {
        // Window by window, what was staged for the bytes just
        // copied goes back while the rest is still being read.
        request.consumed = [&interest](std::span<cucascade::io::range const> ranges) {
          interest->consumed(ranges);
        };
      }
      // A direct driver refuses a file it cannot reach when the read is
      // submitted, before a byte moved: the read then takes the bounce the
      // query was admitted with -- a pinned window through the context's host
      // driver, then H2D.
      auto const read = io_exec::read_over_paths(reader, paths, std::move(request), [&] {
        if (!interest) { return; }
        interest->retire();
        interests->forget(source.get(), interest);
      });
      if (read) {
        if (paths[read->path].bounce) { counters->bounced.fetch_add(1, std::memory_order_relaxed); }
        return read->stats.copied_bytes;
      }
      // No driver the query leased can reach the file, and nothing was granted
      // for it: it is read where such files always were.
      counters->unrouted.fetch_add(1, std::memory_order_relaxed);
      std::vector<cucascade::io::slice> slices;
      slices.reserve(plan.destinations.size());
      for (auto const& part : plan.destinations) {
        slices.emplace_back(part.file.offset, part.file.size, part.dst);
      }
      // The backend takes the device of the destinations from the thread that
      // submits the read, which this one is not.
      rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{gpu}};
      return source
        ->device_read_ranges_async(slices, ::cuda::stream_ref{static_cast<cudaStream_t>(stream)})
        .get();
    });
}

}  // namespace sirius::scan_manager
