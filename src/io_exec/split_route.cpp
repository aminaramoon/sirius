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

#include "io_exec/split_route.hpp"

#include <cucascade/io/execution/types.hpp>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace sirius::io_exec {

namespace cio = cucascade::io;

namespace {

/// Set the result of @p operation; a consumer's callback that throws has the
/// result already.
void settle(std::shared_ptr<cio::managed_read_operation> const& operation,
            cio::managed_read_result result) noexcept
{
  try {
    static_cast<void>(operation->complete(std::move(result)));
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // The result was delivered; the callback's failure is its own.
  }
}

void fail(std::shared_ptr<cio::managed_read_operation> const& operation,
          std::exception_ptr error) noexcept
{
  cio::managed_read_result result;
  result.error = std::move(error);
  settle(operation, std::move(result));
}

/// The bytes @p destinations receive from an object of @p object_size bytes.
[[nodiscard]] std::size_t clipped_bytes(std::span<cio::logical_destination const> destinations,
                                        std::size_t object_size) noexcept
{
  std::size_t bytes = 0;
  for (auto const& destination : destinations) {
    if (destination.file.offset >= object_size) { continue; }
    bytes += std::min(destination.file.size, object_size - destination.file.offset);
  }
  return bytes;
}

}  // namespace

// ---- read_over_paths --------------------------------------------------------

std::optional<path_read> read_over_paths(demand_reader& reader,
                                         std::span<read_path const> paths,
                                         demand_read_request request,
                                         std::function<void()> const& on_refused)
{
  for (std::size_t i = 0; i < paths.size(); ++i) {
    request.kind = paths[i].kind;
    try {
      return path_read{reader.read(paths[i].from, request), i};
    } catch (std::system_error const& refused) {
      // A driver without a complete path for the file says so when the read
      // is submitted, before a byte moved; any other failure is the read's.
      if (refused.code() != cio::make_error_code(cio::io_exec_errc::not_supported)) { throw; }
    }
    if (i == 0) {
      // Nothing was staged for this source on its direct path, and nothing
      // will be.
      if (on_refused) { on_refused(); }
      request.consumed = {};
    }
  }
  return std::nullopt;
}

// ---- read_executor ----------------------------------------------------------

read_executor::read_executor(std::size_t max_threads)
  : _max_threads(std::max<std::size_t>(max_threads, 1))
{
}

read_executor::~read_executor() { close(); }

bool read_executor::submit(std::function<void()> job)
{
  {
    std::lock_guard lock(_mutex);
    if (_closed) { return false; }
    _jobs.push_back(std::move(job));
    // A thread per job that would otherwise wait behind a blocked one, up to
    // the bound; past it jobs queue, which delays a waiter and nothing else.
    if (_jobs.size() > _idle && _threads.size() < _max_threads) {
      try {
        _threads.emplace_back([this] { run(); });
      } catch (...) {
        // With a thread alive the job is merely queued behind it.
        if (_threads.empty()) {
          _jobs.pop_back();
          throw;
        }
      }
    }
  }
  _wake.notify_one();
  return true;
}

void read_executor::close() noexcept
{
  std::vector<std::thread> threads;
  {
    std::lock_guard lock(_mutex);
    _closed = true;
    threads.swap(_threads);
  }
  _wake.notify_all();
  for (auto& thread : threads) {
    if (thread.joinable()) { thread.join(); }
  }
}

std::size_t read_executor::threads() const
{
  std::lock_guard lock(_mutex);
  return _threads.size();
}

void read_executor::run()
{
  std::unique_lock lock(_mutex);
  for (;;) {
    ++_idle;
    _wake.wait(lock, [this] { return _closed || !_jobs.empty(); });
    --_idle;
    // Closed and nothing left: what was queued before the close has run.
    if (_jobs.empty()) { return; }
    auto job = std::move(_jobs.front());
    _jobs.pop_front();
    lock.unlock();
    try {
      job();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // A job reports through its own operations; nothing is owed here.
    }
    // What the job captured is released before the lock is taken again.
    job = nullptr;
    lock.lock();
  }
}

// ---- split_route ------------------------------------------------------------

std::shared_ptr<split_route> split_route::create(split_route_config config)
{
  if (!config.session || !config.provider || !config.device_copies || !config.paths ||
      !config.unrouted) {
    throw std::invalid_argument(
      "split_route needs a session, a provider, a copy engine, its paths and an unrouted read");
  }
  if (!config.counters) { config.counters = std::make_shared<route_counters>(); }
  return std::shared_ptr<split_route>(new split_route(std::move(config)));
}

std::shared_ptr<cio::managed_read_operation> split_route::read(cio::routed_read request)
{
  auto operation = std::make_shared<cio::managed_read_operation>();
  // Storage the caller attached is a destination like any other here: the
  // bytes are staged in the query's window and copied.  The request, which is
  // kept until the read is over, keeps that storage alive.
  request.destinations.reserve(request.destinations.size() + request.attached.size());
  for (auto const& extent : request.attached) {
    request.destinations.push_back({extent.file, extent.storage.data});
  }
  // The device of a read is the calling thread's to say; the read runs
  // elsewhere.
  int gpu = request.kind == cio::copy_kind::host_to_host ? -1 : request.device;
  if (gpu < 0 && _config.current_gpu) {
    try {
      gpu = _config.current_gpu();
    } catch (...) {
      gpu = -1;  // no device to speak of: the read has no window to stage in
    }
  }
  if (_config.stop.stop_requested()) {
    fail(operation, std::make_exception_ptr(admission_cancelled("the read was cancelled")));
    return operation;
  }

  {
    std::lock_guard lock(_mutex);
    _pending.push_back({std::move(request), operation, gpu});
    // A demand read of this source is running: the next one takes this read
    // along with whatever else arrives meanwhile.
    if (std::exchange(_draining, true)) { return operation; }
  }
  std::exception_ptr error;
  try {
    auto const executor = _config.executor.lock();
    if (executor && executor->submit([self = shared_from_this()] { self->drain(); })) {
      return operation;
    }
    error = std::make_exception_ptr(admission_cancelled("the query's leased reads are closed"));
  } catch (...) {
    error = std::current_exception();
  }
  // Nothing will run these reads: they end here, this one included.
  std::vector<pending_read> stranded;
  {
    std::lock_guard lock(_mutex);
    stranded.swap(_pending);
    _draining = false;
  }
  for (auto const& read : stranded) {
    fail(read.operation, error);
  }
  return operation;
}

void split_route::drain() noexcept
{
  for (;;) {
    std::vector<pending_read> batch;
    {
      std::lock_guard lock(_mutex);
      if (_pending.empty()) {
        _draining = false;
        return;
      }
      batch.swap(_pending);
    }
    run(batch);
  }
}

void split_route::run(std::vector<pending_read>& batch) noexcept
{
  // Reads that share a destination kind, a stream and a GPU are one demand
  // read.  A reader issues its chunks alike, so this is one group as a rule.
  std::vector<bool> taken(batch.size(), false);
  for (std::size_t i = 0; i < batch.size(); ++i) {
    if (taken[i]) { continue; }
    std::vector<pending_read*> group;
    try {
      auto const& lead = batch[i];
      for (std::size_t k = i; k < batch.size(); ++k) {
        auto const& other = batch[k];
        if (taken[k] || other.request.object != lead.request.object ||
            other.request.kind != lead.request.kind ||
            other.request.stream != lead.request.stream || other.gpu != lead.gpu) {
          continue;
        }
        taken[k] = true;
        group.push_back(&batch[k]);
      }
      run_group(group);
    } catch (...) {
      // Thrown before any of the group's reads was handed on or delivered: a
      // demand read that throws leaves no grant, claim or copy behind.
      auto const error = std::current_exception();
      taken[i]         = true;
      fail(batch[i].operation, error);
      for (auto* read : group) {
        fail(read->operation, error);
      }
    }
  }
}

void split_route::hand_on(std::span<pending_read*> group) noexcept
{
  for (auto* read : group) {
    _config.counters->unrouted.fetch_add(1, std::memory_order_relaxed);
    try {
      auto inner = _config.unrouted(std::move(read->request));
      if (!inner) {
        throw std::logic_error("split_route: the unrouted read returned no operation");
      }
      inner->on_complete([operation = read->operation](cio::managed_read_result const& result) {
        settle(operation, result);
      });
    } catch (...) {
      // Only this read: the others handed on before it are on their way.
      fail(read->operation, std::current_exception());
    }
  }
}

void split_route::run_group(std::span<pending_read*> group)
{
  auto const& lead     = *group.front();
  bool const to_device = lead.request.kind != cio::copy_kind::host_to_host;
  int const gpu        = lead.gpu;
  if (_config.stop.stop_requested()) { throw admission_cancelled("the read was cancelled"); }

  std::vector<read_path> paths;
  if (gpu >= 0) { paths = _config.paths(lead.request.object, gpu, to_device); }
  if (paths.empty()) {
    // Nothing was guaranteed to this read -- no driver leased for its GPU, no
    // window backed for it -- so it goes where it always went.
    hand_on(group);
    return;
  }

  auto const object_size = paths.front().from.object_size;
  std::vector<cio::logical_destination> wanted;
  std::vector<std::size_t> expected;
  expected.reserve(group.size());
  for (auto const* read : group) {
    expected.push_back(clipped_bytes(read->request.destinations, object_size));
    wanted.insert(
      wanted.end(), read->request.destinations.begin(), read->request.destinations.end());
  }
  auto const plan = plan_bulk_read(wanted, object_size);

  path_read done;
  if (!plan.destinations.empty()) {
    demand_reader reader(
      _config.session, _config.provider, to_device ? _config.device_copies : _host_copies);
    demand_read_request request;
    request.ranges       = plan.ranges;
    request.destinations = plan.destinations;
    request.gpu          = gpu;
    request.stream       = lead.request.stream;
    request.device       = to_device ? gpu : -1;
    request.stop         = _config.stop;
    // The consumer is here.  What read-ahead staged for the source is joined
    // extent by extent and goes back window by window; nothing more is issued
    // ahead for it.  The interest itself ends with the split, not with this
    // read: the reader may come back for more.
    auto const interest = _config.interest ? _config.interest() : nullptr;
    if (interest) {
      interest->overtake();
      request.consumed = [&interest](std::span<cio::range const> ranges) {
        interest->consumed(ranges);
      };
    }
    auto outcome = read_over_paths(reader, paths, std::move(request), [&interest] {
      if (interest) { interest->retire(); }
    });
    if (!outcome) {
      // Every driver refused the file before a byte moved.
      hand_on(group);
      return;
    }
    done = *outcome;
    // The reads of the group resolve to what each of them asked for, which
    // holds only if all of it arrived.
    if (done.stats.copied_bytes != plan.bytes) {
      throw std::runtime_error("[io_exec] a routed read delivered " +
                               std::to_string(done.stats.copied_bytes) + " of " +
                               std::to_string(plan.bytes) + " bytes");
    }
  }

  auto& counters = *_config.counters;
  counters.batches.fetch_add(1, std::memory_order_relaxed);
  counters.leased.fetch_add(group.size(), std::memory_order_relaxed);
  if (!plan.destinations.empty() && paths[done.path].bounce) {
    counters.bounced.fetch_add(group.size(), std::memory_order_relaxed);
  }
  for (std::size_t i = 0; i < group.size(); ++i) {
    cio::managed_read_result result;
    result.bytes = expected[i];
    if (i == 0) {
      // The transport's work was the group's; it is reported once.
      result.windows        = done.stats.windows;
      result.physical_ops   = done.stats.physical_ops;
      result.physical_bytes = done.stats.physical_bytes;
    }
    settle(group[i]->operation, std::move(result));
  }
}

}  // namespace sirius::io_exec
