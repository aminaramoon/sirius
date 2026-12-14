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

#include "io_exec/readahead_driver.hpp"

#include <cucascade/io/execution/staged_result.hpp>

#include <mutex>
#include <unordered_map>
#include <utility>

namespace sirius::io_exec {

namespace cio = cucascade::io;

namespace detail {

/// What the driver and its interests share.  An interest only ever holds it
/// weakly: a split may be disposed after the runtime stopped reading ahead.
struct readahead_core {
  std::shared_ptr<contract_provider> provider;

  /// Guards @ref published, @ref scheduler and every interest's id.  Taken
  /// before the scheduler's own mutex, never after it: the scheduler calls
  /// @ref start with none of its locks held.
  std::mutex mutex;
  std::unordered_map<std::uint64_t, std::weak_ptr<readahead_interest>> published;
  std::uint64_t next_id{0};
  /// Null once the driver stopped.
  readahead_scheduler* scheduler{nullptr};

  std::atomic<std::uint64_t> windows_started{0};
  std::atomic<std::uint64_t> windows_completed{0};
  std::atomic<std::uint64_t> windows_failed{0};
  std::atomic<std::uint64_t> physical_bytes{0};
  std::atomic<std::uint64_t> installed{0};
  std::atomic<std::uint64_t> published_total{0};
  std::atomic<std::uint64_t> retired{0};
  std::atomic<std::uint64_t> attempts_failed{0};

  [[nodiscard]] readahead_outcome start(readahead_split const& split)
  {
    std::shared_ptr<readahead_interest> interest;
    {
      std::lock_guard lock(mutex);
      if (auto const it = published.find(split.id); it != published.end()) {
        interest = it->second.lock();
      }
    }
    // Gone between the pick and here: nothing is left to read ahead for it.
    if (!interest) { return readahead_outcome::finished; }
    try {
      return interest->issue(*this);
    } catch (...) {
      // Read-ahead is optional work on the scheduler's thread: an attempt that
      // failed -- an allocation, a transport that refused the submission --
      // leaves the split where it was, for demand or for the next event.
      attempts_failed.fetch_add(1, std::memory_order_relaxed);
      return readahead_outcome::no_capacity;
    }
  }
};

}  // namespace detail

// ---- readahead_interest -------------------------------------------------------

readahead_interest::readahead_interest(std::weak_ptr<detail::readahead_core> core,
                                       readahead_scheduler::source_id source,
                                       std::shared_ptr<query_session> session,
                                       split_source from,
                                       std::vector<cio::range> ranges,
                                       int gpu)
  : _core(std::move(core)),
    _source(source),
    _session(std::move(session)),
    _gpu(gpu),
    _handle(std::move(from), std::move(ranges), true)
{
}

readahead_interest::~readahead_interest() { retire(); }

void readahead_interest::publish()
{
  auto const core = _core.lock();
  if (!core) { return; }
  std::lock_guard lock(core->mutex);
  // Checked under the lock retire() unpublishes under: an interest retired a
  // moment ago is either seen as retired here or removed again there.
  if (retired() || _id != 0 || core->scheduler == nullptr) { return; }
  _id = ++core->next_id;
  core->published.emplace(_id, weak_from_this());
  core->published_total.fetch_add(1, std::memory_order_relaxed);
  // Only queues the split and bumps the scheduler's wake counter.
  core->scheduler->publish(_source, {_id, _handle.source().transport, _gpu});
}

void readahead_interest::retire() noexcept
{
  if (_retired.exchange(true, std::memory_order_acq_rel)) { return; }
  // Unissued claims go back at once; an extent on a driver finishes first.
  _handle.retire();
  auto const core = _core.lock();
  if (!core) { return; }
  core->retired.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard lock(core->mutex);
  if (_id == 0) { return; }
  core->published.erase(_id);
  if (core->scheduler != nullptr) { core->scheduler->retire(_source, _id); }
}

void readahead_interest::overtake() noexcept { _handle.overtake(); }

void readahead_interest::consumed(std::span<cio::range const> ranges)
{
  if (!retired()) { _handle.consumed(ranges); }
}

readahead_outcome readahead_interest::issue(detail::readahead_core& core)
{
  // A split that was consumed, or whose query is over, has nothing to gain.
  if (retired() || _session->closed()) { return readahead_outcome::finished; }
  if (_handle.pending_speculative() == 0) { return readahead_outcome::finished; }

  // A unit and a window, both or neither, out of what nothing protected
  // could use.  Shared with the completion below, which is what returns them.
  auto grant =
    std::make_shared<speculative_grant>(_session->borrow(_handle.source().transport, _gpu));
  if (!*grant) { return readahead_outcome::no_capacity; }

  auto const operation = _handle.start_speculative(*grant, *core.provider);
  // Demand got to the bytes while the window was being borrowed: the late
  // borrower backs out, and the grant goes back as it leaves this scope.
  if (!operation) { return readahead_outcome::finished; }

  core.windows_started.fetch_add(1, std::memory_order_relaxed);
  // Everything the callback needs exists before it is registered: the read
  // may have completed already, and the callback then runs right here.
  operation->on_complete([grant, weak = _core](cio::staged_result const& result) {
    // The physical read is over, so the unit goes back now.  The blocks stay
    // with the extents read into them, which hold the window themselves: they
    // are dropped when the last split interested in them retires.
    grant->release();
    if (auto const shared = weak.lock()) {
      shared->physical_bytes.fetch_add(result.physical_bytes, std::memory_order_relaxed);
      (result.ok() ? shared->windows_completed : shared->windows_failed)
        .fetch_add(1, std::memory_order_relaxed);
    }
  });
  return readahead_outcome::started;
}

// ---- readahead_driver ---------------------------------------------------------

readahead_driver::readahead_driver(io_exec_manager& manager,
                                   std::shared_ptr<contract_provider> provider,
                                   bool threaded)
  : _core(std::make_shared<detail::readahead_core>())
{
  _core->provider = std::move(provider);
  // A plain pointer is enough for the starter: the scheduler is stopped, and
  // its thread joined, before the driver lets go of the core.
  _scheduler = std::make_unique<readahead_scheduler>(
    manager,
    [core = _core.get()](readahead_split const& split) { return core->start(split); },
    threaded);
  std::lock_guard lock(_core->mutex);
  _core->scheduler = _scheduler.get();
}

readahead_driver::~readahead_driver() { stop(); }

void readahead_driver::stop() noexcept
{
  {
    // After this no interest reaches the scheduler any more.  A call already
    // inside it holds this mutex, so it has returned by the time we go on.
    std::lock_guard lock(_core->mutex);
    _core->scheduler = nullptr;
  }
  // Joins the thread with no lock held: a pass in flight may be taking the
  // core's mutex to look a split up.
  _scheduler->stop();
}

readahead_driver::source_id readahead_driver::add_source(std::uint64_t query, std::uint64_t order)
{
  return _scheduler->add_source(query, order);
}

void readahead_driver::close_source(source_id source) { _scheduler->close_source(source); }

std::shared_ptr<readahead_interest> readahead_driver::install(
  source_id source,
  std::shared_ptr<query_session> session,
  split_source from,
  std::vector<cio::range> ranges,
  int gpu)
{
  _core->installed.fetch_add(1, std::memory_order_relaxed);
  return std::make_shared<readahead_interest>(
    _core, source, std::move(session), std::move(from), std::move(ranges), gpu);
}

std::size_t readahead_driver::run_pass() { return _scheduler->run_pass(); }

readahead_driver::counters readahead_driver::stats() const
{
  auto const scheduled = _scheduler->stats();
  counters out;
  out.windows_started   = _core->windows_started.load(std::memory_order_relaxed);
  out.windows_completed = _core->windows_completed.load(std::memory_order_relaxed);
  out.windows_failed    = _core->windows_failed.load(std::memory_order_relaxed);
  out.physical_bytes    = _core->physical_bytes.load(std::memory_order_relaxed);
  out.installed         = _core->installed.load(std::memory_order_relaxed);
  out.published         = _core->published_total.load(std::memory_order_relaxed);
  out.retired           = _core->retired.load(std::memory_order_relaxed);
  out.attempts_failed   = _core->attempts_failed.load(std::memory_order_relaxed);
  out.refused           = scheduled.refused;
  out.passes            = scheduled.passes;
  return out;
}

std::size_t readahead_driver::eligible() const { return _scheduler->eligible(); }

}  // namespace sirius::io_exec
