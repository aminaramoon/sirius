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

#include "io_exec/readahead_scheduler.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace sirius::io_exec {

readahead_scheduler::readahead_scheduler(io_exec_manager& manager, starter start, bool threaded)
  : _manager(manager), _start(std::move(start))
{
  // Capacity coming back is one of the two reasons to look again.  The
  // listener only bumps a counter: the pass itself runs on the scheduler's
  // thread, never on the driver that returned the capacity.
  _capacity_listener = _manager.subscribe([this] { wake(); });
  if (threaded) {
    _thread = std::thread([this] { loop(); });
  }
}

readahead_scheduler::~readahead_scheduler() { stop(); }

void readahead_scheduler::wake() noexcept
{
  {
    std::lock_guard lock(_mutex);
    ++_wake;
  }
  _cv.notify_all();
}

void readahead_scheduler::stop() noexcept
{
  // No listener call can be running once the token is gone.
  _capacity_listener.reset();
  {
    std::lock_guard lock(_mutex);
    _stop = true;
  }
  _cv.notify_all();
  if (_thread.joinable()) { _thread.join(); }
}

readahead_scheduler::source_id readahead_scheduler::add_source(std::uint64_t query,
                                                               std::uint64_t order)
{
  std::lock_guard lock(_mutex);
  auto const id      = ++_next_source;
  _sources[id].query = query;
  _sources[id].order = order;
  _query_served.try_emplace(query, 0);
  return id;
}

void readahead_scheduler::publish(source_id source, readahead_split split)
{
  {
    std::lock_guard lock(_mutex);
    auto const it = _sources.find(source);
    if (it == _sources.end()) { return; }
    it->second.splits.push_back(split);
    ++_wake;
  }
  _cv.notify_all();
}

void readahead_scheduler::retire(source_id source, std::uint64_t split)
{
  std::lock_guard lock(_mutex);
  auto const it = _sources.find(source);
  if (it == _sources.end()) { return; }
  std::erase_if(it->second.splits, [split](readahead_split const& s) { return s.id == split; });
}

void readahead_scheduler::close_source(source_id source)
{
  std::lock_guard lock(_mutex);
  auto const it = _sources.find(source);
  if (it == _sources.end()) { return; }
  auto const query = it->second.query;
  _sources.erase(it);
  bool const query_left = std::ranges::any_of(
    _sources, [query](auto const& entry) { return entry.second.query == query; });
  if (!query_left) { _query_served.erase(query); }
}

std::size_t readahead_scheduler::run_pass()
{
  std::size_t started = 0;
  // Transports that had nothing to lend in this pass.  Capacity returning
  // starts a new pass, which is when they are tried again.
  std::set<transport_id> exhausted;
  {
    std::lock_guard lock(_mutex);
    ++_counters.passes;
  }
  for (;;) {
    // Pick: the query served longest ago that has a candidate, and within it
    // the earliest source in execution order, sources of one rank taking turns.
    std::optional<readahead_split> pick;
    source_id picked_source = 0;
    {
      std::lock_guard lock(_mutex);
      if (_stop) { return started; }
      source const* best = nullptr;
      for (auto const& [id, candidate] : _sources) {
        // A source with nothing eligible is passed over, whatever its state.
        auto const split = std::ranges::find_if(candidate.splits, [&](readahead_split const& s) {
          return !exhausted.contains(s.transport);
        });
        if (split == candidate.splits.end()) { continue; }
        bool better = best == nullptr;
        if (!better) {
          auto const turn      = _query_served.at(candidate.query);
          auto const best_turn = _query_served.at(best->query);
          if (turn != best_turn) {
            better = turn < best_turn;
          } else if (candidate.order != best->order) {
            better = candidate.order < best->order;
          } else {
            better = candidate.served < best->served;
          }
        }
        if (better) {
          best          = &candidate;
          pick          = *split;
          picked_source = id;
        }
      }
      if (!pick) { return started; }
      ++_counters.attempts;
    }

    auto const outcome = _start(*pick);

    std::lock_guard lock(_mutex);
    auto const it = _sources.find(picked_source);
    switch (outcome) {
      case readahead_outcome::no_capacity:
        // The split stays exactly where it was.
        exhausted.insert(pick->transport);
        ++_counters.refused;
        break;
      case readahead_outcome::finished:
        if (it != _sources.end()) {
          std::erase_if(it->second.splits,
                        [&](readahead_split const& s) { return s.id == pick->id; });
        }
        break;
      case readahead_outcome::started:
        ++started;
        ++_counters.started;
        if (it != _sources.end()) {
          it->second.served = ++_tick;
          if (auto const turn = _query_served.find(it->second.query); turn != _query_served.end()) {
            turn->second = _tick;
          }
        }
        break;
    }
  }
}

void readahead_scheduler::loop()
{
  std::unique_lock lock(_mutex);
  while (!_stop) {
    // Read the counter before the pass: an event that lands during the pass
    // has moved it, so the wait below returns at once instead of losing it.
    auto const seen = _wake;
    lock.unlock();
    run_pass();
    lock.lock();
    _cv.wait(lock, [&] { return _stop || _wake != seen; });
  }
}

readahead_scheduler::counters readahead_scheduler::stats() const
{
  std::lock_guard lock(_mutex);
  return _counters;
}

std::size_t readahead_scheduler::eligible() const
{
  std::lock_guard lock(_mutex);
  std::size_t total = 0;
  for (auto const& [id, candidate] : _sources) {
    total += candidate.splits.size();
  }
  return total;
}

}  // namespace sirius::io_exec
