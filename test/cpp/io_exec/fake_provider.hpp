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

#include "io_exec/provider.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace sirius::io_exec::test {

/// A scripted execution layer for the host-only tests of the manager.
///
/// It stays on the Sirius side of the provider boundary on purpose: it
/// implements @c execution_provider and defines no execution-contract type of
/// its own.  The adapter over the real contract has its own tests, which run
/// it against a scripted @c cucascade::io::rx_context.
class fake_provider final : public execution_provider,
                            public std::enable_shared_from_this<fake_provider> {
 public:
  struct transport_spec {
    transport_backend backend{transport_backend::fake};
    transport_role role{transport_role::scan};
    bool leased_rx{true};
    bool leased_tx{false};
    bool independent_speculative_driver{true};
    storage_kind storage{storage_kind::host_pinned};
    std::size_t min_window_bytes{0};
    /// General units the driver can ever run, and its control pool.
    std::size_t units{4};
    std::size_t control_units{1};
  };

  struct arena_spec {
    std::size_t block_bytes{4096};
    std::size_t blocks{0};
    /// What a block from here really is; defaults to the arena's own domain.
    /// Set the kind to @c host_pageable to model an allocator that cannot pin.
    storage_domain actual{};
    bool actual_set{false};
    /// Arena that supplies blocks once this one is empty, if any.
    storage_domain fallback{};
    bool has_fallback{false};
  };

  /// Register the transport reached through @p endpoint.
  transport_id add_transport(std::string const& endpoint, transport_spec spec)
  {
    std::lock_guard lock(_mutex);
    auto const id = static_cast<transport_id>(++_next_transport);
    transport t;
    t.spec     = spec;
    t.endpoint = endpoint;
    _transports.emplace(id, std::move(t));
    _by_endpoint[endpoint] = id;
    return id;
  }

  void add_arena(storage_domain domain, arena_spec spec)
  {
    std::lock_guard lock(_mutex);
    arena a;
    a.spec = spec;
    a.free = spec.blocks;
    if (!spec.actual_set) { a.spec.actual = domain; }
    _arenas.emplace(domain, std::move(a));
  }

  // ---- knobs ---------------------------------------------------------------

  /// Blocks of @p domain something else holds and @c reclaim_surplus can free.
  void set_surplus(storage_domain domain, std::size_t blocks)
  {
    std::lock_guard lock(_mutex);
    auto& a   = _arenas.at(domain);
    a.surplus = std::min(blocks, a.free);
    a.free -= a.surplus;
  }

  /// Blocks of @p domain something else holds for good.
  void take_away(storage_domain domain, std::size_t blocks)
  {
    std::lock_guard lock(_mutex);
    auto& a      = _arenas.at(domain);
    auto const n = std::min(blocks, a.free);
    a.free -= n;
    a.taken_away += n;
  }

  /// General units of @p id that unleased traffic occupies right now.
  void set_unleased_busy(transport_id id, std::size_t units)
  {
    {
      std::lock_guard lock(_mutex);
      _transports.at(id).unleased_busy = units;
    }
    fire();
  }

  /// Units the driver has ready when warmed; defaults to every unit.
  void set_ready_units(transport_id id, std::size_t units)
  {
    std::lock_guard lock(_mutex);
    _transports.at(id).ready_limit = units;
  }

  // ---- observation ---------------------------------------------------------

  [[nodiscard]] std::size_t reserved(transport_id id, traffic_class traffic) const
  {
    std::lock_guard lock(_mutex);
    return _transports.at(id).reserved[index_of(traffic)];
  }

  [[nodiscard]] std::size_t warm_calls(transport_id id) const
  {
    std::lock_guard lock(_mutex);
    return _transports.at(id).warm_calls;
  }

  [[nodiscard]] std::size_t last_wanted(transport_id id) const
  {
    std::lock_guard lock(_mutex);
    return _transports.at(id).last_wanted;
  }

  /// Blocks checked out of @p domain's own memory and not returned.
  [[nodiscard]] std::size_t outstanding(storage_domain domain) const
  {
    std::lock_guard lock(_mutex);
    return _arenas.at(domain).out;
  }

  [[nodiscard]] std::size_t outstanding() const
  {
    std::lock_guard lock(_mutex);
    std::size_t total = 0;
    for (auto const& [domain, a] : _arenas) {
      total += a.out;
    }
    return total;
  }

  [[nodiscard]] std::size_t free_blocks(storage_domain domain) const
  {
    std::lock_guard lock(_mutex);
    return _arenas.at(domain).free;
  }

  // ---- execution_provider --------------------------------------------------

  [[nodiscard]] transport_descriptor describe(context_key const& key) override
  {
    std::lock_guard lock(_mutex);
    auto const id = _by_endpoint.at(key.endpoint);
    auto const& t = _transports.at(id);
    transport_descriptor d;
    d.id                             = id;
    d.backend                        = t.spec.backend;
    d.role                           = t.spec.role;
    d.label                          = t.endpoint;
    d.leased_rx                      = t.spec.leased_rx;
    d.leased_tx                      = t.spec.leased_tx;
    d.independent_speculative_driver = t.spec.independent_speculative_driver;
    d.storage                        = t.spec.storage;
    d.min_window_bytes               = t.spec.min_window_bytes;
    return d;
  }

  [[nodiscard]] transport_capacity warm(transport_id id, std::size_t wanted_units) override
  {
    std::lock_guard lock(_mutex);
    auto& t = _transports.at(id);
    ++t.warm_calls;
    t.last_wanted = wanted_units;
    return {std::min(t.spec.units, t.ready_limit), t.spec.control_units};
  }

  [[nodiscard]] std::shared_ptr<void> try_reserve(transport_id id,
                                                  traffic_class traffic,
                                                  std::size_t units) override
  {
    bool control = false;
    {
      std::lock_guard lock(_mutex);
      auto& t            = _transports.at(id);
      auto const general = std::min(t.spec.units, t.ready_limit);
      auto const held    = t.general_reserved + t.unleased_busy;
      if (traffic == traffic_class::metadata &&
          t.control_reserved + units <= t.spec.control_units) {
        t.control_reserved += units;
        control = true;
      } else if (held + units <= general) {
        t.general_reserved += units;
      } else {
        return {};
      }
      t.reserved[index_of(traffic)] += units;
    }
    // A token must be non-null to read as held: it owns its record, which
    // also says how many units to return, since a reservation can grow.
    auto self   = shared_from_this();
    auto* entry = new reservation{id, traffic, units, control};
    {
      std::lock_guard lock(_mutex);
      _reservations.insert(entry);
    }
    return std::shared_ptr<void>(entry, [self](void* held) {
      auto* r = static_cast<reservation*>(held);
      {
        std::lock_guard lock(self->_mutex);
        self->_reservations.erase(r);
        auto& t = self->_transports.at(r->id);
        (r->control ? t.control_reserved : t.general_reserved) -= r->units;
        t.reserved[index_of(r->traffic)] -= r->units;
      }
      delete r;
      self->fire();
    });
  }

  [[nodiscard]] bool try_extend(std::shared_ptr<void> const& token, std::size_t units) override
  {
    std::lock_guard lock(_mutex);
    auto* r = static_cast<reservation*>(token.get());
    if (r == nullptr || !_reservations.contains(r) || r->control) { return false; }
    auto& t            = _transports.at(r->id);
    auto const general = std::min(t.spec.units, t.ready_limit);
    if (t.general_reserved + t.unleased_busy + units > general) { return false; }
    t.general_reserved += units;
    t.reserved[index_of(r->traffic)] += units;
    r->units += units;
    ++_extensions;
    return true;
  }

  /// Successful @ref try_extend calls.
  [[nodiscard]] std::size_t extensions() const
  {
    std::lock_guard lock(_mutex);
    return _extensions;
  }

  [[nodiscard]] std::shared_ptr<void> on_execution_returned(std::function<void()> fn) override
  {
    auto slot = std::make_shared<std::function<void()>>(std::move(fn));
    std::lock_guard lock(_mutex);
    _listeners.push_back(slot);
    return slot;
  }

  [[nodiscard]] std::size_t block_bytes(storage_domain domain) const override
  {
    std::lock_guard lock(_mutex);
    auto const it = _arenas.find(domain);
    return it == _arenas.end() ? 0 : it->second.spec.block_bytes;
  }

  std::size_t checkout(storage_domain domain,
                       std::size_t count,
                       std::vector<backed_block>& out) override
  {
    std::lock_guard lock(_mutex);
    std::size_t given = 0;
    auto it           = _arenas.find(domain);
    while (it != _arenas.end() && given < count) {
      auto& a = it->second;
      while (a.free > 0 && given < count) {
        --a.free;
        ++a.out;
        a.memory.push_back(std::make_unique<std::byte[]>(a.spec.block_bytes));
        auto const origin = static_cast<std::uint32_t>(_origins.size());
        _origins.push_back(it->first);
        out.push_back({a.memory.back().get(), a.spec.actual, origin});
        ++given;
      }
      if (given == count || !a.spec.has_fallback) { break; }
      it = _arenas.find(a.spec.fallback);
    }
    return given;
  }

  void give_back(std::span<backed_block const> blocks) noexcept override
  {
    std::lock_guard lock(_mutex);
    for (auto const& b : blocks) {
      auto& a = _arenas.at(_origins.at(b.origin));
      ++a.free;
      --a.out;
      ++_returned;
    }
  }

  std::size_t reclaim_surplus(storage_domain domain, std::size_t bytes) override
  {
    std::lock_guard lock(_mutex);
    auto const it = _arenas.find(domain);
    if (it == _arenas.end()) { return 0; }
    auto& a           = it->second;
    auto const blocks = std::min(a.surplus, blocks_for(bytes, a.spec.block_bytes));
    a.surplus -= blocks;
    a.free += blocks;
    ++_reclaim_calls;
    return blocks * a.spec.block_bytes;
  }

  [[nodiscard]] std::size_t reclaim_calls() const
  {
    std::lock_guard lock(_mutex);
    return _reclaim_calls;
  }

  /// Tell subscribers that execution came back, as a driver would.
  void fire()
  {
    std::vector<std::shared_ptr<std::function<void()>>> live;
    {
      std::lock_guard lock(_mutex);
      for (auto it = _listeners.begin(); it != _listeners.end();) {
        if (auto slot = it->lock()) {
          live.push_back(std::move(slot));
          ++it;
        } else {
          it = _listeners.erase(it);
        }
      }
    }
    for (auto const& slot : live) {
      (*slot)();
    }
  }

 private:
  struct transport {
    transport_spec spec;
    std::string endpoint;
    std::size_t ready_limit{static_cast<std::size_t>(-1)};
    std::size_t general_reserved{0};
    std::size_t control_reserved{0};
    std::size_t unleased_busy{0};
    std::array<std::size_t, k_traffic_class_count> reserved{};
    std::size_t warm_calls{0};
    std::size_t last_wanted{0};
  };

  /// What a reservation token points at.
  struct reservation {
    transport_id id{};
    traffic_class traffic{traffic_class::demand};
    std::size_t units{0};
    bool control{false};
  };

  struct arena {
    arena_spec spec;
    std::size_t free{0};
    std::size_t out{0};
    std::size_t surplus{0};
    std::size_t taken_away{0};
    std::vector<std::unique_ptr<std::byte[]>> memory;
  };

  mutable std::mutex _mutex;
  std::uint64_t _next_transport{0};
  std::map<transport_id, transport> _transports;
  std::map<std::string, transport_id> _by_endpoint;
  std::map<storage_domain, arena> _arenas;
  /// The arena each handed-out block came from, by its @c origin.
  std::vector<storage_domain> _origins;
  std::vector<std::weak_ptr<std::function<void()>>> _listeners;
  /// Reservations alive, so a foreign token is never cast.
  std::unordered_set<reservation*> _reservations;
  std::size_t _extensions{0};
  std::size_t _returned{0};
  std::size_t _reclaim_calls{0};
};

}  // namespace sirius::io_exec::test
