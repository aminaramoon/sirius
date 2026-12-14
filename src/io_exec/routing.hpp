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

#include "io_exec/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>

namespace sirius::io_exec {

/// One physical driver of a backend context, as a query leased it.
struct driver_route {
  transport_id transport{};
  /// The GPU the driver serves and the host node it runs on; -1 where the
  /// driver is not placed.
  int device{-1};
  int numa_node{-1};
  /// What the driver reads into.  A driver that reads into device slots reads
  /// into the memory of its own GPU: it serves that GPU's tasks and no other's.
  storage_kind storage{storage_kind::host_pinned};
};

/// The drivers of one backend context a query may read through, and which of
/// them a task of a given GPU takes.
///
/// A backend context is a pool of drivers -- the reactors of a REST context,
/// each with its own connections -- and a leased read names one of them
/// instead of entering the pool's load balancing.  A task reads through a
/// driver of its own GPU when there is one, so that the bytes land on the node
/// its window lives on; otherwise through the nearest thing to it.  Tasks that
/// tie take turns, which is what spreads a GPU's workers over its drivers.
///
/// Thread safety: @ref add is for setup; everything else may run concurrently.
class driver_router {
 public:
  driver_router() = default;
  driver_router(driver_router const& other) : _routes(other._routes), _turn(other._turn.load()) {}
  driver_router& operator=(driver_router const& other)
  {
    if (this != &other) {
      _routes = other._routes;
      _turn.store(other._turn.load());
    }
    return *this;
  }

  void add(driver_route route) { _routes.push_back(route); }

  [[nodiscard]] bool empty() const noexcept { return _routes.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return _routes.size(); }

  /// The distance of a driver a task cannot read through at all.
  static constexpr int unreachable = 5;

  /// How far a driver is from a task of @p gpu on @p numa_node; lower is
  /// nearer.  0: a driver of that GPU.  1: an unbound driver on the GPU's
  /// node.  2: a driver placed nowhere.  3: another GPU's driver on the same
  /// node.  4: anything else.  @ref unreachable: a driver that reads into
  /// another GPU's memory.
  [[nodiscard]] static int distance(driver_route const& route, int gpu, int numa_node) noexcept
  {
    if (route.device >= 0 && route.device == gpu) { return 0; }
    if (route.storage == storage_kind::device && route.device >= 0) { return unreachable; }
    if (route.device < 0 && route.numa_node >= 0 && route.numa_node == numa_node) { return 1; }
    if (route.device < 0 && route.numa_node < 0) { return 2; }
    if (route.numa_node >= 0 && route.numa_node == numa_node) { return 3; }
    return 4;
  }

  /// The drivers a task of @p gpu on @p numa_node chooses among: the nearest
  /// ones, all at the same distance.  Empty when there is no driver the task
  /// can read through.
  [[nodiscard]] std::vector<driver_route> nearest(int gpu, int numa_node) const
  {
    std::vector<driver_route> out;
    int best = unreachable;
    for (auto const& route : _routes) {
      best = std::min(best, distance(route, gpu, numa_node));
    }
    if (best == unreachable) { return out; }
    for (auto const& route : _routes) {
      if (distance(route, gpu, numa_node) == best) { out.push_back(route); }
    }
    return out;
  }

  /// The driver the next read of a task of @p gpu on @p numa_node goes
  /// through.
  [[nodiscard]] std::optional<driver_route> next(int gpu, int numa_node) const
  {
    auto const candidates = nearest(gpu, numa_node);
    if (candidates.empty()) { return std::nullopt; }
    auto const turn = _turn.fetch_add(1, std::memory_order_relaxed);
    return candidates[turn % candidates.size()];
  }

 private:
  std::vector<driver_route> _routes;
  mutable std::atomic<std::size_t> _turn{0};
};

/// Demand units to ask of one driver for a query: its share of the workers of
/// every GPU that reads through it, each GPU's workers spread evenly over the
/// drivers nearest to it and rounded up, so no worker is left without a unit.
///
/// @param workers_of  `(gpu, numa_node, workers)` of the query.
[[nodiscard]] inline std::size_t workers_through(driver_router const& router,
                                                 driver_route const& driver,
                                                 int gpu,
                                                 int numa_node,
                                                 std::size_t workers)
{
  auto const candidates = router.nearest(gpu, numa_node);
  bool const serves     = std::ranges::any_of(
    candidates, [&](driver_route const& r) { return r.transport == driver.transport; });
  if (!serves || candidates.empty()) { return 0; }
  return (workers + candidates.size() - 1) / candidates.size();
}

}  // namespace sirius::io_exec
