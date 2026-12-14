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

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sirius::io_exec {

/// An I/O context as Sirius resolves it for a path: the serving backend and the
/// endpoint it reaches.  Two keys can name the same physical resource (two
/// path-scoped contexts on one connection pool, every context of a GPU on its
/// shared cuFile arena); the provider says so by describing them with the same
/// @c transport_id.
struct context_key {
  /// Identity of the resolved backend context.  Never dereferenced here.
  std::uintptr_t backend{0};
  /// The endpoint within that backend, empty where the backend has only one.
  std::string endpoint;
  /// Which physical driver of the backend context: a context is a pool of
  /// them (the reactors of a REST context), and each is a resource of its own.
  std::uint32_t driver{0};

  auto operator<=>(context_key const&) const = default;
};

/// What the provider reports about one physical execution resource.
struct transport_descriptor {
  transport_id id{};
  transport_backend backend{transport_backend::rest};
  transport_role role{transport_role::scan};
  /// For logs and refusals; not an identity.
  std::string label;
  /// The GPU the driver serves and the host node it runs on, or -1 where the
  /// driver is not placed.  A task reads through a driver of its own GPU.
  int device{-1};
  int numa_node{-1};

  /// Whether reads can be leased here: admitted, then submitted to an assigned
  /// context without re-entering shared load balancing.  A provider reports
  /// this only for a complete path; without it the manager refuses guaranteed
  /// admission and the backend stays managed.
  bool leased_rx{false};
  /// The same for writes (spill).
  bool leased_tx{false};
  /// Whether speculation is driven by something other than a scan task.
  /// Speculation is never admitted onto a transport a task would have to
  /// drive, because a background producer must not wait for a scan worker.
  bool independent_speculative_driver{false};

  /// What a window for this transport is made of: pinned host blocks, or
  /// device slots for a backend that reads straight into GPU memory.
  storage_kind storage{storage_kind::host_pinned};
  /// Smallest window that is still one useful read on this backend, including
  /// its alignment and permitted over-read.  The floor of the degrade ladder.
  std::size_t min_window_bytes{0};
  /// Size one physical operation aims at: the target GET or the segment cap.
  std::size_t target_operation_bytes{0};
};

/// What a transport can run right now.
struct transport_capacity {
  /// Units a reservation can always take, whatever unleased traffic is queued:
  /// connections, ring operations, lanes with a slot.  Excludes
  /// @ref control_units, and excludes units the driver leaves to unleased
  /// traffic, because those cannot be guaranteed to anyone.
  std::size_t units{0};
  /// Units the driver itself sets aside for control requests.  Zero for a
  /// driver without such a pool; the manager then carves metadata capacity out
  /// of @ref units.
  std::size_t control_units{0};
};

/// One real allocator block checked out for a window.
struct backed_block {
  std::byte* data{nullptr};
  /// The arena that actually supplied it, which may not be the one asked: its
  /// real memory kind, and the real NUMA node or device.  The manager accounts
  /// the block here, and refuses one that is not window-capable memory.
  storage_domain placement{};
  /// The provider's handle on the reservation the block was checked out under,
  /// so that it goes back to that reservation and no other.
  std::uint32_t origin{0};
};

/// The execution layer as the manager needs it.
///
/// Implemented once over cuCascade (cucascade_provider.hpp) and once as a fake
/// for the host-only tests.  It is deliberately Sirius's own boundary: nothing
/// in it redefines a cuCascade contract type, so the fake and the real adapter
/// stay interchangeable while the shared contract evolves.
///
/// Thread safety: every member may be called concurrently.  The manager calls
/// @c describe, @c warm, @c checkout, @c give_back and @c reclaim_surplus
/// without holding its own lock, so an implementation may block in them.
/// @c try_reserve is the exception: it is called with the manager's lock held.
class execution_provider {
 public:
  virtual ~execution_provider() = default;

  /// The physical resource behind @p key.  Stable for the provider's life.
  [[nodiscard]] virtual transport_descriptor describe(context_key const& key) = 0;

  /// Open or reuse the drivers of @p id and prepare up to @p wanted_units of
  /// immediately runnable capacity (connections, ring operations, lanes with a
  /// slot).  Idempotent, and callable again to ask for more -- or for less:
  /// the manager calls it with what is still wanted when a query leaves, and
  /// with 0 once nobody leases the transport, so that whatever was kept away
  /// from unleased traffic for leases goes back to it.
  /// @return the capacity actually usable now, which may be less than asked.
  [[nodiscard]] virtual transport_capacity warm(transport_id id, std::size_t wanted_units) = 0;

  /// Reserve @p units of execution on @p id for @p traffic: now, whole or not
  /// at all.  The units are held from the moment this returns until the token
  /// is destroyed, whether or not anything was submitted on them, so nothing
  /// else can start on them in between.  A unit still running an operation
  /// when the token goes returns when that operation's physical I/O is over.
  ///
  /// Never blocks.  Called with the manager's lock held: it must not call back
  /// into the manager, and must not fire @ref on_execution_returned inline.
  /// @return the token, or null when the units cannot be taken right now.
  [[nodiscard]] virtual std::shared_ptr<void> try_reserve(transport_id id,
                                                          traffic_class traffic,
                                                          std::size_t units) = 0;

  /// Add @p units to the reservation behind @p token, all or nothing, so one
  /// read can run that many more physical operations at once.  The added
  /// units are held, and returned, with the token.  Never blocks, and is
  /// called with the manager's lock held like @ref try_reserve.
  /// @return false, with the reservation unchanged, when they cannot be taken
  ///         right now or @p token is not a reservation of this provider.
  [[nodiscard]] virtual bool try_extend(std::shared_ptr<void> const& token, std::size_t units) = 0;

  /// Call @p fn whenever execution came back on any transport: a token was
  /// destroyed, or an operation that outlived its token finished.  It runs on
  /// whatever thread returned the capacity, with no provider lock held, and
  /// must not block.  @return a token; @p fn is not called once it is gone.
  [[nodiscard]] virtual std::shared_ptr<void> on_execution_returned(std::function<void()> fn) = 0;

  /// Size of one allocator block of @p domain, or 0 if the domain is unknown.
  [[nodiscard]] virtual std::size_t block_bytes(storage_domain domain) const = 0;

  /// Check out up to @p count real blocks, preferring @p domain, appending them
  /// to @p out.  A block another arena supplied records that arena.
  /// @return blocks appended; fewer than @p count under pressure.
  virtual std::size_t checkout(storage_domain domain,
                               std::size_t count,
                               std::vector<backed_block>& out) = 0;

  /// Return blocks to the reservations they were checked out under.
  virtual void give_back(std::span<backed_block const> blocks) noexcept = 0;

  /// Ask whatever holds eligible surplus on @p domain (LRU residents above
  /// their floor, idle private staging) to return up to @p bytes.  Active
  /// fills, copy sources and protected windows are never taken.
  /// @return bytes the allocator of @p domain can now reuse.
  virtual std::size_t reclaim_surplus(storage_domain domain, std::size_t bytes) = 0;
};

}  // namespace sirius::io_exec
