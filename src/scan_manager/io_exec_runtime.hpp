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
#include "io_exec/readahead_driver.hpp"
#include "io_exec/routing.hpp"
#include "io_exec/types.hpp"

#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sirius::scan_manager {

/// One endpoint a query reads from: the I/O context Sirius resolved for its
/// paths, and the manager's key for each physical driver of that context.
struct query_endpoint {
  std::shared_ptr<cucascade::io::ioctx> io_ctx;
  std::string endpoint;
  /// One key per driver; a context with no contexts of the execution contract
  /// has a single key that describes itself as unbound.
  std::vector<io_exec::context_key> drivers;
};

/// What one admitted query reads through on the leased path: its session with
/// the I/O execution manager, and for each I/O context it leased, the drivers
/// its tasks take.
///
/// Thread safety: every member may be called concurrently.
class query_io {
 public:
  /// Where a task's read goes.
  struct route {
    io_exec::transport_id transport{};
    std::shared_ptr<cucascade::io::rx_context> rx;
    /// The query's extents on this block size: every read of the query that
    /// goes through it meets the others on the same extents.
    std::shared_ptr<cucascade::io::read_registry> registry;
    /// What the driver reads into, which is what the copy to the task's
    /// destination starts from: pinned host blocks, or slots of the task's GPU.
    io_exec::storage_kind storage{io_exec::storage_kind::host_pinned};
  };

  /// Which drivers of a context a read is routed among.
  enum class route_kind : std::uint8_t {
    /// The drivers the context's reads are meant for.
    primary,
    /// The host drivers of a context whose primary drivers read straight into
    /// device memory: where a file those cannot reach is read instead, into a
    /// pinned window the query backed, and copied to the device.
    bounce,
  };

  query_io(std::shared_ptr<io_exec::query_session> session,
           std::shared_ptr<io_exec::contract_provider> provider,
           std::map<int, int> numa_of_gpu);
  ~query_io();
  query_io(query_io const&)            = delete;
  query_io& operator=(query_io const&) = delete;

  [[nodiscard]] std::shared_ptr<io_exec::query_session> const& session() const noexcept
  {
    return _session;
  }
  [[nodiscard]] std::shared_ptr<io_exec::contract_provider> const& provider() const noexcept
  {
    return _provider;
  }

  /// Record that reads of @p io_ctx go through @p driver for this query.  The
  /// context is kept alive for as long as the query may read through it.
  void add_route(std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
                 io_exec::driver_route driver,
                 route_kind kind = route_kind::primary);

  /// Whether this query reads @p io_ctx on the leased path.
  [[nodiscard]] bool leases(cucascade::io::ioctx const& io_ctx) const noexcept;

  /// The driver the next read of a task of @p gpu goes through on @p io_ctx,
  /// or nullopt when that context stays on the managed path for this query,
  /// has no driver of that kind, or the query backs no window for that GPU.
  [[nodiscard]] std::optional<route> route_for(cucascade::io::ioctx const& io_ctx,
                                               int gpu,
                                               route_kind kind = route_kind::primary);

  /// The driver a metadata read of @p io_ctx goes through, or nullopt when the
  /// context stays on the managed path for this query or has no driver that
  /// reads into host memory.  Metadata belongs to no GPU, so the context's
  /// host drivers take turns.
  [[nodiscard]] std::optional<io_exec::transport_id> metadata_transport(
    cucascade::io::ioctx const& io_ctx);

  /// Close admission: waiters wake cancelled, idle windows go back, and the
  /// contexts are no longer kept alive.  Idempotent.
  void close() noexcept;

 private:
  std::shared_ptr<io_exec::query_session> _session;
  std::shared_ptr<io_exec::contract_provider> _provider;
  std::map<int, int> _numa_of_gpu;

  mutable std::mutex _mutex;
  std::vector<std::shared_ptr<cucascade::io::ioctx>> _contexts;
  std::unordered_map<cucascade::io::ioctx const*, io_exec::driver_router> _routers;
  /// Host drivers of contexts whose primary drivers read into device memory.
  std::unordered_map<cucascade::io::ioctx const*, io_exec::driver_router> _bounce_routers;
  /// One registry per extent size, which is the block size of the windows.
  std::map<std::size_t, std::shared_ptr<cucascade::io::read_registry>> _registries;
  /// The same for extents staged in device slots, per GPU: bytes in one GPU's
  /// slot serve that GPU's tasks only.
  std::map<std::pair<int, std::size_t>, std::shared_ptr<cucascade::io::read_registry>>
    _device_registries;
};

/// The I/O execution manager as the Sirius runtime owns it.
///
/// One per runtime, built whether or not read-ahead runs or a pinned cache
/// exists.  It holds the manager, the provider over cuCascade's execution
/// contract, and the mapping from the I/O contexts Sirius resolves for paths to
/// the transports the manager keeps ledgers for: one per physical driver of a
/// context, which is what `ioctx::rx_contexts()` hands out.
///
/// The execution path is opt-in (@c scan_manager.io_execution) and settled per
/// query and backend: a backend whose context offers no leased read path stays
/// on the managed path, with the reason logged -- never by quietly falling back
/// after something was guaranteed.
class io_exec_runtime {
 public:
  /// The contexts of the execution contract behind an I/O context: one binding
  /// per physical driver, or a single empty binding when the backend has none.
  using context_resolver = std::function<std::vector<io_exec::context_binding>(
    std::shared_ptr<cucascade::io::ioctx> const& io_ctx, std::string_view endpoint)>;

  explicit io_exec_runtime(io_exec::execution_path configured, io_exec::manager_config config = {});
  ~io_exec_runtime();
  io_exec_runtime(io_exec_runtime const&)            = delete;
  io_exec_runtime& operator=(io_exec_runtime const&) = delete;

  [[nodiscard]] io_exec::io_exec_manager& manager() noexcept { return *_manager; }
  [[nodiscard]] std::shared_ptr<io_exec::contract_provider> const& provider() const noexcept
  {
    return _provider;
  }
  /// The path the configuration asks for; what a query actually gets is
  /// settled per backend by @ref open_query.
  [[nodiscard]] io_exec::execution_path configured() const noexcept { return _configured; }

  /// Replace how contexts of the contract are found for an I/O context.  The
  /// default asks the context itself (`rx_contexts()` / `tx_contexts()`).
  void set_context_resolver(context_resolver resolver);

  /// Bind every HOST arena of @p reservations as the source of pinned window
  /// blocks of its NUMA node.  @p reclaim asks the pinned caches drawing on
  /// the node to return surplus: `reclaim(numa_node, bytes) -> bytes freed`.
  void bind_host_arenas(cucascade::memory::memory_reservation_manager& reservations,
                        std::function<std::size_t(int numa_node, std::size_t bytes)> reclaim);

  /// The endpoint a path is served from: scheme and authority of a URL
  /// (`s3://bucket`), empty for a local path.  Two paths with the same
  /// endpoint on the same I/O context share connections, and so one warm-up.
  [[nodiscard]] static std::string endpoint_of(std::string_view path);

  /// The manager's keys for @p io_ctx serving @p endpoint, one per driver.
  /// The first call for a context binds whatever contexts of the contract the
  /// backend offers.
  [[nodiscard]] query_endpoint endpoint_for(
    std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
    std::string_view endpoint,
    io_exec::transport_role role = io_exec::transport_role::scan);

  /// Register the started context of a DISK space and warm its transports now,
  /// with no query open: spill and restore must be able to run when scans have
  /// taken everything else, so their capacity is settled before any pressure.
  /// A no-op on the managed path.
  ///
  /// @return how many of the context's drivers offer a leased path; 0 means
  ///         spill and restore keep the DISK space's own staging, as before.
  std::size_t warm_disk_context(std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
                                std::string_view mount);

  /// Admit @p query on the leased path where its endpoints offer it.
  ///
  /// @param lookahead_windows windows per HOST arena to stage read-ahead in,
  ///        beyond the guaranteed ones; backed when there is room and the first
  ///        thing given up under pressure.  Only used under
  ///        @c cache_policy::prefetch with @p speculation.
  /// @return what the query reads through, or null when the configuration
  ///         keeps the managed path, the cache policy does, or none of
  ///         @p endpoints has a leased read path -- in which case nothing is
  ///         reserved and the reason is logged.
  [[nodiscard]] std::shared_ptr<query_io> open_query(std::uint64_t query,
                                                     std::span<io_exec::gpu_demand const> gpus,
                                                     std::span<query_endpoint const> endpoints,
                                                     io_exec::cache_policy policy,
                                                     bool speculation,
                                                     std::size_t lookahead_windows = 0);

  /// Read-ahead on the leased path, shared by every query of the runtime: it
  /// wakes on publication and on capacity coming back, and takes turns between
  /// queries.  Null on the managed path.
  [[nodiscard]] std::shared_ptr<io_exec::readahead_driver> const& readahead() const noexcept
  {
    return _readahead;
  }

  /// The engine that moves staged bytes to device memory.  Built on first use;
  /// it makes no CUDA call until a device copy is submitted.
  [[nodiscard]] std::shared_ptr<cucascade::io::copy_engine> copy_engine();

  /// Close admission for good.  Idempotent.
  void shutdown() noexcept;

 private:
  io_exec::execution_path _configured;
  std::shared_ptr<io_exec::contract_provider> _provider;
  std::unique_ptr<io_exec::io_exec_manager> _manager;
  /// After the manager, which it listens to, so that it goes first.
  std::shared_ptr<io_exec::readahead_driver> _readahead;
  context_resolver _resolver;

  /// An I/O context as the manager's keys name it.  The number, not the
  /// address, is the identity: path-routed contexts are retired and their
  /// addresses reused, and a new context must never inherit the binding of
  /// the one that lived there before.
  struct backend_identity {
    std::weak_ptr<cucascade::io::ioctx> context;
    std::uintptr_t id{0};
    /// Drivers bound for this context: the keys differ only in their index.
    std::uint32_t drivers{0};
  };
  std::mutex _identities_mutex;
  std::unordered_map<cucascade::io::ioctx const*, backend_identity> _identities;
  std::uintptr_t _next_identity{0};

  std::mutex _copy_engine_mutex;
  std::shared_ptr<cucascade::io::copy_engine> _copy_engine;

  /// The "stays managed" notices are logged once, not once per query.
  std::atomic<bool> _managed_notice_logged{false};
  std::atomic<bool> _policy_notice_logged{false};
};

}  // namespace sirius::scan_manager
