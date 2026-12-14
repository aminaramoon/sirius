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
#include "io_exec/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace sirius::io_exec {

namespace detail {
struct manager_core;
struct session_core;
}  // namespace detail

/// Process-wide settings of the manager.
struct manager_config {
  /// Units of every scan transport that only metadata may occupy, so an open or
  /// a footer read can always start while scan reads saturate the rest.
  std::size_t metadata_units{1};
  /// Units of a DISK transport that only spill writes may occupy.
  std::size_t spill_units{1};
  /// Units of a DISK transport that only restore reads may occupy.
  std::size_t restore_units{1};
  /// Bytes of metadata result buffers (footers) that may be outstanding at
  /// once.  One request is always admitted, however large.
  std::size_t metadata_buffer_bytes{256UL << 20};
  /// Bytes of one demand window when a query does not say.
  std::size_t window_bytes{64UL << 20};
  /// Units asked of a transport for read-ahead, as a percentage of the demand
  /// units its sessions asked for.  Only a request: the provider reports what
  /// is really usable, and read-ahead only ever runs on what is left over.
  std::size_t speculative_units_percent{100};
  /// Most units one demand read may hold at once.  A read is guaranteed one;
  /// it may widen (@c demand_grant::try_widen) to as many as its window holds
  /// operations of the transport's target size, up to this, out of capacity
  /// nothing protected could use.  The manager asks each transport for that
  /// much per admitted worker, so the surplus exists where the driver has it.
  std::size_t max_units_per_read{8};
};

/// Simultaneous scan workers one GPU contributes, and the arena its HOST
/// windows come from.
struct gpu_demand {
  int gpu{0};
  /// NUMA node of the GPU: where its HOST-staged windows should live.
  int numa_node{0};
  /// Admitted simultaneous scan workers on this GPU, @c P[g].
  std::size_t workers{1};
};

/// What a query asks for when it is admitted.
struct admission_request {
  /// Raw query id, for logs and fairness order.  Unique among open sessions.
  std::uint64_t query{0};
  std::vector<gpu_demand> gpus;
  /// Desired bytes of one window, @c W; 0 takes the manager's default.
  std::size_t window_bytes{0};
  /// Smallest window still useful to this query; 0 takes one allocator block.
  /// Raised to each transport's own minimum as transports are warmed.
  std::size_t min_window_bytes{0};
  /// Extra windows per HOST arena for read-ahead under @c cache_policy::prefetch.
  /// Optional: backed when there is room, dropped first under pressure.
  std::size_t lookahead_windows{0};
  /// Extra windows per HOST arena that let a task read its next window while
  /// the copies of the previous one are still in flight.  Optional likewise.
  std::size_t overlap_windows{0};
  cache_policy policy{cache_policy::lru};
  /// Whether this query reads ahead at all.
  bool speculation{true};
  /// Whether to back pinned HOST windows at admission.  False for a query
  /// whose every backend reads straight into device slots; those are backed
  /// per GPU when such a transport is warmed.
  bool host_windows{true};
};

/// What was actually backed on one storage arena.
struct domain_grant {
  storage_domain domain{};
  /// Bytes of one window here, after any reduction.
  std::size_t window_bytes{0};
  /// Guaranteed windows backed by real blocks.
  std::size_t demand_windows{0};
  /// Optional windows backed by real blocks.
  std::size_t optional_windows{0};
  /// Blocks another arena supplied.
  std::size_t foreign_blocks{0};
};

/// The actual grant of an admission or an extension.
struct admission_report {
  /// False means nothing is guaranteed: the query stays on the managed path.
  bool admitted{false};
  std::vector<domain_grant> domains;
  /// The steps of the degrade ladder that were taken, in order.
  std::vector<std::string> steps;
  /// Why admission was refused, when it was.
  std::string refusal;
};

/// What warming one endpoint settled for a session.
struct endpoint_admission {
  /// The path this query's reads take on this backend, for its whole life.
  execution_path path{execution_path::managed};
  transport_descriptor transport{};
  /// Units of the transport usable right now, as the provider reported.
  std::size_t usable_units{0};
  /// Units this session may always hold at once for demand.
  std::size_t guaranteed_units{0};
  /// Why the backend stays managed, when it does.
  std::string reason;
};

/// Growth a session asks for once metadata says what it will really read.
struct extension_request {
  /// New totals per GPU; a GPU not listed keeps its current width.
  std::vector<gpu_demand> gpus;
  /// New total of look-ahead windows per HOST arena; nullopt keeps it.
  std::optional<std::size_t> lookahead_windows;
  /// New total of overlap windows per HOST arena; nullopt keeps it.
  std::optional<std::size_t> overlap_windows;
};

/// A backed window: real allocator blocks a read can land in.
///
/// Shared, because the bytes outlive the execution that produced them: a copy
/// in flight keeps its source alive.  The blocks go back -- to the session's
/// pool, or to the allocator once the session is draining -- when the last
/// reference is dropped, which is the storage release point.
class window_lease {
 public:
  window_lease(std::shared_ptr<detail::session_core> session,
               storage_domain home,
               std::size_t block_bytes,
               std::vector<backed_block> blocks,
               bool optional) noexcept;
  ~window_lease();
  window_lease(window_lease const&)            = delete;
  window_lease& operator=(window_lease const&) = delete;

  [[nodiscard]] std::span<backed_block const> blocks() const noexcept { return _blocks; }
  [[nodiscard]] std::size_t block_bytes() const noexcept { return _block_bytes; }
  [[nodiscard]] std::size_t bytes() const noexcept { return _blocks.size() * _block_bytes; }
  /// The arena this window was asked from; a block may sit elsewhere.
  [[nodiscard]] storage_domain home() const noexcept { return _home; }
  [[nodiscard]] bool optional() const noexcept { return _optional; }

 private:
  std::shared_ptr<detail::session_core> _session;
  storage_domain _home;
  std::size_t _block_bytes;
  std::vector<backed_block> _blocks;
  bool _optional;
};

/// One bounded demand operation: execution on a transport, with its driver,
/// and a backed window, admitted together.
///
/// The two halves end at different moments.  Execution goes back when the
/// physical read has been validated (@ref release_execution); the window stays
/// until the last copy out of it has retired.  A split larger than one window
/// keeps its window and takes execution again at each window boundary
/// (@ref reacquire_execution), which is the only wait made while holding
/// anything -- and what it holds, nothing else can be waiting on.
class demand_grant {
 public:
  demand_grant() noexcept = default;
  ~demand_grant() { release(); }
  demand_grant(demand_grant&& other) noexcept;
  demand_grant& operator=(demand_grant&& other) noexcept;
  demand_grant(demand_grant const&)            = delete;
  demand_grant& operator=(demand_grant const&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return _session != nullptr; }
  [[nodiscard]] transport_id transport() const noexcept { return _transport; }
  [[nodiscard]] int gpu() const noexcept { return _gpu; }
  [[nodiscard]] bool has_execution() const noexcept { return _has_execution; }

  /// Execution units held right now: the granted one and any it was widened by.
  [[nodiscard]] std::size_t units() const noexcept { return _has_execution ? 1 + _extra_units : 0; }

  /// Take up to @p extra more units for this read, so it can run that many
  /// more physical operations at once.  Only capacity nothing protected could
  /// use is taken -- never a protected class's floor, another query's
  /// guarantee, or what this query's other workers are guaranteed -- and it
  /// goes back with the grant's execution.  Never waits.
  /// @return units added; 0 when none could be.
  std::size_t try_widen(std::size_t extra);

  /// The window.  Hold the pointer for as long as anything reads its bytes.
  [[nodiscard]] std::shared_ptr<window_lease> const& storage() const noexcept { return _storage; }

  /// The provider's reservation of the execution unit: what a read is
  /// submitted on.  Null once execution was released.
  [[nodiscard]] std::shared_ptr<void> const& execution() const noexcept { return _execution; }

  /// The physical read is over: validated or terminally failed, callbacks
  /// accounted for, the transport done touching the buffers.  Idempotent.
  void release_execution() noexcept;

  /// Take execution again for the next window.  Waits fairly and cancellably.
  /// @throws admission_cancelled if the session closed or @p stop fired; the
  ///         window is still held then, and released with the grant.
  void reacquire_execution(std::stop_token stop);

  /// A second backed window, if one is free, so the next read can start while
  /// the copies of this one are still in flight.  Never waits.
  [[nodiscard]] std::shared_ptr<window_lease> try_extra_window();

  /// Give back everything this grant still holds.  Idempotent.
  void release() noexcept;

 private:
  friend struct detail::manager_core;
  std::shared_ptr<detail::session_core> _session;
  transport_id _transport{};
  int _gpu{-1};
  bool _has_execution{false};
  std::size_t _extra_units{0};
  std::shared_ptr<void> _execution;
  std::shared_ptr<window_lease> _storage;
};

/// Capacity for one read-ahead window, taken only from what nothing protected
/// could use.  Empty when either half was unavailable.
class speculative_grant {
 public:
  speculative_grant() noexcept = default;
  ~speculative_grant() { release(); }
  speculative_grant(speculative_grant&& other) noexcept;
  speculative_grant& operator=(speculative_grant&& other) noexcept;
  speculative_grant(speculative_grant const&)            = delete;
  speculative_grant& operator=(speculative_grant const&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return _session != nullptr; }
  [[nodiscard]] transport_id transport() const noexcept { return _transport; }
  [[nodiscard]] bool has_execution() const noexcept { return _has_execution; }

  /// Query-owned blocks to stage into, under @c cache_policy::prefetch; null
  /// where the cache supplies the storage.
  [[nodiscard]] std::shared_ptr<window_lease> const& storage() const noexcept { return _storage; }

  /// The provider's reservation of the execution unit; null once released.
  [[nodiscard]] std::shared_ptr<void> const& execution() const noexcept { return _execution; }

  void release_execution() noexcept;
  void release() noexcept;

 private:
  friend struct detail::manager_core;
  std::shared_ptr<detail::session_core> _session;
  transport_id _transport{};
  bool _has_execution{false};
  std::shared_ptr<void> _execution;
  std::shared_ptr<window_lease> _storage;
};

/// Protected capacity for one metadata, spill or restore operation.  It can
/// always finish without first acquiring scan resources.
class protected_grant {
 public:
  protected_grant() noexcept = default;
  ~protected_grant() { release(); }
  protected_grant(protected_grant&& other) noexcept;
  protected_grant& operator=(protected_grant&& other) noexcept;
  protected_grant(protected_grant const&)            = delete;
  protected_grant& operator=(protected_grant const&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return _core != nullptr; }
  [[nodiscard]] traffic_class traffic() const noexcept { return _class; }
  [[nodiscard]] transport_id transport() const noexcept { return _transport; }
  /// For a metadata grant, what the operation does on its transport.
  [[nodiscard]] metadata_kind metadata() const noexcept { return _metadata; }
  /// Bytes of result buffer accounted to this grant.
  [[nodiscard]] std::size_t result_bytes() const noexcept { return _result_bytes; }
  /// The provider's reservation of the unit the operation runs on.
  [[nodiscard]] std::shared_ptr<void> const& execution() const noexcept { return _execution; }

  /// Account a result buffer of @p bytes in place of the current one, once
  /// its real size is known.  Shrinking always succeeds.  Growing never
  /// waits: false means the budget has no room, and the caller should release
  /// and acquire again with the larger size.
  [[nodiscard]] bool resize_result(std::size_t bytes) noexcept;

  /// Return the unit once the operation is off its transport, keeping the
  /// result buffer accounted until @ref release: the next protected operation
  /// starts while this one's result is still being used.  Idempotent.
  void release_execution() noexcept;

  void release() noexcept;

 private:
  friend struct detail::manager_core;
  std::shared_ptr<detail::manager_core> _core;
  transport_id _transport{};
  traffic_class _class{traffic_class::metadata};
  metadata_kind _metadata{metadata_kind::control};
  std::size_t _result_bytes{0};
  bool _has_unit{false};
  std::shared_ptr<void> _execution;
};

/// Generations of the two things capacity is made of.  A waiter records them,
/// tries, and on failure waits for either to move: a release that lands between
/// the try and the wait has already moved one, so it cannot be missed.
struct capacity_generation {
  std::uint64_t execution{0};
  std::uint64_t storage{0};

  bool operator==(capacity_generation const&) const = default;
};

/// The shape of one window, so a reader can cut a split into window-sized
/// pieces before it asks for a grant.
struct window_geometry {
  std::size_t blocks{0};
  std::size_t block_bytes{0};

  [[nodiscard]] std::size_t bytes() const noexcept { return blocks * block_bytes; }
};

/// What one query holds: its windows, its share of each transport it warmed,
/// and the right to ask for grants.
class query_session {
 public:
  explicit query_session(std::shared_ptr<detail::session_core> core) noexcept;
  /// Closes the session (see @ref close).
  ~query_session();
  query_session(query_session const&)            = delete;
  query_session& operator=(query_session const&) = delete;

  [[nodiscard]] std::uint64_t query() const noexcept;

  /// What admission actually backed.  Updated by @ref extend.
  [[nodiscard]] admission_report admission() const;

  /// Warm the transport behind @p key before its first metadata I/O: open or
  /// reuse its drivers, prepare connections, secure metadata capacity, and
  /// settle which path this query uses there.  Idempotent per transport.
  /// @p wanted_units: demand units to ask for; 0 asks for one per admitted
  /// worker.
  endpoint_admission warm_endpoint(context_key const& key, std::size_t wanted_units = 0);

  /// The window a task of @p gpu reads into on @p transport; zero blocks when
  /// the session backs none there.
  [[nodiscard]] window_geometry geometry(transport_id transport, int gpu) const;

  /// Grow admitted demand concurrency and look-ahead.  A failed extension
  /// leaves what was granted before intact; the report says what holds now.
  admission_report extend(extension_request const& request);

  /// A grant for one bounded demand operation on @p transport for a task of
  /// @p gpu.  Waits fairly and cancellably, holding nothing.
  /// @throws admission_cancelled, admission_refused (transport not leased by
  ///         this session, or no window pool for the GPU).
  [[nodiscard]] demand_grant acquire(transport_id transport, int gpu, std::stop_token stop = {});

  /// The same without waiting; empty when it would have had to.
  [[nodiscard]] demand_grant try_acquire(transport_id transport, int gpu);

  /// Try once for a read-ahead window on @p transport, staged for @p gpu.
  /// Empty if execution or storage is unavailable, if the transport has no
  /// independent driver for speculation, or if demand is waiting.
  [[nodiscard]] speculative_grant borrow(transport_id transport, int gpu);

  /// A source on @p transport finished.  When the session's last source there
  /// is gone its guarantee on that transport returns to the others, while the
  /// transport itself stays warm.
  void release_source(transport_id transport);

  /// Count one more source of this session on @p transport.
  void add_source(transport_id transport);

  /// The last scan finished: stop speculative admission and return the
  /// session's idle storage now, the rest as its I/O and copies drain.
  void finish_scans();

  /// Close admission, wake every waiter with @c admission_cancelled, and
  /// return idle storage.  Windows still referenced go back when their last
  /// reference does.  Idempotent.
  void close() noexcept;

  [[nodiscard]] bool closed() const noexcept;

 private:
  std::shared_ptr<detail::session_core> _core;
};

/// One row of @ref io_exec_manager::snapshot for a transport.
struct transport_usage {
  transport_descriptor transport{};
  std::size_t capacity{0};
  std::size_t in_use[k_traffic_class_count]{};
  std::size_t floor[k_traffic_class_count]{};
  std::size_t waiters{0};
};

/// One row of @ref io_exec_manager::snapshot for a storage arena.
struct storage_usage {
  /// The arena that actually supplied the blocks.
  storage_domain domain{};
  /// Blocks checked out on it, per query.
  std::vector<std::pair<std::uint64_t, std::size_t>> blocks_by_query;
  std::size_t blocks{0};
};

struct manager_snapshot {
  std::vector<transport_usage> transports;
  std::vector<storage_usage> storage;
  std::size_t metadata_buffer_bytes{0};
  std::size_t sessions{0};
};

/// Runtime-scoped admission for scan I/O.
///
/// One per Sirius runtime, alive whether or not read-ahead runs or a pinned
/// cache exists.  It keeps one ledger per physical resource -- a transport, a
/// storage arena -- and coordinates every query against them.  Capacity for
/// metadata, demand, spill and restore is protected per kind; read-ahead gets
/// only what none of them could use at that instant.
class io_exec_manager {
 public:
  io_exec_manager(std::shared_ptr<execution_provider> provider, manager_config config = {});
  /// Closes every session still open.  Grants and windows may outlive the
  /// manager object: they keep its state, and the provider, alive.
  ~io_exec_manager();
  io_exec_manager(io_exec_manager const&)            = delete;
  io_exec_manager& operator=(io_exec_manager const&) = delete;

  [[nodiscard]] manager_config const& config() const noexcept;

  /// Admit a query: back its minimum windows with real blocks now, before scan
  /// traffic can create the pressure that would refuse them, and as much of
  /// the rest of @p request as there is room for.  The session is returned
  /// even when admission is refused; it then grants nothing and every endpoint
  /// it warms resolves to the managed path.
  [[nodiscard]] std::shared_ptr<query_session> open_session(admission_request const& request);

  /// Register a transport for metadata, spill or restore without a session --
  /// a DISK context at startup, an endpoint a catalog call touches.
  /// Idempotent.  @return the transport and its usable units.
  endpoint_admission warm_transport(context_key const& key, std::size_t wanted_units = 0);

  /// Protected capacity for one metadata operation on @p transport and the
  /// @p result_bytes its result buffer needs, admitted together.  @p kind says
  /// whether it is a control request or an ordinary host read of footer bytes;
  /// both draw on the same protected capacity.  Waits only for other metadata,
  /// never for scan traffic.
  /// @throws admission_cancelled, admission_refused (transport never warmed)
  [[nodiscard]] protected_grant acquire_metadata(transport_id transport,
                                                 metadata_kind kind       = metadata_kind::control,
                                                 std::size_t result_bytes = 0,
                                                 std::stop_token stop     = {});

  /// The same without waiting; empty when it would have had to.
  [[nodiscard]] protected_grant try_acquire_metadata(transport_id transport,
                                                     metadata_kind kind = metadata_kind::control,
                                                     std::size_t result_bytes = 0);

  /// Protected capacity for one spill write or restore read on a DISK
  /// transport.  @p traffic is @c spill or @c restore.
  /// @throws admission_cancelled, admission_refused, std::invalid_argument
  [[nodiscard]] protected_grant acquire_protected(transport_id transport,
                                                  traffic_class traffic,
                                                  std::stop_token stop = {});

  /// Close admission for good: every waiter is woken with
  /// @c admission_cancelled and every open session is closed.  Idempotent.
  void shutdown() noexcept;

  /// Give HOST memory back under pressure: idle optional windows first, then
  /// -- unless @p optional_only -- idle guaranteed windows above each
  /// session's minimum of one per arena.  A window in use is never taken.
  /// @return bytes returned to the allocator of @p domain.
  std::size_t relieve_pressure(storage_domain domain,
                               std::size_t bytes,
                               bool optional_only = false);

  /// What @ref relieve_pressure could return on @p domain right now.  A
  /// snapshot: a window may be taken into use before the call that follows.
  [[nodiscard]] std::size_t relievable_bytes(storage_domain domain,
                                             bool optional_only = false) const;

  /// The current generations; see @ref capacity_generation.
  [[nodiscard]] capacity_generation generation() const noexcept;

  /// Block until either generation differs from @p seen, or @p stop fires.
  /// @return false if stopped first.
  bool wait_for_change(capacity_generation seen, std::stop_token stop) const;

  /// Call @p listener whenever capacity returns, with no manager lock held.
  /// It must not block and must not throw.  @return a token; the listener is
  /// removed, and guaranteed not to be running, once the token is destroyed.
  [[nodiscard]] std::shared_ptr<void> subscribe(std::function<void()> listener);

  [[nodiscard]] manager_snapshot snapshot() const;

 private:
  std::shared_ptr<detail::manager_core> _core;
};

}  // namespace sirius::io_exec
