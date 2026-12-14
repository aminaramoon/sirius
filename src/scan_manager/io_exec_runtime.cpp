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

#include "scan_manager/io_exec_runtime.hpp"

#include "log/logging.hpp"

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/host_block_pool.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::scan_manager {

namespace {

[[nodiscard]] std::string_view type_name(cucascade::io::io_context_type type) noexcept
{
  switch (type) {
    case cucascade::io::io_context_type::uring: return "uring";
    case cucascade::io::io_context_type::restful: return "rest";
    case cucascade::io::io_context_type::s3rdma: return "s3rdma";
    case cucascade::io::io_context_type::cufile: return "cufile";
  }
  return "io";
}

[[nodiscard]] std::string label_of(cucascade::io::ioctx const& io_ctx, std::string_view endpoint)
{
  std::string label(type_name(io_ctx.type()));
  if (!endpoint.empty()) {
    label += ':';
    label += endpoint;
  }
  return label;
}

/// The contexts of the execution contract behind an I/O context, as the
/// context itself hands them out: one per physical driver.  A backend with no
/// complete leased path hands out none; it then gets one binding without
/// contexts, which describes itself as managed.
[[nodiscard]] std::vector<io_exec::context_binding> contract_contexts(
  std::shared_ptr<cucascade::io::ioctx> const& io_ctx, std::string_view endpoint)
{
  auto rx          = io_ctx->rx_contexts();
  auto tx          = io_ctx->tx_contexts();
  auto const label = label_of(*io_ctx, endpoint);
  auto const count = std::max(rx.size(), tx.size());
  std::vector<io_exec::context_binding> bindings;
  if (count == 0) {
    bindings.emplace_back().label = label;
    return bindings;
  }
  bindings.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto& binding = bindings.emplace_back();
    if (i < rx.size()) { binding.rx = std::move(rx[i]); }
    if (i < tx.size()) { binding.tx = std::move(tx[i]); }
    binding.label = label + '#' + std::to_string(i);
  }
  return bindings;
}

}  // namespace

// ---- query_io -----------------------------------------------------------------

query_io::query_io(std::shared_ptr<io_exec::query_session> session,
                   std::shared_ptr<io_exec::contract_provider> provider,
                   std::map<int, int> numa_of_gpu)
  : _session(std::move(session)),
    _provider(std::move(provider)),
    _numa_of_gpu(std::move(numa_of_gpu))
{
}

query_io::~query_io() { close(); }

void query_io::add_route(std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
                         io_exec::driver_route driver,
                         route_kind kind)
{
  std::lock_guard lock(_mutex);
  if (!_routers.contains(io_ctx.get()) && !_bounce_routers.contains(io_ctx.get())) {
    _contexts.push_back(io_ctx);
  }
  (kind == route_kind::bounce ? _bounce_routers : _routers)[io_ctx.get()].add(driver);
}

bool query_io::leases(cucascade::io::ioctx const& io_ctx) const noexcept
{
  std::lock_guard lock(_mutex);
  return _routers.contains(&io_ctx);
}

std::optional<query_io::route> query_io::route_for(cucascade::io::ioctx const& io_ctx,
                                                   int gpu,
                                                   route_kind kind)
{
  std::optional<io_exec::driver_route> driver;
  {
    std::lock_guard lock(_mutex);
    auto const& routers = kind == route_kind::bounce ? _bounce_routers : _routers;
    auto const router   = routers.find(&io_ctx);
    if (router == routers.end()) { return std::nullopt; }
    auto const numa = _numa_of_gpu.find(gpu);
    driver          = router->second.next(gpu, numa == _numa_of_gpu.end() ? -1 : numa->second);
  }
  if (!driver) { return std::nullopt; }
  auto const geometry = _session->geometry(driver->transport, gpu);
  if (geometry.blocks == 0) { return std::nullopt; }

  route out;
  out.transport = driver->transport;
  out.storage   = driver->storage;
  out.rx        = _provider->rx_of(driver->transport);
  if (!out.rx) { return std::nullopt; }
  std::lock_guard lock(_mutex);
  // Extents are one block each, and a slot of GPU 0 is not a slot of GPU 1:
  // host blocks of one size share a registry across the query, device slots
  // share one per GPU.
  auto& registry = out.storage == io_exec::storage_kind::device
                     ? _device_registries[{gpu, geometry.block_bytes}]
                     : _registries[geometry.block_bytes];
  // One block holds one extent, so adjacent extents fuse into one physical read.
  if (!registry) { registry = cucascade::io::read_registry::create(geometry.block_bytes); }
  out.registry = registry;
  return out;
}

std::optional<io_exec::transport_id> query_io::metadata_transport(
  cucascade::io::ioctx const& io_ctx)
{
  std::lock_guard lock(_mutex);
  // Footer bytes go into host memory.  A driver that reads into device slots
  // cannot put them there, and belongs to one GPU besides: such a context's
  // metadata goes through its host drivers.
  for (auto const* routers : {&_routers, &_bounce_routers}) {
    auto const router = routers->find(&io_ctx);
    if (router == routers->end()) { continue; }
    auto const driver = router->second.next(-1, -1);
    if (driver && driver->storage != io_exec::storage_kind::device) { return driver->transport; }
  }
  return std::nullopt;
}

void query_io::close() noexcept
{
  if (_session) { _session->close(); }
  // Nothing more is read through this query: its hold on the contexts ends
  // here, not when the last reference to this object happens to go -- a scan
  // input can keep one past the query.  What it leased stays on record, so a
  // late read is still refused instead of quietly taking the managed path.
  std::vector<std::shared_ptr<cucascade::io::ioctx>> contexts;
  std::lock_guard lock(_mutex);
  contexts.swap(_contexts);
}

// ---- io_exec_runtime ----------------------------------------------------------

io_exec_runtime::io_exec_runtime(io_exec::execution_path configured, io_exec::manager_config config)
  : _configured(configured),
    _provider(std::make_shared<io_exec::contract_provider>()),
    _manager(std::make_unique<io_exec::io_exec_manager>(_provider, config)),
    _resolver(contract_contexts)
{
  // The scheduling thread exists only where something can be leased.
  if (_configured == io_exec::execution_path::leased) {
    _readahead = std::make_shared<io_exec::readahead_driver>(*_manager, _provider);
  }
}

io_exec_runtime::~io_exec_runtime() { shutdown(); }

void io_exec_runtime::set_context_resolver(context_resolver resolver)
{
  _resolver = resolver ? std::move(resolver) : context_resolver{contract_contexts};
}

void io_exec_runtime::bind_host_arenas(
  cucascade::memory::memory_reservation_manager& reservations,
  std::function<std::size_t(int numa_node, std::size_t bytes)> reclaim)
{
  for (auto const* space : reservations.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
    auto* resource =
      space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
    if (resource == nullptr) { continue; }
    auto const numa_node = static_cast<int>(space->get_id().device_id);
    // Sirius' HOST tier is its pinned pool, so its blocks are H2D sources
    // without a bounce.  Blocks are checked out without a reservation of
    // their own: a window is charged as the blocks it actually holds.
    auto pool =
      std::make_shared<cucascade::io::host_block_pool>(*resource, nullptr, numa_node, true);
    std::function<std::size_t(std::size_t)> reclaim_node;
    if (reclaim) {
      reclaim_node = [reclaim, numa_node](std::size_t bytes) { return reclaim(numa_node, bytes); };
    }
    _provider->bind_storage(
      {io_exec::storage_kind::host_pinned, numa_node}, std::move(pool), std::move(reclaim_node));
  }
}

std::string io_exec_runtime::endpoint_of(std::string_view path)
{
  auto const scheme = path.find("://");
  if (scheme == std::string_view::npos) { return {}; }
  auto const authority_end = path.find('/', scheme + 3);
  return std::string(path.substr(0, authority_end));
}

query_endpoint io_exec_runtime::endpoint_for(std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
                                             std::string_view endpoint,
                                             io_exec::transport_role role)
{
  std::vector<std::uintptr_t> retired;
  std::uintptr_t backend = 0;
  {
    std::lock_guard lock(_identities_mutex);
    // Contexts that are gone take their bindings with them, so the contexts of
    // the contract behind them are not kept alive by this table.
    for (auto it = _identities.begin(); it != _identities.end();) {
      if (it->first != io_ctx.get() && it->second.context.expired()) {
        retired.push_back(it->second.id);
        it = _identities.erase(it);
      } else {
        ++it;
      }
    }
    auto& identity = _identities[io_ctx.get()];
    if (identity.context.lock() != io_ctx) {
      if (identity.id != 0) { retired.push_back(identity.id); }
      identity = {io_ctx, ++_next_identity, 0};
    }
    backend = identity.id;
  }
  for (auto const id : retired) {
    _provider->unbind_backend(id);
  }

  query_endpoint out;
  out.io_ctx   = io_ctx;
  out.endpoint = std::string(endpoint);
  // Binding is idempotent per key, and keys that are the same driver in the
  // same role share one transport: a second endpoint of a context finds the
  // drivers the first one bound.
  auto bindings = _resolver(io_ctx, endpoint);
  out.drivers.reserve(bindings.size());
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    io_exec::context_key key{backend, out.endpoint, static_cast<std::uint32_t>(i)};
    bindings[i].role = role;
    static_cast<void>(_provider->bind(key, std::move(bindings[i])));
    out.drivers.push_back(std::move(key));
  }
  return out;
}

std::size_t io_exec_runtime::warm_disk_context(std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
                                               std::string_view mount)
{
  if (_configured != io_exec::execution_path::leased || !io_ctx) { return 0; }
  auto const endpoint = endpoint_for(io_ctx, mount, io_exec::transport_role::disk);
  std::size_t leased  = 0;
  std::size_t units   = 0;
  for (auto const& key : endpoint.drivers) {
    // No session stands behind a DISK transport, so what it offers is read
    // off the transport itself.
    auto const settled = _manager->warm_transport(key);
    if (settled.transport.leased_tx || settled.transport.leased_rx) {
      ++leased;
      units += settled.usable_units;
    }
  }
  if (leased != 0) {
    SIRIUS_LOG_INFO(
      "[io_exec] DISK context {}: {} driver(s), {} unit(s) usable, spill and restore "
      "protected",
      label_of(*io_ctx, mount),
      leased,
      units);
  } else {
    SIRIUS_LOG_INFO(
      "[io_exec] DISK context {} offers no leased path; spill and restore keep the "
      "DISK space's own staging",
      label_of(*io_ctx, mount));
  }
  return leased;
}

std::shared_ptr<query_io> io_exec_runtime::open_query(std::uint64_t query,
                                                      std::span<io_exec::gpu_demand const> gpus,
                                                      std::span<query_endpoint const> endpoints,
                                                      io_exec::cache_policy policy,
                                                      bool speculation,
                                                      std::size_t lookahead_windows)
{
  if (_configured != io_exec::execution_path::leased) { return nullptr; }
  if (policy == io_exec::cache_policy::lru) {
    // A leased read goes from the transport into the query's own window and
    // on to the device: it neither consults nor fills the pinned cache.  Under
    // `lru` the cache is what serves reuse across queries, so those reads stay
    // on the path that goes through it.
    if (!_policy_notice_logged.exchange(true)) {
      SIRIUS_LOG_WARN(
        "[io_exec] scan_manager.io_execution is 'leased', but scan_manager.cache.eviction is "
        "'lru': reads keep the managed path, which is the one that reuses the pinned cache. Use "
        "cache.eviction: idle (or cache.mode: none) for leased reads.");
    }
    return nullptr;
  }

  // What each context offers, one transport per driver.  The same driver can
  // stand behind several endpoints of a context; it is one transport.
  struct driver {
    std::shared_ptr<cucascade::io::ioctx> io_ctx;
    io_exec::context_key key;
    io_exec::transport_descriptor transport;
  };
  std::vector<driver> leasable;
  std::string managed_backends;
  for (auto const& endpoint : endpoints) {
    bool any = false;
    for (auto const& key : endpoint.drivers) {
      auto transport = _provider->describe(key);
      if (!transport.leased_rx) { continue; }
      any              = true;
      bool const known = std::ranges::any_of(leasable, [&](driver const& d) {
        return d.transport.id == transport.id && d.io_ctx == endpoint.io_ctx;
      });
      if (!known) { leasable.push_back({endpoint.io_ctx, key, std::move(transport)}); }
    }
    if (!any && endpoint.io_ctx) {
      if (!managed_backends.empty()) { managed_backends += ", "; }
      managed_backends += label_of(*endpoint.io_ctx, endpoint.endpoint);
    }
  }
  if (leasable.empty()) {
    // Back windows only when some backend of the query can use them: reserving
    // pinned memory for a query whose every read stays managed would only take
    // it away from the path that query is on.
    if (!_managed_notice_logged.exchange(true)) {
      SIRIUS_LOG_WARN(
        "[io_exec] scan_manager.io_execution is 'leased', but no I/O backend of this query offers "
        "a leased read path ({}); its reads take the managed path.",
        managed_backends.empty() ? "no backend" : managed_backends);
    }
    return nullptr;
  }

  io_exec::admission_request request;
  request.query = query;
  request.gpus.assign(gpus.begin(), gpus.end());
  request.policy      = policy;
  request.speculation = speculation;
  // Read-ahead stages into the query's own blocks only under `prefetch`;
  // elsewhere there is nothing of the query's to stage into.
  if (speculation && policy == io_exec::cache_policy::prefetch) {
    request.lookahead_windows = lookahead_windows;
  }
  auto session      = _manager->open_session(request);
  auto const report = session->admission();
  if (!report.admitted) {
    SIRIUS_LOG_WARN(
      "[io_exec] query {} was not admitted on the leased path ({}); its reads take "
      "the managed path.",
      query,
      report.refusal);
    session->close();
    return nullptr;
  }
  for (auto const& step : report.steps) {
    SIRIUS_LOG_INFO("[io_exec] query {} admission: {}", query, step);
  }

  std::map<int, int> numa_of_gpu;
  for (auto const& gpu : gpus) {
    numa_of_gpu[gpu.gpu] = gpu.numa_node;
  }
  auto io = std::make_shared<query_io>(session, _provider, numa_of_gpu);

  // A context whose drivers read straight into device memory (cuFile) also
  // hands out the host drivers a file those cannot reach is read through.
  // They are that context's bounce, never a route of their own: leasing them
  // alone would move every read of the context from its direct path to host
  // staging.
  std::unordered_set<cucascade::io::ioctx const*> device_contexts;
  for (auto const& d : leasable) {
    if (d.transport.storage == io_exec::storage_kind::device) {
      device_contexts.insert(d.io_ctx.get());
    }
  }
  auto const kind_of = [&](driver const& d) {
    return device_contexts.contains(d.io_ctx.get()) &&
               d.transport.storage != io_exec::storage_kind::device
             ? query_io::route_kind::bounce
             : query_io::route_kind::primary;
  };
  auto const route_of = [](driver const& d) {
    return io_exec::driver_route{
      d.transport.id, d.transport.device, d.transport.numa_node, d.transport.storage};
  };

  // Each context's drivers as its tasks would choose among them, to ask each
  // driver for the workers that will really read through it.
  using router_map = std::unordered_map<cucascade::io::ioctx const*, io_exec::driver_router>;
  router_map routers;
  router_map bounce_routers;
  for (auto const& d : leasable) {
    (kind_of(d) == query_io::route_kind::bounce ? bounce_routers : routers)[d.io_ctx.get()].add(
      route_of(d));
  }
  std::size_t routes = 0;
  std::unordered_set<cucascade::io::ioctx const*> leased_contexts;
  auto const lease = [&](driver const& d, query_io::route_kind kind) {
    auto const& router =
      (kind == query_io::route_kind::bounce ? bounce_routers : routers)[d.io_ctx.get()];
    auto const route    = route_of(d);
    std::size_t workers = 0;
    for (auto const& gpu : gpus) {
      workers += io_exec::workers_through(router, route, gpu.gpu, gpu.numa_node, gpu.workers);
    }
    // A driver no task of this query would pick is left as it is.
    if (workers == 0) { return; }
    auto const settled = session->warm_endpoint(d.key, workers);
    if (settled.path == io_exec::execution_path::leased) {
      io->add_route(d.io_ctx, route, kind);
      if (kind == query_io::route_kind::primary) {
        leased_contexts.insert(d.io_ctx.get());
        ++routes;
      }
      SIRIUS_LOG_DEBUG(
        "[io_exec] query {} driver {} (gpu {}, numa {}{}): leased, {} unit(s) "
        "guaranteed of {} usable",
        query,
        settled.transport.label,
        route.device,
        route.numa_node,
        kind == query_io::route_kind::bounce ? ", host bounce" : "",
        settled.guaranteed_units,
        settled.usable_units);
    } else {
      SIRIUS_LOG_INFO("[io_exec] query {} driver {} stays on the managed path: {}",
                      query,
                      settled.transport.label,
                      settled.reason);
    }
  };
  for (auto const& d : leasable) {
    if (kind_of(d) == query_io::route_kind::primary) { lease(d, query_io::route_kind::primary); }
  }
  // The bounce only of a context whose direct drivers were leased: without
  // them the context's reads keep the managed path, direct path included.
  for (auto const& d : leasable) {
    if (kind_of(d) != query_io::route_kind::bounce) { continue; }
    if (leased_contexts.contains(d.io_ctx.get())) {
      lease(d, query_io::route_kind::bounce);
    } else {
      SIRIUS_LOG_INFO(
        "[io_exec] query {} driver {} stays on the managed path: no direct driver of its "
        "context could be leased",
        query,
        d.transport.label);
    }
  }
  if (routes == 0) {
    SIRIUS_LOG_WARN(
      "[io_exec] query {}: no driver could be leased; its reads take the managed "
      "path.",
      query);
    io->close();
    return nullptr;
  }
  return io;
}

std::shared_ptr<cucascade::io::copy_engine> io_exec_runtime::copy_engine()
{
  std::lock_guard lock(_copy_engine_mutex);
  if (!_copy_engine) { _copy_engine = cucascade::io::make_cuda_copy_engine(); }
  return _copy_engine;
}

void io_exec_runtime::shutdown() noexcept
{
  // Read-ahead first: nothing borrows from a manager that is closing.
  if (_readahead) { _readahead->stop(); }
  if (_manager) { _manager->shutdown(); }
}

}  // namespace sirius::scan_manager
