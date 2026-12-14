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

// Host-only tests of Sirius' admission over cuCascade's execution contract:
// the adapter, split reads and read-ahead scheduling, against cuCascade's own
// fake backend (the real ledger, planner and request state, no transport).
// Nothing here needs a GPU.  Every wait is bounded.

#include "catch.hpp"
#include "io_exec/contract_provider.hpp"
#include "io_exec/fake_device_context.hpp"
#include "io_exec/manager.hpp"
#include "io_exec/readahead_driver.hpp"
#include "io_exec/readahead_scheduler.hpp"
#include "io_exec/split_io.hpp"
#include "io_exec/split_route.hpp"

#include <cucascade/io/execution/testing/fake_backend.hpp>
#include <cucascade/io/execution/testing/fake_storage.hpp>
#include <cucascade/io/io_execution.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

using namespace sirius::io_exec;
using namespace std::chrono_literals;
namespace cio = cucascade::io;
using cio::testing::fake_backend;
using cio::testing::fake_backend_config;
using cio::testing::fake_byte;
using cio::testing::fake_storage_pool;
using cio::testing::gated_copy_engine;

namespace {

constexpr std::size_t k_block = 64 * 1024;
constexpr auto k_bound        = 10s;
constexpr storage_domain numa0{storage_kind::host_pinned, 0};

template <class Pred>
[[nodiscard]] bool eventually(Pred&& pred)
{
  auto const deadline = std::chrono::steady_clock::now() + k_bound;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

[[nodiscard]] context_key key(std::string endpoint)
{
  return {.backend = 1, .endpoint = std::move(endpoint)};
}

/// A buffer that owns itself, for requests that need plain storage.
[[nodiscard]] cio::owned_span heap_span(std::size_t bytes)
{
  auto buffer = std::make_shared<std::vector<std::uint8_t>>(bytes);
  return cio::owned_span{buffer->data(), bytes, buffer, {cio::storage_kind::host_pageable, -1, -1}};
}

/// Relabels the blocks of a pool, to model an arena that cannot pin or that
/// sits on another node than the one it was bound for.
class relabelled_pool final : public cio::storage_pool {
 public:
  relabelled_pool(std::shared_ptr<cio::storage_pool> inner, cio::storage_placement placement)
    : _inner(std::move(inner)), _placement(placement)
  {
  }
  [[nodiscard]] std::size_t block_bytes() const noexcept override { return _inner->block_bytes(); }
  [[nodiscard]] std::vector<cio::owned_span> checkout(std::size_t blocks) override
  {
    auto spans = _inner->checkout(blocks);
    for (auto& span : spans) {
      span.placement = _placement;
    }
    return spans;
  }
  [[nodiscard]] std::size_t outstanding_blocks() const noexcept override
  {
    return _inner->outstanding_blocks();
  }
  [[nodiscard]] cio::capacity_notifier& storage_returned() noexcept override
  {
    return _inner->storage_returned();
  }

 private:
  std::shared_ptr<cio::storage_pool> _inner;
  cio::storage_placement _placement;
};

struct rig {
  std::shared_ptr<fake_backend> backend;
  std::shared_ptr<fake_storage_pool> pool;
  std::shared_ptr<contract_provider> provider{std::make_shared<contract_provider>()};
  std::optional<io_exec_manager> manager;
  std::shared_ptr<cio::read_registry> registry{cio::read_registry::create(k_block)};
  transport_id id{};

  /// @p metadata_pool: units the adapter sets aside for metadata on a driver
  /// that came with fewer; 0 leaves the driver's pool as it is.
  explicit rig(fake_backend_config config = {},
               std::size_t pool_blocks    = 64,
               std::size_t metadata_pool  = 1)
  {
    config.fixed_driver = true;
    if (config.object_size == std::numeric_limits<std::size_t>::max()) {
      config.object_size = 4 << 20;
    }
    backend = fake_backend::create(config);
    pool    = std::make_shared<fake_storage_pool>(pool_blocks, k_block, 0);
    id      = provider->bind(
      key("s3"), {.rx = backend->rx_shared(), .label = "fake", .control_units = metadata_pool});
    provider->bind_storage(numa0, pool);
    manager.emplace(provider);
  }

  [[nodiscard]] std::shared_ptr<query_session> open(std::uint64_t query,
                                                    std::size_t workers,
                                                    std::size_t window_blocks = 4,
                                                    std::size_t lookahead     = 0)
  {
    admission_request request;
    request.query             = query;
    request.gpus              = {{.gpu = 0, .numa_node = 0, .workers = workers}};
    request.window_bytes      = window_blocks * k_block;
    request.lookahead_windows = lookahead;
    request.policy            = lookahead != 0 ? cache_policy::prefetch : cache_policy::lru;
    auto session              = manager->open_session(request);
    REQUIRE(session->admission().admitted);
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
    return session;
  }

  [[nodiscard]] split_source source(std::string object = "object") const
  {
    split_source s;
    s.transport   = id;
    s.rx          = backend->rx_shared();
    s.registry    = registry;
    s.object      = {std::move(object), 1};
    s.object_size = 4 << 20;
    return s;
  }

  [[nodiscard]] std::size_t in_use(traffic_class c) const
  {
    for (auto const& t : manager->snapshot().transports) {
      if (t.transport.id == id) { return t.in_use[index_of(c)]; }
    }
    return 0;
  }

  /// Unleased reads of @p count separate megabytes, as a managed query queues them.
  [[nodiscard]] std::vector<std::shared_ptr<cio::rx_operation>> legacy_backlog(std::size_t count)
  {
    std::vector<std::shared_ptr<cio::rx_operation>> out;
    for (std::size_t i = 0; i < count; ++i) {
      cio::rx_request request;
      request.extents.push_back(
        {cio::range{(2 << 20) + i * k_block, k_block}, heap_span(k_block), i});
      out.push_back(backend->rx().submit_unleased(std::move(request)));
    }
    return out;
  }
};

[[nodiscard]] bool holds_object_bytes(std::vector<std::uint8_t> const& bytes, std::size_t offset)
{
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] != fake_byte(0, offset + i)) { return false; }
  }
  return true;
}

}  // namespace

TEST_CASE("the two vocabularies are mapped by meaning, value by value", "[io_exec][cpu]")
{
  CHECK(to_sirius(cio::execution_backend::fake) == transport_backend::fake);
  CHECK(to_sirius(cio::execution_backend::uring) == transport_backend::uring);
  CHECK(to_sirius(cio::execution_backend::rest) == transport_backend::rest);
  CHECK(to_sirius(cio::execution_backend::cufile) == transport_backend::cufile);
  CHECK(to_sirius(cio::execution_backend::s3rdma) == transport_backend::s3rdma);

  CHECK(to_contract(traffic_class::metadata) == cio::traffic_class::metadata);
  CHECK(to_contract(traffic_class::demand) == cio::traffic_class::demand);
  CHECK(to_contract(traffic_class::speculative) == cio::traffic_class::speculative);
  CHECK(to_contract(traffic_class::spill) == cio::traffic_class::spill);
  CHECK(to_contract(traffic_class::restore) == cio::traffic_class::restore);

  // Placement is the actual node or device, and the actual memory kind.
  CHECK(to_sirius({cio::storage_kind::host_pinned, 3, -1}) ==
        storage_domain{storage_kind::host_pinned, 3});
  CHECK(to_sirius({cio::storage_kind::host_pageable, 3, -1}) ==
        storage_domain{storage_kind::host_pageable, 3});
  CHECK(to_sirius({cio::storage_kind::device, 0, 2}) == storage_domain{storage_kind::device, 2});
  CHECK_FALSE(backs_window(to_sirius({cio::storage_kind::host_pageable, 0, -1}).kind));
  CHECK(to_contract(storage_domain{storage_kind::device, 2}) ==
        cio::storage_placement{cio::storage_kind::device, -1, 2});
  CHECK(to_contract(storage_domain{storage_kind::host_pinned, 1}) ==
        cio::storage_placement{cio::storage_kind::host_pinned, 1, -1});
}

TEST_CASE("capability and capacity come from the live context", "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 2});
  auto const d = r.provider->describe(key("s3"));
  CHECK(d.id == r.id);
  CHECK(d.backend == transport_backend::fake);
  CHECK(d.leased_rx);
  CHECK_FALSE(d.leased_tx);
  CHECK(d.storage == storage_kind::host_pinned);
  CHECK(d.independent_speculative_driver);

  auto session = r.open(1, 2);
  // Four general units; one stays reachable for unleased traffic, three are
  // kept for leases.  The control pool is the metadata capacity.
  CHECK(r.backend->ledger()->counts().protected_units == 3);
  auto const usage = r.manager->snapshot().transports.front();
  CHECK(usage.capacity == 5);
  CHECK(usage.floor[index_of(traffic_class::metadata)] == 2);
  CHECK(session->warm_endpoint(key("s3")).guaranteed_units == 2);

  // A key that resolves to the same driver shares the ledger.
  auto const again =
    r.provider->bind(key("s3-other-prefix"), {.rx = r.backend->rx_shared(), .label = "fake"});
  CHECK(again == r.id);

  // A key nothing was bound for has no leased path: its backend stays managed.
  auto const unbound = session->warm_endpoint(key("elsewhere"));
  CHECK(unbound.path == execution_path::managed);
  CHECK(unbound.reason == "backend offers no leased read path");
}

TEST_CASE("what a driver keeps for leases goes back to unleased traffic when the leases end",
          "[io_exec][cpu]")
{
  rig r({.units = 8, .control_units = 0});
  auto const before = r.backend->ledger()->counts();
  REQUIRE(before.control_units == 0);
  REQUIRE(before.protected_units == 0);

  auto first  = r.open(1, 2);
  auto second = r.open(2, 2);
  // Both queries are on the driver: a metadata pool, and general units kept
  // for their leases -- all but the one that stays reachable for unleased work.
  auto leased = r.backend->ledger()->counts();
  CHECK(leased.control_units == 1);
  CHECK(leased.protected_units == 6);
  CHECK(first->warm_endpoint(key("s3")).guaranteed_units == 2);
  CHECK(second->warm_endpoint(key("s3")).guaranteed_units == 2);

  SECTION("one query leaves: the other keeps its protection")
  {
    first->close();
    auto const counts = r.backend->ledger()->counts();
    CHECK(counts.control_units == 1);
    CHECK(counts.protected_units >= 2);
    CHECK(second->try_acquire(r.id, 0));
  }

  SECTION("the last query leaves: nothing is kept from unleased traffic")
  {
    first->close();
    second->close();
    auto const counts = r.backend->ledger()->counts();
    CHECK(counts.control_units == 0);
    CHECK(counts.protected_units == 0);
    CHECK(counts.reserved_units == 0);

    // Unleased work can use every unit again.
    r.backend->hold_traffic(cio::traffic_class::legacy, true);
    auto backlog = r.legacy_backlog(8);
    REQUIRE(eventually([&] { return r.backend->in_flight() == 8; }));
    r.backend->hold_traffic(cio::traffic_class::legacy, false);
    for (auto const& op : backlog) {
      REQUIRE(eventually([&] { return op->ready(); }));
    }

    // And a later query is admitted on the same driver as if it were the first.
    auto third = r.open(3, 2);
    CHECK(r.backend->ledger()->counts().control_units == 1);
    CHECK(third->try_acquire(r.id, 0));
  }

  SECTION("shutting the manager down gives everything back as well")
  {
    r.manager->shutdown();
    auto const counts = r.backend->ledger()->counts();
    CHECK(counts.control_units == 0);
    CHECK(counts.protected_units == 0);
  }
}

TEST_CASE("a demand read widens over the units of one lease", "[io_exec][cpu]")
{
  // 16 units; the fake aims at one megabyte per operation, so a four-block
  // window is four operations wide.
  rig r({.units = 16, .target_op_bytes = k_block});
  auto session = r.open(1, 2);
  // Asked for: metadata, and four units for each of the two workers.
  CHECK(r.backend->ledger()->counts().protected_units >= 8);

  auto grant = session->acquire(r.id, 0);
  REQUIRE(grant.units() == 1);
  CHECK(grant.try_widen(3) == 3);
  CHECK(grant.units() == 4);
  // One lease holds all four: that is what a read is cut into operations from.
  auto const lease = r.provider->lease_of(grant.execution());
  REQUIRE(lease.valid());
  CHECK(r.backend->ledger()->counts().reserved_units == 4);

  r.backend->hold_completions(true);
  cio::read_handle handle(
    r.registry, {"wide", 1}, std::vector<cio::range>{{0, 4 * k_block}}, 4 << 20);
  REQUIRE(handle.promote() == 4);
  auto const op =
    handle.start(r.backend->rx(), lease, contract_provider::to_backed_window(grant.storage()));
  REQUIRE(op);
  // Four operations in flight at once, on the lease's own units.
  REQUIRE(eventually([&] { return r.backend->in_flight() == 4; }));
  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return op->ready(); }));
  CHECK(op->result().ok());

  // The other worker's guaranteed unit was never part of the surplus.
  CHECK(session->try_acquire(r.id, 0));
  grant.release_execution();
  CHECK(r.backend->ledger()->counts().reserved_units == 0);
}

TEST_CASE("a retired backend takes its binding with it", "[io_exec][cpu]")
{
  auto provider = std::make_shared<contract_provider>();
  auto first    = fake_backend::create({.units = 4, .fixed_driver = true});
  auto second   = fake_backend::create({.units = 4, .fixed_driver = true});

  context_key const a{.backend = 7, .endpoint = "s3://a"};
  context_key const b{.backend = 7, .endpoint = "s3://b"};
  context_key const other{.backend = 8, .endpoint = "s3://a"};
  auto const id = provider->bind(a, {.rx = first->rx_shared(), .label = "first"});
  // The same driver in the same role is one transport, whatever the key.
  CHECK(provider->bind(b, {.rx = first->rx_shared(), .label = "first"}) == id);
  CHECK(provider->bind(other, {.rx = first->rx_shared(), .label = "first"}) == id);
  REQUIRE(provider->describe(a).leased_rx);

  SECTION("the transport lives while another backend still resolves to it")
  {
    provider->unbind_backend(7);
    CHECK_FALSE(provider->describe(a).leased_rx);
    CHECK_FALSE(provider->describe(b).leased_rx);
    CHECK(provider->describe(other).leased_rx);
    CHECK(provider->rx_of(id) == first->rx_shared());
    // A reservation taken before still holds, and returns, its own unit.
    auto token = provider->try_reserve(id, traffic_class::demand, 1);
    REQUIRE(token);
    CHECK(first->ledger()->counts().reserved_units == 1);
  }

  SECTION("the last key gone, the contexts are let go and the key can be bound anew")
  {
    auto token = provider->try_reserve(id, traffic_class::demand, 1);
    REQUIRE(token);
    provider->unbind_backend(7);
    provider->unbind_backend(8);
    CHECK(provider->rx_of(id) == nullptr);
    CHECK_FALSE(provider->describe(a).leased_rx);
    // Nothing new is granted on a transport that is gone; what was held is
    // still a valid lease until it is dropped.
    CHECK_FALSE(provider->try_reserve(id, traffic_class::demand, 1));
    CHECK(provider->lease_of(token).valid());
    token.reset();
    CHECK(first->ledger()->counts().reserved_units == 0);

    // Describing a key nothing is bound for settles it as unbound: a later
    // binding does not replace that, the first one stands...
    CHECK(provider->bind(a, {.rx = second->rx_shared(), .label = "second"}) != id);
    CHECK_FALSE(provider->describe(a).leased_rx);
    // ...until the backend is forgotten.  A different context under the same
    // identity then gets its own binding, not the one that was there before.
    provider->unbind_backend(7);
    auto const again = provider->bind(a, {.rx = second->rx_shared(), .label = "second"});
    CHECK(again != id);
    CHECK(provider->rx_of(again) == second->rx_shared());
    CHECK(provider->describe(a).label == "second");
  }
}

TEST_CASE("a context its owner drives never runs read-ahead", "[io_exec][cpu]")
{
  auto backend  = fake_backend::create({.units = 6, .control_units = 1, .fixed_driver = false});
  auto provider = std::make_shared<contract_provider>();
  auto const id = provider->bind(key("ring"), {.rx = backend->rx_shared(), .label = "ring"});
  provider->bind_storage(numa0, std::make_shared<fake_storage_pool>(32, k_block, 0));
  io_exec_manager manager(provider);
  admission_request request;
  request.query        = 1;
  request.gpus         = {{.gpu = 0, .numa_node = 0, .workers = 1}};
  request.window_bytes = 4 * k_block;
  auto session         = manager.open_session(request);
  REQUIRE(session->warm_endpoint(key("ring")).path == execution_path::leased);

  CHECK_FALSE(provider->describe(key("ring")).independent_speculative_driver);
  CHECK_FALSE(session->borrow(id, 0));
  CHECK(session->try_acquire(id, 0));
}

TEST_CASE("pageable blocks and foreign nodes are accounted as what they are", "[io_exec][cpu]")
{
  auto backend = fake_backend::create({.units = 6, .control_units = 1, .fixed_driver = true});
  auto inner   = std::make_shared<fake_storage_pool>(32, k_block, 0);
  admission_request request;
  request.query        = 1;
  request.gpus         = {{.gpu = 0, .numa_node = 0, .workers = 2}};
  request.window_bytes = 4 * k_block;

  SECTION("a pool that hands out pageable memory backs no window")
  {
    auto provider = std::make_shared<contract_provider>();
    provider->bind(key("s3"), {.rx = backend->rx_shared(), .label = "fake"});
    provider->bind_storage(
      numa0,
      std::make_shared<relabelled_pool>(
        inner, cio::storage_placement{cio::storage_kind::host_pageable, 0, -1}));
    io_exec_manager manager(provider);
    auto session = manager.open_session(request);
    CHECK_FALSE(session->admission().admitted);
    CHECK(inner->outstanding_blocks() == 0);  // every block went back
    CHECK(manager.snapshot().storage.empty());
    CHECK(session->warm_endpoint(key("s3")).path == execution_path::managed);
  }
  SECTION("blocks from another node are charged to that node")
  {
    auto provider = std::make_shared<contract_provider>();
    provider->bind(key("s3"), {.rx = backend->rx_shared(), .label = "fake"});
    provider->bind_storage(numa0,
                           std::make_shared<relabelled_pool>(
                             inner, cio::storage_placement{cio::storage_kind::host_pinned, 1, -1}));
    io_exec_manager manager(provider);
    auto session      = manager.open_session(request);
    auto const report = session->admission();
    REQUIRE(report.admitted);
    CHECK(report.domains[0].domain == numa0);
    CHECK(report.domains[0].foreign_blocks == 8);
    auto const storage = manager.snapshot().storage;
    REQUIRE(storage.size() == 1);
    CHECK(storage[0].domain == storage_domain{storage_kind::host_pinned, 1});
    CHECK(storage[0].blocks == 8);
    session->close();
    CHECK(inner->outstanding_blocks() == 0);
  }
}

TEST_CASE("a demand read starts while read-ahead holds its unit and unleased work is backed up",
          "[io_exec][cpu]")
{
  // Four general units: one reachable for unleased traffic, three for leases.
  rig r({.units = 5, .control_units = 1});
  auto session = r.open(1, 2, 4, 1);
  r.backend->hold_completions(true);

  // Read-ahead takes the one unit no guarantee covers and keeps it busy.
  auto ahead = session->borrow(r.id, 0);
  REQUIRE(ahead);
  split_handle speculative(r.source("ahead"), {{0, 4 * k_block}}, true);
  auto const ahead_op = speculative.start_speculative(ahead, *r.provider);
  REQUIRE(ahead_op);
  // A managed query floods the driver.
  auto backlog = r.legacy_backlog(16);
  REQUIRE(eventually([&] { return r.backend->in_flight() == 2; }));
  CHECK(r.backend->queued() >= 15);
  CHECK_FALSE(session->borrow(r.id, 0));  // nothing spare is left

  // Both guaranteed demand reads are admitted at once and start at once.
  auto d1 = session->try_acquire(r.id, 0);
  auto d2 = session->try_acquire(r.id, 0);
  REQUIRE((d1 && d2));
  split_handle first(r.source("demand-1"), {{0, 4 * k_block}}, false);
  cio::read_handle h1(r.registry, {"demand-1", 1}, first.ranges(), 4 << 20);
  cio::read_handle h2(r.registry, {"demand-2", 1}, first.ranges(), 4 << 20);
  REQUIRE(h1.promote() == 4);
  REQUIRE(h2.promote() == 4);
  auto const op1 = h1.start(r.backend->rx(),
                            r.provider->lease_of(d1.execution()),
                            contract_provider::to_backed_window(d1.storage()));
  auto const op2 = h2.start(r.backend->rx(),
                            r.provider->lease_of(d2.execution()),
                            contract_provider::to_backed_window(d2.storage()));
  REQUIRE((op1 && op2));
  REQUIRE(eventually([&] { return r.backend->in_flight() == 4; }));

  std::size_t leased_demand = 0;
  for (auto const& op : r.backend->issued()) {
    if (op.traffic == cio::traffic_class::demand) {
      CHECK(op.leased);
      CHECK(op.unit == cio::unit_source::lease);
      ++leased_demand;
    }
  }
  CHECK(leased_demand == 2);
  CHECK(r.backend->queued() >= 15);  // the backlog is still waiting behind them

  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return op1->ready() && op2->ready() && ahead_op->ready(); }));
  CHECK(op1->result().ok());
  for (auto const& op : backlog) {
    REQUIRE(eventually([&] { return op->ready(); }));
  }
}

TEST_CASE("an ordinary host footer read runs on metadata capacity while scans are saturated",
          "[io_exec][cpu]")
{
  SECTION("on the control pool of the driver")
  {
    rig r({.units = 4, .control_units = 1});
    auto session = r.open(1, 2);
    // Demand and unleased work never finish in this test; metadata does.
    r.backend->hold_traffic(cio::traffic_class::demand, true);
    r.backend->hold_traffic(cio::traffic_class::legacy, true);

    auto d1 = session->try_acquire(r.id, 0);
    auto d2 = session->try_acquire(r.id, 0);
    REQUIRE((d1 && d2));
    cio::read_handle h1(r.registry, {"a", 1}, std::vector<cio::range>{{0, 4 * k_block}}, 4 << 20);
    cio::read_handle h2(r.registry, {"b", 1}, std::vector<cio::range>{{0, 4 * k_block}}, 4 << 20);
    REQUIRE((h1.promote() == 4 && h2.promote() == 4));
    auto const op1 = h1.start(r.backend->rx(),
                              r.provider->lease_of(d1.execution()),
                              contract_provider::to_backed_window(d1.storage()));
    auto const op2 = h2.start(r.backend->rx(),
                              r.provider->lease_of(d2.execution()),
                              contract_provider::to_backed_window(d2.storage()));
    auto backlog   = r.legacy_backlog(8);
    REQUIRE(eventually([&] { return r.backend->in_flight() == 3; }));
    CHECK_FALSE(session->try_acquire(r.id, 0));

    // The footer: 100 bytes at the end of the object, into the caller's buffer.
    auto const footer_at = (4 << 20) - 100;
    auto buffer          = heap_span(100);
    auto footer =
      read_metadata(*r.manager, *r.provider, r.id, {.file = {footer_at, 100}, .storage = buffer});
    REQUIRE(footer.staged.ok());
    REQUIRE(footer.grant);
    CHECK(footer.grant.metadata() == metadata_kind::host_read);
    CHECK(footer.grant.result_bytes() == 100);
    CHECK(r.manager->snapshot().metadata_buffer_bytes == 100);
    for (std::size_t i = 0; i < 100; ++i) {
      REQUIRE(buffer.data[i] == fake_byte(0, footer_at + i));
    }
    bool on_control_pool = false;
    for (auto const& op : r.backend->issued()) {
      if (op.traffic == cio::traffic_class::metadata) {
        on_control_pool = op.unit == cio::unit_source::control;
      }
    }
    CHECK(on_control_pool);
    // The footer is still held -- it is being parsed -- and delays no other
    // metadata read: the one control unit went back when the read landed.
    auto trailer_buffer = heap_span(4);
    auto trailer        = read_metadata(
      *r.manager, *r.provider, r.id, {.file = {(4 << 20) - 4, 4}, .storage = trailer_buffer});
    REQUIRE(trailer.staged.ok());
    CHECK(trailer_buffer.data[0] == fake_byte(0, (4 << 20) - 4));
    CHECK(r.manager->snapshot().metadata_buffer_bytes == 104);
    trailer.grant.release();
    // A control request has the same protection, without a buffer.
    CHECK(r.manager->try_acquire_metadata(r.id, metadata_kind::control));
    footer.grant.release();
    CHECK(r.manager->snapshot().metadata_buffer_bytes == 0);
    CHECK(r.manager->try_acquire_metadata(r.id, metadata_kind::control));

    r.backend->hold_traffic(cio::traffic_class::demand, false);
    r.backend->hold_traffic(cio::traffic_class::legacy, false);
    REQUIRE(eventually([&] { return op1->ready() && op2->ready(); }));
    for (auto const& op : backlog) {
      REQUIRE(eventually([&] { return op->ready(); }));
    }
  }
  SECTION("on a pool the adapter sets aside on a driver that came without one")
  {
    rig r({.units = 4, .control_units = 0});
    REQUIRE(r.backend->ledger()->counts().control_units == 0);
    auto session = r.open(1, 2);
    // One of the four units became the metadata pool; of the three general
    // ones, one stays reachable for unleased work and two are the query's.
    CHECK(r.backend->ledger()->counts().control_units == 1);
    CHECK(r.backend->ledger()->counts().protected_units == 2);
    CHECK(session->warm_endpoint(key("s3")).guaranteed_units == 2);
    r.backend->hold_traffic(cio::traffic_class::demand, true);
    r.backend->hold_traffic(cio::traffic_class::legacy, true);
    auto d1      = session->try_acquire(r.id, 0);
    auto d2      = session->try_acquire(r.id, 0);
    auto backlog = r.legacy_backlog(8);
    REQUIRE((d1 && d2));
    CHECK_FALSE(session->borrow(r.id, 0));

    auto buffer = heap_span(4096);
    auto footer =
      read_metadata(*r.manager, *r.provider, r.id, {.file = {0, 4096}, .storage = buffer});
    REQUIRE(footer.staged.ok());
    CHECK(buffer.data[17] == fake_byte(0, 17));
    // A ticket for the shared pool, not a general unit taken out of the scans' reach.
    bool on_control_pool = false;
    for (auto const& op : r.backend->issued()) {
      if (op.traffic == cio::traffic_class::metadata) {
        on_control_pool = op.unit == cio::unit_source::control;
      }
    }
    CHECK(on_control_pool);
    CHECK(r.backend->ledger()->counts().reserved_units == 2);

    r.backend->hold_traffic(cio::traffic_class::demand, false);
    r.backend->hold_traffic(cio::traffic_class::legacy, false);
    for (auto const& op : backlog) {
      REQUIRE(eventually([&] { return op->ready(); }));
    }
  }
  SECTION("on a unit set aside where the driver has no control pool")
  {
    // The adapter is told to leave the driver's (empty) pool alone.
    rig r({.units = 4, .control_units = 0}, 64, 0);
    auto session = r.open(1, 2);
    CHECK(r.backend->ledger()->counts().control_units == 0);
    // Four general units, one reachable for unleased work: three protected,
    // one of them metadata's, two guaranteed to the query.
    CHECK(session->warm_endpoint(key("s3")).guaranteed_units == 2);
    r.backend->hold_traffic(cio::traffic_class::legacy, true);
    auto d1      = session->try_acquire(r.id, 0);
    auto d2      = session->try_acquire(r.id, 0);
    auto backlog = r.legacy_backlog(8);
    REQUIRE((d1 && d2));
    CHECK_FALSE(session->borrow(r.id, 0));

    auto buffer = heap_span(4096);
    auto footer =
      read_metadata(*r.manager, *r.provider, r.id, {.file = {0, 4096}, .storage = buffer});
    REQUIRE(footer.staged.ok());
    CHECK(buffer.data[17] == fake_byte(0, 17));

    r.backend->hold_traffic(cio::traffic_class::legacy, false);
    for (auto const& op : backlog) {
      REQUIRE(eventually([&] { return op->ready(); }));
    }
  }
}

TEST_CASE("a split larger than its window is read window by window from one backed window",
          "[io_exec][cpu]")
{
  // An 8-block window and a target that covers it: one physical read a window.
  rig r({.units = 4, .control_units = 1, .target_op_bytes = 8 * k_block}, 8);
  auto session = r.open(1, 1, 8);
  REQUIRE(r.pool->outstanding_blocks() == 8);
  // HOST pressure after admission: the allocator refuses everything from now on.
  r.pool->refuse_checkouts(true);

  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  std::vector<std::uint8_t> out(24 * k_block);
  std::vector<cio::range> const ranges{{k_block, 24 * k_block}};
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
  auto const stats = reader.read(
    r.source(),
    {.ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host});

  CHECK(stats.windows == 3);
  CHECK(stats.copied_bytes == 24 * k_block);
  CHECK(holds_object_bytes(out, k_block));
  // Eight contiguous blocks fuse into one physical read: three in all.
  auto const issued = r.backend->issued();
  REQUIRE(issued.size() == 3);
  for (auto const& op : issued) {
    CHECK(op.file.size == 8 * k_block);
    CHECK(op.spans == 8);
    CHECK(op.gap_bytes == 0);
    CHECK(op.leased);
  }
  // No block beyond the one window was ever taken.
  CHECK(r.pool->peak_outstanding() == 8);
  CHECK(r.pool->total_checkouts() == 8);
  CHECK(r.in_use(traffic_class::demand) == 0);
  CHECK(r.registry->tracked_extents() == 0);
}

TEST_CASE("a window is read as wide as its lease: bounded by units, window and target size",
          "[io_exec][cpu]")
{
  // An 8-block window, a 2-block target: a window is worth four operations.
  SECTION("with spare capacity the read takes one lease of four units")
  {
    rig r({.units = 16, .control_units = 1, .target_op_bytes = 2 * k_block}, 8);
    auto session = r.open(1, 1, 8);
    demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
    std::vector<std::uint8_t> out(16 * k_block);
    std::vector<cio::range> const ranges{{0, 16 * k_block}};
    std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
    auto const stats = reader.read(
      r.source(),
      {.ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host});
    CHECK(stats.windows == 2);
    CHECK(stats.extra_units == 6);
    CHECK(holds_object_bytes(out, 0));
    auto const issued = r.backend->issued();
    REQUIRE(issued.size() == 8);
    for (auto const& op : issued) {
      CHECK(op.file.size == 2 * k_block);
      CHECK(op.leased);
    }
    CHECK(r.in_use(traffic_class::demand) == 0);
    CHECK(r.backend->ledger()->counts().reserved_units == 0);
  }

  SECTION("the caller's bound on units wins over the window's worth")
  {
    rig r({.units = 16, .control_units = 1, .target_op_bytes = 2 * k_block}, 8);
    auto session = r.open(1, 1, 8);
    demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
    std::vector<std::uint8_t> out(8 * k_block);
    std::vector<cio::range> const ranges{{0, 8 * k_block}};
    std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
    auto const stats = reader.read(r.source(),
                                   {.ranges       = ranges,
                                    .destinations = destinations,
                                    .kind         = cio::copy_kind::host_to_host,
                                    .max_units    = 2});
    CHECK(stats.extra_units == 1);
    CHECK(holds_object_bytes(out, 0));
  }

  SECTION("with nothing spare the read still runs, on its guaranteed unit")
  {
    // Three units: the metadata pool, one for unleased work, one guaranteed.
    rig r({.units = 3, .control_units = 1, .target_op_bytes = 2 * k_block}, 8);
    auto session = r.open(1, 1, 8);
    demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
    std::vector<std::uint8_t> out(8 * k_block);
    std::vector<cio::range> const ranges{{0, 8 * k_block}};
    std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
    auto const stats = reader.read(
      r.source(),
      {.ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host});
    CHECK(stats.extra_units == 0);
    CHECK(stats.windows == 1);
    CHECK(holds_object_bytes(out, 0));
    CHECK(r.backend->issued().size() == 4);
  }
}

TEST_CASE("a vectored read is planned in file order, clipped at the end of the object",
          "[io_exec][cpu]")
{
  std::uint8_t a = 0;
  std::uint8_t b = 0;
  std::uint8_t c = 0;
  std::uint8_t d = 0;
  // Out of order, two destinations sharing bytes, one crossing the end, one past it.
  std::vector<cio::logical_destination> const wanted{
    {{900, 200}, &c}, {{100, 50}, &a}, {{120, 100}, &b}, {{2000, 10}, &d}, {{400, 0}, &d}};
  auto const plan = plan_bulk_read(wanted, 1000);

  REQUIRE(plan.destinations.size() == 3);
  CHECK(plan.destinations[0].dst == &a);
  CHECK(plan.destinations[1].dst == &b);
  CHECK(plan.destinations[2].dst == &c);
  CHECK(plan.destinations[2].file.size == 100);
  CHECK(plan.bytes == 50 + 100 + 100);
  // The shared bytes are read once.
  REQUIRE(plan.ranges.size() == 2);
  CHECK(plan.ranges[0].offset == 100);
  CHECK(plan.ranges[0].size == 120);
  CHECK(plan.ranges[1].offset == 900);
  CHECK(plan.ranges[1].size == 100);

  CHECK(plan_bulk_read({}, 1000).ranges.empty());
  CHECK(plan_bulk_read(wanted, 0).bytes == 0);
}

TEST_CASE("a vectored read of scattered column chunks reaches its destinations through a lease",
          "[io_exec][cpu]")
{
  rig r({.units = 8, .control_units = 1, .target_op_bytes = 2 * k_block}, 16);
  auto session = r.open(1, 1, 8);
  // Three chunks as a Parquet reader asks for them: not in file order, of
  // uneven sizes, the last one running past the end of the 4 MiB object.
  std::vector<std::uint8_t> first(3 * k_block / 2);
  std::vector<std::uint8_t> second(k_block / 4);
  std::vector<std::uint8_t> last(k_block);
  auto const last_at = (4 << 20) - k_block / 2;
  std::vector<cio::logical_destination> const wanted{{{last_at, last.size()}, last.data()},
                                                     {{k_block / 3, first.size()}, first.data()},
                                                     {{2 * k_block, second.size()}, second.data()}};
  auto const plan = plan_bulk_read(wanted, 4 << 20);
  REQUIRE(plan.bytes == first.size() + second.size() + k_block / 2);

  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  auto const stats = reader.read(r.source(),
                                 {.ranges       = plan.ranges,
                                  .destinations = plan.destinations,
                                  .kind         = cio::copy_kind::host_to_host});
  CHECK(stats.copied_bytes == plan.bytes);
  CHECK(holds_object_bytes(first, k_block / 3));
  CHECK(holds_object_bytes(second, 2 * k_block));
  last.resize(k_block / 2);
  CHECK(holds_object_bytes(last, last_at));
  CHECK(r.in_use(traffic_class::demand) == 0);
  CHECK(r.registry->tracked_extents() == 0);
}

TEST_CASE("range boundaries: unaligned ends, ranges sharing an extent, the end of the object",
          "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1, .object_size = 3 * k_block + 100});
  auto session = r.open(1, 1, 4);
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  auto source        = r.source();
  source.object_size = 3 * k_block + 100;

  // Two ranges inside one extent, one crossing a boundary, one ending at EOF.
  std::vector<cio::range> const ranges{
    {10, 20}, {100, 50}, {k_block - 7, 30}, {3 * k_block + 40, 60}};
  std::vector<std::vector<std::uint8_t>> out;
  std::vector<cio::logical_destination> destinations;
  for (auto const& wanted : ranges) {
    out.emplace_back(wanted.size);
    destinations.push_back({wanted, out.back().data()});
  }
  auto const stats = reader.read(
    source, {.ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host});
  CHECK(stats.copied_bytes == 160);
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    CHECK(holds_object_bytes(out[i], ranges[i].offset));
  }
  // Three extents are touched (0, 1 and 3): one window, one admission.
  CHECK(stats.windows == 1);
}

TEST_CASE("execution returns at physical completion: a second window reads while a copy is held",
          "[io_exec][cpu]")
{
  // One unit a lease can hold (one connection), two windows.
  rig r({.units = 3, .control_units = 1}, 8);
  auto session = r.open(1, 2, 4);
  REQUIRE(session->warm_endpoint(key("s3")).guaranteed_units == 1);
  auto copies = std::make_shared<gated_copy_engine>(true);
  demand_reader reader(session, r.provider, copies);

  std::vector<std::uint8_t> out_a(4 * k_block);
  std::vector<std::uint8_t> out_b(4 * k_block);
  std::vector<cio::range> const range_a{{0, 4 * k_block}};
  std::vector<cio::range> const range_b{{8 * k_block, 4 * k_block}};
  std::vector<cio::logical_destination> const dst_a{{range_a[0], out_a.data()}};
  std::vector<cio::logical_destination> const dst_b{{range_b[0], out_b.data()}};

  auto a = std::async(std::launch::async, [&] {
    return reader.read(
      r.source("a"),
      {.ranges = range_a, .destinations = dst_a, .kind = cio::copy_kind::host_to_host});
  });
  // A's physical read is done and its copy is pending: the window is still
  // A's, the connection is not.
  REQUIRE(eventually([&] { return copies->pending() == 1; }));
  CHECK(r.in_use(traffic_class::demand) == 0);

  auto b = std::async(std::launch::async, [&] {
    return reader.read(
      r.source("b"),
      {.ranges = range_b, .destinations = dst_b, .kind = cio::copy_kind::host_to_host});
  });
  // B read its whole window on that one connection while A's copy is held.
  REQUIRE(eventually([&] { return copies->pending() == 2; }));
  CHECK(r.backend->issued().size() == 2);
  CHECK(r.pool->outstanding_blocks() == 8);

  copies->release();
  REQUIRE(a.wait_for(k_bound) == std::future_status::ready);
  REQUIRE(b.wait_for(k_bound) == std::future_status::ready);
  CHECK(a.get().copied_bytes == 4 * k_block);
  CHECK(b.get().copied_bytes == 4 * k_block);
  CHECK(holds_object_bytes(out_a, 0));
  CHECK(holds_object_bytes(out_b, 8 * k_block));
}

TEST_CASE("demand meets read-ahead per extent", "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 1}, 32);
  auto session = r.open(1, 1, 4, 1);
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  std::vector<cio::range> const ranges{{0, 4 * k_block}};
  std::vector<std::uint8_t> out(4 * k_block);
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};

  // Installed before the split is published: it records what the split will
  // read, and subscribes to nothing until read-ahead issues it.
  split_handle split(r.source(), ranges, true);
  REQUIRE(split.pending_speculative() == 4);
  REQUIRE(r.registry->tracked_extents() == 0);
  demand_read_request const request{
    .ranges       = ranges,
    .destinations = destinations,
    .kind         = cio::copy_kind::host_to_host,
    .consumed     = [&](std::span<cio::range const> done) { split.consumed(done); }};

  SECTION("not issued yet: demand reads the extents itself and read-ahead has nothing left")
  {
    auto const stats = reader.read(r.source(), request);
    CHECK(stats.windows == 1);
    CHECK(stats.joined_windows == 0);
    CHECK(holds_object_bytes(out, 0));
    for (auto const& op : r.backend->issued()) {
      CHECK(op.traffic == cio::traffic_class::demand);
    }
    // The late borrower finds nothing left to issue and backs out.
    CHECK(split.pending_speculative() == 0);
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    CHECK(split.start_speculative(ahead, *r.provider) == nullptr);
    CHECK(r.backend->issued().size() == 1);
  }
  SECTION("demand is reading: the late borrower leaves it the extents and keeps no hold on them")
  {
    r.backend->hold_completions(true);
    auto demand = std::async(std::launch::async, [&] { return reader.read(r.source(), request); });
    REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));

    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    CHECK(split.start_speculative(ahead, *r.provider) == nullptr);
    ahead.release();
    CHECK(r.backend->issued().size() == 1);
    CHECK(split.pending_speculative() == 0);

    r.backend->hold_completions(false);
    REQUIRE(demand.wait_for(k_bound) == std::future_status::ready);
    CHECK(demand.get().windows == 1);
    CHECK(holds_object_bytes(out, 0));
    // The split is still alive, and the guaranteed window is back in the pool:
    // a standing interest never holds on to what demand staged.
    CHECK_FALSE(split.retired());
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(session->try_acquire(r.id, 0));
  }
  SECTION("being read: demand joins the operation instead of issuing the bytes twice")
  {
    r.backend->hold_completions(true);
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    auto const ahead_op = split.start_speculative(ahead, *r.provider);
    REQUIRE(ahead_op);
    REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));

    auto joined = std::async(std::launch::async, [&] { return reader.read(r.source(), request); });
    // The demand read holds no unit and no window of its own while it waits.
    std::this_thread::sleep_for(20ms);
    CHECK(r.in_use(traffic_class::demand) == 0);
    CHECK(r.backend->issued().size() == 1);

    r.backend->hold_completions(false);
    REQUIRE(joined.wait_for(k_bound) == std::future_status::ready);
    auto const stats = joined.get();
    CHECK(stats.windows == 0);
    CHECK(stats.joined_windows == 1);
    CHECK(holds_object_bytes(out, 0));
    CHECK(r.backend->issued().size() == 1);
  }
  SECTION("ready: demand pins the staged bytes, reads nothing, and the window goes back")
  {
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    auto ahead_op = split.start_speculative(ahead, *r.provider);
    REQUIRE(ahead_op);
    REQUIRE(eventually([&] { return ahead_op->ready(); }));
    ahead.release();   // physical completion returns the unit; the extents hold the blocks
    ahead_op.reset();  // an operation's result holds its storage for as long as it is kept
    CHECK(r.in_use(traffic_class::speculative) == 0);
    CHECK(split.coverage().ready == 4);
    // The one look-ahead window is where the bytes are.
    CHECK_FALSE(session->borrow(r.id, 0));

    auto const stats = reader.read(r.source(), request);
    CHECK(stats.windows == 0);
    CHECK(stats.physical_ops == 0);
    CHECK(holds_object_bytes(out, 0));
    CHECK(r.backend->issued().size() == 1);
    // Consumed: the staged bytes are gone and the look-ahead window is free
    // again, with the split not retired yet.
    CHECK_FALSE(split.retired());
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(session->borrow(r.id, 0));
  }
  SECTION("failed: demand issues the missing extents again")
  {
    r.backend->fail_next(1);
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    auto const ahead_op = split.start_speculative(ahead, *r.provider);
    REQUIRE(ahead_op);
    REQUIRE(eventually([&] { return ahead_op->ready(); }));
    CHECK_FALSE(ahead_op->result().ok());
    ahead.release();

    auto const stats = reader.read(r.source(), request);
    CHECK(stats.windows == 1);
    CHECK(holds_object_bytes(out, 0));
  }
  SECTION("the consumer reached the split: nothing more is issued, what was staged stays")
  {
    split.overtake();
    CHECK(split.pending_speculative() == 0);
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    CHECK(split.start_speculative(ahead, *r.provider) == nullptr);
    CHECK(r.backend->issued().empty());
  }
  SECTION("consumed or cancelled: the split's interest is dropped once")
  {
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    auto const ahead_op = split.start_speculative(ahead, *r.provider);
    REQUIRE(eventually([&] { return ahead_op->ready(); }));
    ahead.release();
    REQUIRE(r.registry->tracked_extents() == 4);
    split.retire();
    split.retire();  // a second path to the same end changes nothing
    CHECK(split.retired());
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(split.pending_speculative() == 0);
    auto late = session->borrow(r.id, 0);
    CHECK(split.start_speculative(late, *r.provider) == nullptr);
  }
}

TEST_CASE("read-ahead of a split larger than its window advances window by window",
          "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 1}, 32);
  // One worker, windows of four blocks, two look-ahead windows.
  auto session = r.open(1, 1, 4, 2);
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  // Ten blocks: two full windows and a half.
  std::vector<cio::range> const ranges{{0, 10 * k_block}};
  std::vector<std::uint8_t> out(10 * k_block);
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
  split_handle split(r.source(), ranges, true);
  REQUIRE(split.pending_speculative() == 10);

  // Two windows are borrowed and issued: extents 0-3 and 4-7.
  for (int window = 0; window < 2; ++window) {
    auto ahead = session->borrow(r.id, 0);
    REQUIRE(ahead);
    auto const operation = split.start_speculative(ahead, *r.provider);
    REQUIRE(operation);
    REQUIRE(eventually([&] { return operation->ready(); }));
    ahead.release();
  }
  CHECK(split.pending_speculative() == 2);
  CHECK(split.coverage().ready == 8);
  CHECK_FALSE(session->borrow(r.id, 0));  // both look-ahead windows hold staged bytes

  // The consumer arrives.  It takes the two staged windows without reading,
  // and reads the last two blocks itself; each look-ahead window returns as
  // soon as its bytes were copied out, not when the split ends.
  split.overtake();
  std::vector<std::size_t> free_after_window;
  demand_read_request const request{.ranges       = ranges,
                                    .destinations = destinations,
                                    .kind         = cio::copy_kind::host_to_host,
                                    .consumed     = [&](std::span<cio::range const> done) {
                                      split.consumed(done);
                                      free_after_window.push_back(r.registry->tracked_extents());
                                    }};
  auto const stats = reader.read(r.source(), request);
  CHECK(stats.joined_windows == 2);
  CHECK(stats.windows == 1);
  CHECK(stats.copied_bytes == 10 * k_block);
  CHECK(holds_object_bytes(out, 0));
  CHECK(r.backend->issued().size() == 3);
  // After the first window four staged extents were left, then none.
  CHECK(free_after_window == std::vector<std::size_t>{4, 0, 0});
  CHECK(r.registry->tracked_extents() == 0);
  auto first  = session->borrow(r.id, 0);
  auto second = session->borrow(r.id, 0);
  CHECK(first);
  CHECK(second);
}

TEST_CASE("a read waiting for its window holds no extent of another read", "[io_exec][cpu]")
{
  // One worker, one window.  X reads four blocks and its copy is held, so its
  // window is in use with its extents ready.  J needs the last of them and
  // three more, and has to wait for the window.
  rig r({.units = 4, .control_units = 1}, 4);
  auto session = r.open(1, 1, 4);
  auto copies  = std::make_shared<gated_copy_engine>(true);
  demand_reader reader(session, r.provider, copies);

  std::vector<std::uint8_t> out_x(4 * k_block);
  std::vector<std::uint8_t> out_j(4 * k_block);
  std::vector<cio::range> const range_x{{0, 4 * k_block}};
  std::vector<cio::range> const range_j{{3 * k_block, 4 * k_block}};
  std::vector<cio::logical_destination> const dst_x{{range_x[0], out_x.data()}};
  std::vector<cio::logical_destination> const dst_j{{range_j[0], out_j.data()}};

  auto x = std::async(std::launch::async, [&] {
    return reader.read(
      r.source(), {.ranges = range_x, .destinations = dst_x, .kind = cio::copy_kind::host_to_host});
  });
  REQUIRE(eventually([&] { return copies->pending() == 1; }));

  auto j = std::async(std::launch::async, [&] {
    return reader.read(
      r.source(), {.ranges = range_j, .destinations = dst_j, .kind = cio::copy_kind::host_to_host});
  });
  REQUIRE(eventually([&] { return r.manager->snapshot().transports.front().waiters == 1; }));
  // While it waits, J subscribes to nothing: only X's four extents exist.
  CHECK(r.registry->tracked_extents() == 4);

  // X finishes.  Had J kept its interest in the shared extent, X's window --
  // the only one -- would stay out of the pool for as long as J waits for it.
  copies->release();
  REQUIRE(x.wait_for(k_bound) == std::future_status::ready);
  REQUIRE(j.wait_for(k_bound) == std::future_status::ready);
  CHECK(x.get().copied_bytes == 4 * k_block);
  CHECK(j.get().copied_bytes == 4 * k_block);
  CHECK(holds_object_bytes(out_x, 0));
  CHECK(holds_object_bytes(out_j, 3 * k_block));
  CHECK(r.registry->tracked_extents() == 0);
  CHECK(session->try_acquire(r.id, 0));
}

TEST_CASE("a failed window is retried, and a lasting failure leaves nothing behind",
          "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 16);
  auto session = r.open(1, 1, 4);
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  std::vector<cio::range> const ranges{{0, 8 * k_block}};
  std::vector<std::uint8_t> out(8 * k_block);
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
  demand_read_request const request{
    .ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host};

  SECTION("one transient failure")
  {
    r.backend->fail_next(1);
    auto const stats = reader.read(r.source(), request);
    CHECK(stats.retries == 1);
    CHECK(holds_object_bytes(out, 0));
  }
  SECTION("a failure that does not go away")
  {
    r.backend->fail_range({5 * k_block, k_block});
    CHECK_THROWS(reader.read(r.source(), request));
    CHECK(r.in_use(traffic_class::demand) == 0);
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(r.pool->outstanding_blocks() == 4);  // the window is back in the query's pool
    // The reader is usable again once the fault is gone.
    r.backend->fail_range({});
    CHECK(reader.read(r.source(), request).copied_bytes == 8 * k_block);
  }
  SECTION("a failed copy is reported and the window still returns")
  {
    auto copies = std::make_shared<gated_copy_engine>(false);
    copies->fail_next_retire(1);
    demand_reader gated(session, r.provider, copies);
    CHECK_THROWS(gated.read(r.source(), request));
    CHECK(r.in_use(traffic_class::demand) == 0);
    CHECK(session->try_acquire(r.id, 0));
  }
}

TEST_CASE("a read waiting for its window is cancellable and holds nothing", "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 4);
  auto session = r.open(1, 1, 4);
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  std::vector<cio::range> const ranges{{0, 4 * k_block}};
  std::vector<std::uint8_t> out(4 * k_block);
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};

  auto holder = session->acquire(r.id, 0);  // the query's only window
  std::stop_source stop;
  auto waiting = std::async(std::launch::async, [&] {
    try {
      static_cast<void>(reader.read(r.source(),
                                    {.ranges       = ranges,
                                     .destinations = destinations,
                                     .kind         = cio::copy_kind::host_to_host,
                                     .stop         = stop.get_token()}));
      return false;
    } catch (admission_cancelled const&) {
      return true;
    }
  });
  REQUIRE(eventually([&] { return r.manager->snapshot().transports.front().waiters == 1; }));
  stop.request_stop();
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  CHECK(waiting.get());
  CHECK(r.registry->tracked_extents() == 0);  // its claims went with it
  CHECK(r.backend->issued().empty());
  holder.release();
  CHECK(
    reader
      .read(r.source(),
            {.ranges = ranges, .destinations = destinations, .kind = cio::copy_kind::host_to_host})
      .windows == 1);
}

TEST_CASE("read-ahead scheduling: turns, execution order, and no head-of-line blocking",
          "[io_exec][cpu]")
{
  rig r;
  std::vector<std::uint64_t> issued;
  std::set<std::uint64_t> refuse;
  std::size_t budget = 100;
  readahead_scheduler scheduler(
    *r.manager,
    [&](readahead_split const& split) {
      if (refuse.contains(split.id) || budget == 0) { return readahead_outcome::no_capacity; }
      --budget;
      issued.push_back(split.id);
      return readahead_outcome::finished;
    },
    false);

  SECTION("the earliest source in execution order goes first within a query")
  {
    auto const late  = scheduler.add_source(1, 5);
    auto const early = scheduler.add_source(1, 2);
    scheduler.publish(late, {.id = 50, .transport = r.id});
    scheduler.publish(early, {.id = 20, .transport = r.id});
    scheduler.publish(early, {.id = 21, .transport = r.id});
    scheduler.run_pass();
    CHECK(issued == std::vector<std::uint64_t>{20, 21, 50});
  }
  SECTION("an open source with nothing eligible does not hold up the ones behind it")
  {
    auto const empty = scheduler.add_source(1, 1);
    auto const next  = scheduler.add_source(1, 2);
    static_cast<void>(empty);
    scheduler.publish(next, {.id = 7, .transport = r.id});
    scheduler.run_pass();
    CHECK(issued == std::vector<std::uint64_t>{7});
  }
  SECTION("a refused split stays eligible and is tried again on the next event")
  {
    auto const source = scheduler.add_source(1, 1);
    scheduler.publish(source, {.id = 1, .transport = r.id});
    refuse.insert(1);
    CHECK(scheduler.run_pass() == 0);
    CHECK(scheduler.eligible() == 1);
    CHECK(scheduler.stats().refused == 1);  // tried once, not in a loop
    refuse.clear();
    scheduler.run_pass();
    CHECK(issued == std::vector<std::uint64_t>{1});
    CHECK(scheduler.eligible() == 0);
  }
  SECTION("a transport with nothing to lend does not stop splits on another one")
  {
    auto const other  = r.provider->bind(key("other"), {.label = "other"});
    auto const source = scheduler.add_source(1, 1);
    scheduler.publish(source, {.id = 1, .transport = r.id});
    scheduler.publish(source, {.id = 2, .transport = other});
    refuse.insert(1);
    scheduler.run_pass();
    CHECK(issued == std::vector<std::uint64_t>{2});
    CHECK(scheduler.eligible() == 1);
  }
  SECTION("a retired split and a closed source are no longer candidates")
  {
    auto const a = scheduler.add_source(1, 1);
    auto const b = scheduler.add_source(1, 2);
    scheduler.publish(a, {.id = 1, .transport = r.id});
    scheduler.publish(a, {.id = 2, .transport = r.id});
    scheduler.publish(b, {.id = 3, .transport = r.id});
    scheduler.retire(a, 1);
    scheduler.close_source(b);
    scheduler.run_pass();
    CHECK(issued == std::vector<std::uint64_t>{2});
  }
}

TEST_CASE("read-ahead scheduling: queries take turns for spare capacity", "[io_exec][cpu]")
{
  rig r;
  std::vector<std::uint64_t> issued;
  readahead_scheduler scheduler(
    *r.manager,
    [&](readahead_split const& split) {
      issued.push_back(split.id);
      // Each split has three windows to issue: 'started' twice, then done.
      static std::map<std::uint64_t, int> left;
      return ++left[split.id] < 3 ? readahead_outcome::started : readahead_outcome::finished;
    },
    false);
  auto const a = scheduler.add_source(1, 1);
  auto const b = scheduler.add_source(2, 1);
  scheduler.publish(a, {.id = 100, .transport = r.id});
  scheduler.publish(b, {.id = 200, .transport = r.id});
  scheduler.run_pass();
  // Neither query gets two windows in a row while the other still has one.
  CHECK(issued == std::vector<std::uint64_t>{100, 200, 100, 200, 100, 200});
}

TEST_CASE("read-ahead wakes on publication and on capacity, and sleeps otherwise", "[io_exec][cpu]")
{
  rig r({.units = 5, .control_units = 1}, 32);
  // One worker and one look-ahead window: one spare unit beyond the guarantee.
  auto session = r.open(1, 1, 4, 1);
  r.backend->hold_completions(true);

  std::mutex mutex;
  std::map<std::uint64_t, std::shared_ptr<split_handle>> splits;
  std::vector<std::shared_ptr<speculative_grant>> running;
  readahead_scheduler scheduler(*r.manager, [&](readahead_split const& split) {
    std::shared_ptr<split_handle> handle;
    {
      std::lock_guard lock(mutex);
      handle = splits.at(split.id);
    }
    if (handle->pending_speculative() == 0) { return readahead_outcome::finished; }
    auto grant = std::make_shared<speculative_grant>(session->borrow(split.transport, split.gpu));
    if (!*grant) { return readahead_outcome::no_capacity; }
    auto const operation = handle->start_speculative(*grant, *r.provider);
    if (!operation) { return readahead_outcome::finished; }
    // Execution goes back when the physical read is over; the window stays
    // with the extents until their consumers are done.
    operation->on_complete([grant](cio::staged_result const&) { grant->release_execution(); });
    std::lock_guard lock(mutex);
    running.push_back(grant);
    return readahead_outcome::started;
  });
  auto const source = scheduler.add_source(1, 1);

  // Nothing published: one pass at start-up, then asleep.
  REQUIRE(eventually([&] { return scheduler.stats().passes >= 1; }));
  std::this_thread::sleep_for(30ms);
  auto const idle_passes = scheduler.stats().passes;
  std::this_thread::sleep_for(30ms);
  CHECK(scheduler.stats().passes == idle_passes);

  // Publication wakes it: the first split takes the look-ahead window.
  {
    std::lock_guard lock(mutex);
    splits[1] = std::make_shared<split_handle>(
      r.source("one"), std::vector<cio::range>{{0, 4 * k_block}}, true);
    splits[2] = std::make_shared<split_handle>(
      r.source("two"), std::vector<cio::range>{{0, 4 * k_block}}, true);
  }
  scheduler.publish(source, {.id = 1, .transport = r.id});
  scheduler.publish(source, {.id = 2, .transport = r.id});
  REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));
  // The second split found no window to stage into; it is still eligible, and
  // the scheduler is asleep rather than retrying on a timer.
  REQUIRE(eventually([&] { return scheduler.stats().refused >= 1; }));
  std::this_thread::sleep_for(30ms);
  auto const waiting_passes = scheduler.stats().passes;
  std::this_thread::sleep_for(30ms);
  CHECK(scheduler.stats().passes == waiting_passes);
  // The first split has nothing left to issue; the second is still a candidate.
  CHECK(scheduler.eligible() == 1);

  // The first read completes and its split is consumed: storage comes back,
  // which is the event that starts the second.
  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return splits[1]->coverage().ready == 4; }));
  r.backend->hold_completions(true);
  splits[1]->retire();
  scheduler.retire(source, 1);
  {
    std::lock_guard lock(mutex);
    running.clear();
  }
  REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));
  CHECK(scheduler.stats().passes > waiting_passes);

  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return splits[2]->coverage().ready == 4; }));
  scheduler.stop();
  std::lock_guard lock(mutex);
  running.clear();
  splits.clear();
}

// ---- the read-ahead driver ----------------------------------------------------

namespace {

/// Ranges as (offset, size) pairs, to compare them.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> pairs(
  std::span<cio::range const> ranges)
{
  std::vector<std::pair<std::size_t, std::size_t>> out;
  for (auto const& part : ranges) {
    out.emplace_back(part.offset, part.size);
  }
  return out;
}

using range_pairs = std::vector<std::pair<std::size_t, std::size_t>>;

}  // namespace

TEST_CASE("ranges are normalised and subtracted in file order", "[io_exec][cpu]")
{
  std::vector<cio::range> const wanted{{10, 5}, {0, 4}, {12, 10}, {30, 0}, {100, 50}, {200, 8}};
  CHECK(pairs(normalize_ranges(wanted, 120)) == range_pairs{{0, 4}, {10, 12}, {100, 20}});
  CHECK(pairs(normalize_ranges(wanted)) == range_pairs{{0, 4}, {10, 12}, {100, 50}, {200, 8}});

  std::vector<cio::range> const from{{0, 10}, {20, 10}, {40, 10}};
  std::vector<cio::range> const what{{5, 20}, {45, 1}};
  CHECK(pairs(subtract_ranges(from, what)) == range_pairs{{0, 5}, {25, 5}, {40, 5}, {46, 4}});
  CHECK(pairs(subtract_ranges(from, {})) == pairs(from));
  CHECK(subtract_ranges(from, from).empty());
  std::vector<cio::range> const all{{0, 100}};
  CHECK(subtract_ranges(from, all).empty());
}

TEST_CASE("the read-ahead driver: published, read ahead, joined by demand, returned on consumption",
          "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 1}, 32);
  auto session = r.open(1, 1, 4, 1);
  readahead_driver driver(*r.manager, r.provider, false);
  auto const source = driver.add_source(1, 1);
  std::vector<cio::range> const ranges{{0, 4 * k_block}};
  auto interest = driver.install(source, session, r.source(), ranges, 0);
  CHECK(interest->pending() == 4);

  // Installed is not published: the split is not a candidate yet.
  CHECK(driver.run_pass() == 0);
  CHECK(r.backend->issued().empty());

  interest->publish();
  interest->publish();  // a second publication changes nothing
  CHECK(driver.eligible() == 1);
  CHECK(driver.run_pass() == 1);
  REQUIRE(eventually([&] { return driver.stats().windows_completed == 1; }));
  // Physical completion returned the unit; the staged bytes hold the window.
  CHECK(r.in_use(traffic_class::speculative) == 0);
  CHECK(interest->coverage().ready == 4);
  CHECK(interest->pending() == 0);
  CHECK(driver.eligible() == 0);
  CHECK_FALSE(session->borrow(r.id, 0));

  // The consumer reaches the split, takes the staged bytes without reading,
  // and the look-ahead window is free again before the split is retired.
  interest->overtake();
  demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
  std::vector<std::uint8_t> out(4 * k_block);
  std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
  auto const stats =
    reader.read(r.source(),
                {.ranges       = ranges,
                 .destinations = destinations,
                 .kind         = cio::copy_kind::host_to_host,
                 .consumed = [&](std::span<cio::range const> done) { interest->consumed(done); }});
  CHECK(stats.windows == 0);
  CHECK(stats.joined_windows == 1);
  CHECK(holds_object_bytes(out, 0));
  CHECK(r.backend->issued().size() == 1);
  CHECK(r.registry->tracked_extents() == 0);
  CHECK(session->borrow(r.id, 0));

  interest->retire();
  interest->retire();
  auto const counted = driver.stats();
  CHECK(counted.installed == 1);
  CHECK(counted.published == 1);
  CHECK(counted.retired == 1);
  CHECK(counted.windows_started == 1);
  CHECK(counted.windows_failed == 0);
  CHECK(counted.physical_bytes == 4 * k_block);
}

TEST_CASE("the read-ahead driver: splits that are gone, closed or failed", "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 1}, 32);
  auto session = r.open(1, 1, 4, 1);
  readahead_driver driver(*r.manager, r.provider, false);
  auto const source = driver.add_source(1, 1);
  std::vector<cio::range> const ranges{{0, 4 * k_block}};

  SECTION("rejected at publication: retired before it was published")
  {
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->retire();
    interest->publish();
    CHECK(driver.eligible() == 0);
    CHECK(driver.run_pass() == 0);
    CHECK(r.backend->issued().empty());
  }
  SECTION("disposed before its turn")
  {
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->publish();
    CHECK(driver.eligible() == 1);
    interest.reset();  // the split's owner let go of it
    CHECK(driver.eligible() == 0);
    CHECK(driver.run_pass() == 0);
    CHECK(r.backend->issued().empty());
    CHECK(driver.stats().retired == 1);
  }
  SECTION("the consumer got there first")
  {
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->publish();
    interest->overtake();
    CHECK(driver.run_pass() == 0);
    CHECK(driver.eligible() == 0);
    CHECK(r.backend->issued().empty());
  }
  SECTION("the query is over")
  {
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->publish();
    session->close();
    CHECK(driver.run_pass() == 0);
    CHECK(driver.eligible() == 0);
    CHECK(r.backend->issued().empty());
  }
  SECTION("the source was closed: its candidates are void")
  {
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->publish();
    driver.close_source(source);
    CHECK(driver.eligible() == 0);
    CHECK(driver.run_pass() == 0);
    interest->retire();  // retiring after the source is gone is harmless
  }
  SECTION("a failed window is left to demand")
  {
    r.backend->fail_next(1);
    auto interest = driver.install(source, session, r.source(), ranges, 0);
    interest->publish();
    CHECK(driver.run_pass() == 1);
    REQUIRE(eventually([&] { return driver.stats().windows_failed == 1; }));
    CHECK(r.in_use(traffic_class::speculative) == 0);

    demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
    std::vector<std::uint8_t> out(4 * k_block);
    std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
    auto const stats = reader.read(
      r.source(),
      {.ranges       = ranges,
       .destinations = destinations,
       .kind         = cio::copy_kind::host_to_host,
       .consumed     = [&](std::span<cio::range const> done) { interest->consumed(done); }});
    CHECK(stats.windows == 1);
    CHECK(holds_object_bytes(out, 0));
    CHECK(r.registry->tracked_extents() == 0);
  }
  SECTION("an interest outlives the driver")
  {
    std::shared_ptr<readahead_interest> late;
    {
      readahead_driver short_lived(*r.manager, r.provider, false);
      auto const its_source = short_lived.add_source(2, 1);
      late                  = short_lived.install(its_source, session, r.source("late"), ranges, 0);
    }
    late->publish();
    late->consumed(ranges);
    late->retire();
    CHECK(late->retired());
    CHECK(r.backend->issued().empty());
  }
}

TEST_CASE("the read-ahead driver wakes on publication and on returned storage, not on a timer",
          "[io_exec][cpu]")
{
  rig r({.units = 5, .control_units = 1}, 32);
  // One worker and one look-ahead window.
  auto session = r.open(1, 1, 4, 1);
  r.backend->hold_completions(true);
  readahead_driver driver(*r.manager, r.provider, true);
  auto const source = driver.add_source(1, 1);
  std::vector<cio::range> const ranges{{0, 4 * k_block}};

  // Nothing published: one pass at start-up, then asleep.
  REQUIRE(eventually([&] { return driver.stats().passes >= 1; }));
  std::this_thread::sleep_for(30ms);
  auto const idle_passes = driver.stats().passes;
  std::this_thread::sleep_for(30ms);
  CHECK(driver.stats().passes == idle_passes);

  auto one = driver.install(source, session, r.source("one"), ranges, 0);
  auto two = driver.install(source, session, r.source("two"), ranges, 0);
  one->publish();
  two->publish();
  // The first split takes the look-ahead window; the second finds none, stays
  // a candidate, and the driver sleeps instead of trying again on a timer.
  REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));
  REQUIRE(eventually([&] { return driver.stats().refused >= 1; }));
  std::this_thread::sleep_for(30ms);
  auto const waiting_passes = driver.stats().passes;
  std::this_thread::sleep_for(30ms);
  CHECK(driver.stats().passes == waiting_passes);
  CHECK(driver.eligible() == 1);
  CHECK(two->pending() == 4);

  // The first read completes and its split is consumed: the window comes
  // back, which is the event that starts the second.
  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return one->coverage().ready == 4; }));
  r.backend->hold_completions(true);
  one->retire();
  REQUIRE(eventually([&] { return r.backend->in_flight() == 1; }));
  CHECK(driver.stats().passes > waiting_passes);

  r.backend->hold_completions(false);
  REQUIRE(eventually([&] { return two->coverage().ready == 4; }));
  REQUIRE(eventually([&] { return driver.stats().windows_completed == 2; }));
  driver.stop();
  two->retire();
  CHECK(r.registry->tracked_extents() == 0);
  CHECK(r.in_use(traffic_class::speculative) == 0);
}

// ---- drivers that read straight into device slots ---------------------------

namespace {

/// One GPU's direct driver over a fake backend: its lanes are the backend's
/// units, its slots a pool of their own.
struct device_rig {
  std::shared_ptr<fake_backend> backend;
  std::shared_ptr<fake_storage_pool> slots;
  std::shared_ptr<fake_storage_pool> host;
  std::shared_ptr<sirius::io_exec::testing::fake_device_context> context;
  std::shared_ptr<contract_provider> provider{std::make_shared<contract_provider>()};
  std::optional<io_exec_manager> manager;
  transport_id id{};

  explicit device_rig(int gpu, std::size_t slot_count = 16)
  {
    backend = fake_backend::create(
      {.units = 4, .control_units = 1, .object_size = 4 << 20, .fixed_driver = true});
    slots   = std::make_shared<fake_storage_pool>(slot_count, k_block, 0);
    host    = std::make_shared<fake_storage_pool>(64, k_block, 0);
    context = std::make_shared<sirius::io_exec::testing::fake_device_context>(
      backend->rx_shared(), gpu, 0, slots, slot_count);
    id = provider->bind(key("gds"), {.rx = context, .label = "direct"});
    // The HOST arena is bound; the GPU's slots are not: they come through the driver.
    provider->bind_storage(numa0, host);
    manager.emplace(provider);
  }

  [[nodiscard]] std::shared_ptr<query_session> open(std::vector<gpu_demand> gpus,
                                                    std::size_t window_blocks = 4)
  {
    admission_request request;
    request.query        = 1;
    request.gpus         = std::move(gpus);
    request.window_bytes = window_blocks * k_block;
    auto session         = manager->open_session(request);
    REQUIRE(session->admission().admitted);
    return session;
  }
};

}  // namespace

TEST_CASE("a driver that reads into device slots backs its windows with slots of its GPU",
          "[io_exec][cpu]")
{
  device_rig r(0);
  auto const described = r.provider->describe(key("gds"));
  CHECK(described.leased_rx);
  CHECK(described.storage == storage_kind::device);
  CHECK(described.device == 0);

  auto session = r.open({{.gpu = 0, .numa_node = 0, .workers = 2}});
  // Nothing of the GPU's was taken for a query that had not named the driver.
  CHECK(r.slots->outstanding_blocks() == 0);

  auto const settled = session->warm_endpoint(key("gds"));
  REQUIRE(settled.path == execution_path::leased);
  // The lanes were started to learn what a slot is, and two windows of four
  // real slots left the arena: no other user of the GPU can take them now.
  CHECK(r.context->started());
  CHECK(r.slots->outstanding_blocks() == 8);
  bool device_domain = false;
  for (auto const& grant : session->admission().domains) {
    if (grant.domain == storage_domain{storage_kind::device, 0}) {
      device_domain = true;
      CHECK(grant.demand_windows == 2);
      CHECK(grant.window_bytes == 4 * k_block);
    }
  }
  CHECK(device_domain);
  auto const geometry = session->geometry(r.id, 0);
  CHECK(geometry.blocks == 4);
  CHECK(geometry.block_bytes == k_block);

  SECTION("a grant is a lane and a window of slots, charged to the GPU")
  {
    auto grant = session->try_acquire(r.id, 0);
    REQUIRE(grant);
    REQUIRE(grant.storage());
    CHECK(grant.storage()->home() == storage_domain{storage_kind::device, 0});
    for (auto const& block : grant.storage()->blocks()) {
      CHECK(block.placement == storage_domain{storage_kind::device, 0});
    }
    // Slots are GPU memory, charged to the GPU: the HOST arena holds only the
    // pinned windows the query backed at admission, which no slot is part of.
    std::size_t on_gpu  = 0;
    std::size_t on_host = 0;
    for (auto const& usage : r.manager->snapshot().storage) {
      if (usage.domain == storage_domain{storage_kind::device, 0}) { on_gpu += usage.blocks; }
      if (usage.domain == numa0) { on_host += usage.blocks; }
    }
    CHECK(on_gpu == 8);
    CHECK(on_host == r.host->outstanding_blocks());
  }
  SECTION("a read stages in the slots and is copied device to device")
  {
    auto registry = cio::read_registry::create(k_block);
    split_source from;
    from.transport   = r.id;
    from.rx          = r.context;
    from.registry    = registry;
    from.object      = {"file", 1};
    from.object_size = 4 << 20;

    demand_reader reader(session, r.provider, std::make_shared<cio::host_copy_engine>());
    std::vector<std::uint8_t> out(10 * k_block);
    std::vector<cio::range> const ranges{{k_block / 2, 10 * k_block}};
    std::vector<cio::logical_destination> const destinations{{ranges[0], out.data()}};
    auto const stats = reader.read(from,
                                   {.ranges       = ranges,
                                    .destinations = destinations,
                                    .gpu          = 0,
                                    .kind         = cio::copy_kind::device_to_device,
                                    .device       = 0});
    CHECK(stats.copied_bytes == 10 * k_block);
    CHECK(holds_object_bytes(out, k_block / 2));
    // Eleven extents through a four-slot window: three windows, and never a
    // slot beyond the eight the query backed.
    CHECK(stats.windows == 3);
    CHECK(r.slots->peak_outstanding() == 8);
    CHECK(registry->tracked_extents() == 0);
    // Not one HOST block was touched for it.
    CHECK(r.host->total_checkouts() == r.host->outstanding_blocks());
  }

  session->close();
  CHECK(r.slots->outstanding_blocks() == 0);
}

TEST_CASE("a driver that reads into a GPU's slots serves that GPU and no other", "[io_exec][cpu]")
{
  SECTION("a query with no worker on the driver's GPU does not lease it")
  {
    device_rig r(1);
    auto session       = r.open({{.gpu = 0, .numa_node = 0, .workers = 2}});
    auto const settled = session->warm_endpoint(key("gds"));
    CHECK(settled.path == execution_path::managed);
    CHECK(settled.reason.find("GPU the query has no worker on") != std::string::npos);
    CHECK(r.slots->outstanding_blocks() == 0);
  }
  SECTION("with workers on two GPUs only the driver's own GPU gets its slots")
  {
    device_rig r(1);
    auto session =
      r.open({{.gpu = 0, .numa_node = 0, .workers = 2}, {.gpu = 1, .numa_node = 0, .workers = 1}});
    REQUIRE(session->warm_endpoint(key("gds")).path == execution_path::leased);
    // One window for GPU 1's one worker; nothing for GPU 0, whose memory the
    // driver cannot read into.
    CHECK(r.slots->outstanding_blocks() == 4);
    CHECK(session->geometry(r.id, 1).blocks == 4);
    CHECK(session->geometry(r.id, 0).blocks == 0);
    CHECK(session->try_acquire(r.id, 1));
    CHECK_THROWS_AS(session->try_acquire(r.id, 0), admission_refused);
    CHECK_THROWS_AS(session->acquire(r.id, 0), admission_refused);
  }
  SECTION("a driver that cannot start has no slots, and stays managed with the reason")
  {
    device_rig r(0);
    r.context->allow_start(false);
    auto session       = r.open({{.gpu = 0, .numa_node = 0, .workers = 2}});
    auto const settled = session->warm_endpoint(key("gds"));
    CHECK(settled.path == execution_path::managed);
    CHECK_FALSE(settled.reason.empty());
    CHECK(r.slots->outstanding_blocks() == 0);
  }
  SECTION("an arena with fewer slots than asked degrades the window, never below one slot")
  {
    device_rig r(0, 3);
    auto session       = r.open({{.gpu = 0, .numa_node = 0, .workers = 2}});
    auto const settled = session->warm_endpoint(key("gds"));
    REQUIRE(settled.path == execution_path::leased);
    // Three slots cannot back two four-slot windows: what is backed is real.
    CHECK(r.slots->outstanding_blocks() <= 3);
    auto const geometry = session->geometry(r.id, 0);
    CHECK(geometry.blocks >= 1);
    CHECK(geometry.blocks <= 3);
    CHECK(session->try_acquire(r.id, 0));
  }
}

// ---- the route of a split's datasource --------------------------------------

namespace {

/// One source of a split as its readers reach it once the datasource is bound:
/// the query's executor and counters, and a stand-in for the unleased read.
struct routed {
  std::shared_ptr<read_executor> executor{std::make_shared<read_executor>(4)};
  std::shared_ptr<route_counters> counters{std::make_shared<route_counters>()};
  std::stop_source stop;
  /// The device current on the reading thread.
  int gpu{0};
  std::mutex mutex;
  /// Reads the route handed on.  Each was answered with 0xEE bytes.
  std::vector<cio::routed_read> handed_on;

  using path_fn = std::function<std::vector<read_path>(int gpu, bool to_device)>;

  [[nodiscard]] std::shared_ptr<split_route> route(
    std::shared_ptr<query_session> session,
    std::shared_ptr<contract_provider> provider,
    path_fn paths,
    std::shared_ptr<cio::copy_engine> device_copies               = nullptr,
    std::function<std::shared_ptr<readahead_interest>()> interest = {})
  {
    split_route_config config;
    config.session  = std::move(session);
    config.provider = std::move(provider);
    config.device_copies =
      device_copies ? std::move(device_copies) : std::make_shared<cio::host_copy_engine>();
    config.executor = executor;
    config.paths    = [paths = std::move(paths)](std::shared_ptr<const cio::io_object> const&,
                                              int on_gpu,
                                              bool to_device) { return paths(on_gpu, to_device); };
    config.unrouted = [this](cio::routed_read request) {
      cio::managed_read_result result;
      for (auto const& destination : request.destinations) {
        std::memset(destination.dst, 0xEE, destination.file.size);
        result.bytes += destination.file.size;
      }
      {
        std::lock_guard lock(mutex);
        handed_on.push_back(std::move(request));
      }
      auto operation = std::make_shared<cio::managed_read_operation>();
      static_cast<void>(operation->complete(std::move(result)));
      return operation;
    };
    config.current_gpu = [this] { return gpu; };
    config.interest    = std::move(interest);
    config.stop        = stop.get_token();
    config.counters    = counters;
    return split_route::create(std::move(config));
  }

  [[nodiscard]] std::size_t handed()
  {
    std::lock_guard lock(mutex);
    return handed_on.size();
  }
};

/// A read of @p into.size() bytes at @p offset into host memory.
[[nodiscard]] cio::routed_read host_read_of(std::size_t offset, std::vector<std::uint8_t>& into)
{
  cio::routed_read request;
  request.destinations.push_back({{offset, into.size()}, into.data()});
  request.kind = cio::copy_kind::host_to_host;
  return request;
}

/// The same read as a device read: the "device" memory of these tests is host
/// memory, and the copy engine a host one.
[[nodiscard]] cio::routed_read device_read_of(std::size_t offset,
                                              std::vector<std::uint8_t>& into,
                                              int device = 0)
{
  auto request   = host_read_of(offset, into);
  request.kind   = cio::copy_kind::host_to_device;
  request.device = device;
  return request;
}

[[nodiscard]] bool cancelled(std::shared_ptr<cio::managed_read_operation> const& operation)
{
  if (!operation->ready() || operation->result().ok()) { return false; }
  try {
    std::rethrow_exception(operation->result().error);
  } catch (admission_cancelled const&) {
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

TEST_CASE("the threads routed reads wait on: started as needed, bounded, closed with the query",
          "[io_exec][cpu]")
{
  read_executor executor(2);
  CHECK(executor.threads() == 0);

  std::mutex mutex;
  std::condition_variable gate;
  bool open = false;
  std::atomic<int> started{0};
  std::atomic<int> ran{0};
  auto const blocked = [&] {
    ++started;
    std::unique_lock lock(mutex);
    gate.wait(lock, [&] { return open; });
    ++ran;
  };
  REQUIRE(executor.submit(blocked));
  REQUIRE(executor.submit(blocked));
  REQUIRE(executor.submit(blocked));
  // Two wait; the third is queued behind the bound, and costs no thread.
  REQUIRE(eventually([&] { return started == 2; }));
  CHECK(executor.threads() == 2);
  {
    std::lock_guard lock(mutex);
    open = true;
  }
  gate.notify_all();
  // Closing runs what was queued, then joins.
  executor.close();
  CHECK(ran == 3);
  CHECK_FALSE(executor.submit([] {}));
  executor.close();
}

TEST_CASE("a read through a bound route is a demand read of the query", "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 16);
  auto session = r.open(1, 1, 4);
  routed io;
  auto route = io.route(session, r.provider, [&](int, bool to_device) {
    return std::vector<read_path>{
      {r.source(), to_device ? cio::copy_kind::host_to_device : cio::copy_kind::host_to_host}};
  });
  CHECK(route->supports_device_read());

  SECTION("a host read is staged in the query's window and copied out")
  {
    std::vector<std::uint8_t> out(3 * k_block);
    auto const done = route->read(host_read_of(k_block / 2, out));
    REQUIRE(done->wait_for(k_bound));
    auto const& result = done->result();
    REQUIRE(result.ok());
    CHECK(result.bytes == out.size());
    CHECK(result.windows == 1);
    CHECK(result.physical_bytes >= out.size());
    CHECK(holds_object_bytes(out, k_block / 2));
    CHECK(io.counters->leased == 1);
    CHECK(io.counters->batches == 1);
    CHECK(io.counters->unrouted == 0);
    CHECK(io.handed() == 0);
    // Nothing of the read is left: no unit, no claim, and the window is back
    // with the query.
    CHECK(r.in_use(traffic_class::demand) == 0);
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(session->try_acquire(r.id, 0));
  }
  SECTION("a device read is copied by the query's engine, on the reading thread's GPU")
  {
    auto copies = std::make_shared<gated_copy_engine>(false);
    int asked   = -1;
    route       = io.route(
      session,
      r.provider,
      [&](int gpu, bool to_device) {
        asked = gpu;
        REQUIRE(to_device);
        return std::vector<read_path>{{r.source(), cio::copy_kind::host_to_device}};
      },
      copies);
    std::vector<std::uint8_t> out(2 * k_block);
    // The caller did not say which GPU: the device current on its thread is it.
    auto const done = route->read(device_read_of(4 * k_block, out, -1));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(done->result().bytes == out.size());
    CHECK(asked == 0);
    CHECK(copies->submitted() == 1);
    CHECK(holds_object_bytes(out, 4 * k_block));
  }
  SECTION("storage the caller attached is filled like any destination")
  {
    auto buffer = std::make_shared<std::vector<std::uint8_t>>(k_block);
    cio::routed_read request;
    request.kind = cio::copy_kind::host_to_host;
    request.attached.push_back(
      {cio::range{3 * k_block, k_block}, cio::owned_span{buffer->data(), k_block, buffer}, 7});
    auto const done = route->read(std::move(request));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(done->result().bytes == k_block);
    CHECK(holds_object_bytes(*buffer, 3 * k_block));
  }
  SECTION("a read that passes the end of the object resolves to the bytes that exist")
  {
    std::vector<std::uint8_t> out(k_block);
    auto const at   = (4 << 20) - k_block / 2;
    auto const done = route->read(host_read_of(at, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(done->result().bytes == k_block / 2);
    out.resize(k_block / 2);
    CHECK(holds_object_bytes(out, at));
  }
}

TEST_CASE("reads of a source that arrive while one runs are one demand read", "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 16);
  auto session = r.open(1, 1, 8);
  routed io;
  auto route = io.route(session, r.provider, [&](int, bool) {
    return std::vector<read_path>{{r.source(), cio::copy_kind::host_to_host}};
  });

  r.backend->hold_completions(true);
  std::vector<std::uint8_t> first(k_block);
  auto const lead = route->read(host_read_of(0, first));
  REQUIRE(eventually([&] { return r.backend->issued().size() == 1; }));

  // Four column chunks, asked for one call at a time while the first read is
  // on the driver -- the way a reader that knows no vectored read asks.
  std::vector<std::vector<std::uint8_t>> chunks(4, std::vector<std::uint8_t>(k_block / 2));
  std::vector<std::shared_ptr<cio::managed_read_operation>> rest;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    rest.push_back(route->read(host_read_of((2 + 2 * i) * k_block, chunks[i])));
  }
  CHECK_FALSE(lead->ready());
  for (auto const& read : rest) {
    CHECK_FALSE(read->ready());
  }
  // They wait for the read, not for threads: one thread serves the source.
  CHECK(io.executor->threads() == 1);

  r.backend->hold_completions(false);
  REQUIRE(lead->wait_for(k_bound));
  REQUIRE(lead->result().ok());
  CHECK(holds_object_bytes(first, 0));
  std::size_t windows = 0;
  for (std::size_t i = 0; i < rest.size(); ++i) {
    REQUIRE(rest[i]->wait_for(k_bound));
    REQUIRE(rest[i]->result().ok());
    // Each read resolves to what it asked for, whatever it was read with.
    CHECK(rest[i]->result().bytes == k_block / 2);
    CHECK(holds_object_bytes(chunks[i], (2 + 2 * i) * k_block));
    windows += rest[i]->result().windows;
  }
  // The four were one demand read, laid out over one window of the query.
  CHECK(io.counters->batches == 2);
  CHECK(io.counters->leased == 5);
  CHECK(windows == 1);
  CHECK(io.executor->threads() == 1);
  CHECK(r.in_use(traffic_class::demand) == 0);
  CHECK(r.registry->tracked_extents() == 0);
}

TEST_CASE("a routed read that fails fails every read it carried, and leaves nothing behind",
          "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 16);
  auto session = r.open(1, 1, 8);
  routed io;
  auto route = io.route(session, r.provider, [&](int, bool) {
    return std::vector<read_path>{{r.source(), cio::copy_kind::host_to_host}};
  });

  r.backend->hold_completions(true);
  std::vector<std::uint8_t> first(k_block);
  auto const lead = route->read(host_read_of(0, first));
  REQUIRE(eventually([&] { return r.backend->issued().size() == 1; }));
  std::vector<std::uint8_t> good(k_block);
  std::vector<std::uint8_t> bad(k_block);
  auto const with_good = route->read(host_read_of(4 * k_block, good));
  auto const with_bad  = route->read(host_read_of(6 * k_block, bad));
  r.backend->fail_range({6 * k_block, k_block});
  r.backend->hold_completions(false);

  REQUIRE(lead->wait_for(k_bound));
  CHECK(lead->result().ok());
  REQUIRE(with_good->wait_for(k_bound));
  REQUIRE(with_bad->wait_for(k_bound));
  // One demand read carried both: a reader told "delivered" must have its
  // bytes, so neither is.
  CHECK_FALSE(with_good->result().ok());
  CHECK_FALSE(with_bad->result().ok());
  CHECK(r.in_use(traffic_class::demand) == 0);
  CHECK(r.registry->tracked_extents() == 0);

  // The route is usable again once the fault is gone.
  r.backend->fail_range({});
  auto const again = route->read(host_read_of(6 * k_block, bad));
  REQUIRE(again->wait_for(k_bound));
  REQUIRE(again->result().ok());
  CHECK(holds_object_bytes(bad, 6 * k_block));
}

TEST_CASE("a routed read the query has no path for is handed on, never read twice",
          "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 16);
  auto session = r.open(1, 1, 4);
  routed io;
  std::atomic<int> asked{0};
  bool has_path = false;
  auto route    = io.route(session, r.provider, [&](int, bool) {
    ++asked;
    std::vector<read_path> paths;
    if (has_path) { paths.push_back({r.source(), cio::copy_kind::host_to_host}); }
    return paths;
  });
  std::vector<std::uint8_t> out(k_block);

  SECTION("no driver or window for the task's GPU")
  {
    auto const done = route->read(host_read_of(0, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(done->result().bytes == k_block);
    CHECK(asked == 1);
    CHECK(io.handed() == 1);
    CHECK(io.counters->unrouted == 1);
    CHECK(io.counters->leased == 0);
    // The unleased read delivered it; the query's drivers never saw it.
    CHECK(out.front() == 0xEE);
    CHECK(r.backend->issued().empty());
  }
  SECTION("a thread with no device has no arena to stage in")
  {
    has_path        = true;
    io.gpu          = -1;
    auto const done = route->read(host_read_of(0, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(asked == 0);
    CHECK(io.handed() == 1);
    CHECK(r.backend->issued().empty());
  }
}

TEST_CASE("a routed read the direct driver cannot serve takes the host path of its backend",
          "[io_exec][cpu]")
{
  device_rig r(0);
  // The host drivers of the same backend: a second transport, reading into
  // pinned blocks of the query.
  auto ring = fake_backend::create(
    {.units = 4, .control_units = 1, .object_size = 4 << 20, .fixed_driver = true});
  auto const ring_id =
    r.provider->bind(key("ring"), {.rx = ring->rx_shared(), .label = "host ring"});
  auto session = r.open({{.gpu = 0, .numa_node = 0, .workers = 2}});
  REQUIRE(session->warm_endpoint(key("gds")).path == execution_path::leased);
  REQUIRE(session->warm_endpoint(key("ring")).path == execution_path::leased);

  auto const on = [&](transport_id id, std::shared_ptr<cio::rx_context> rx) {
    split_source from;
    from.transport   = id;
    from.rx          = std::move(rx);
    from.registry    = cio::read_registry::create(k_block);
    from.object      = {"file", 1};
    from.object_size = 4 << 20;
    return from;
  };
  auto const direct = on(r.id, r.context);
  auto const bounce = on(ring_id, ring->rx_shared());
  bool with_bounce  = true;
  routed io;
  auto route = io.route(session, r.provider, [&](int, bool to_device) {
    std::vector<read_path> paths;
    if (to_device) { paths.push_back({direct, cio::copy_kind::device_to_device}); }
    if (with_bounce) {
      paths.push_back(
        {bounce, to_device ? cio::copy_kind::host_to_device : cio::copy_kind::host_to_host, true});
    }
    return paths;
  });
  std::vector<std::uint8_t> out(2 * k_block);

  SECTION("a file it reaches goes direct, into the GPU's slots")
  {
    auto const done = route->read(device_read_of(k_block, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(holds_object_bytes(out, k_block));
    CHECK(io.counters->bounced == 0);
    CHECK(r.backend->issued().size() == 1);
    CHECK(ring->issued().empty());
  }
  SECTION("a file it refuses is read through the host drivers, in a window the query backed")
  {
    r.context->refuse(true);
    auto const host_blocks = r.host->outstanding_blocks();
    auto const done        = route->read(device_read_of(k_block, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(done->result().bytes == out.size());
    CHECK(holds_object_bytes(out, k_block));
    CHECK(io.counters->bounced == 1);
    CHECK(io.counters->leased == 1);
    CHECK(io.handed() == 0);
    // Refused before a byte moved, and nothing new was allocated for the bounce.
    CHECK(r.backend->issued().empty());
    CHECK(ring->issued().size() == 1);
    CHECK(r.host->outstanding_blocks() == host_blocks);
    // The refusal left the direct driver's window and unit with the query.
    r.context->refuse(false);
    CHECK(session->try_acquire(r.id, 0));
  }
  SECTION("a read into host memory never goes to a driver that fills device memory")
  {
    auto const done = route->read(host_read_of(k_block, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(holds_object_bytes(out, k_block));
    CHECK(io.counters->bounced == 1);
    CHECK(r.backend->issued().empty());
    CHECK(ring->issued().size() == 1);
  }
  SECTION("refused with no host path admitted: the read is handed on")
  {
    with_bounce = false;
    r.context->refuse(true);
    auto const done = route->read(device_read_of(k_block, out));
    REQUIRE(done->wait_for(k_bound));
    REQUIRE(done->result().ok());
    CHECK(io.handed() == 1);
    CHECK(io.counters->unrouted == 1);
    CHECK(io.counters->leased == 0);
    CHECK(out.front() == 0xEE);
    CHECK(r.backend->issued().empty());
    CHECK(ring->issued().empty());
  }
}

TEST_CASE("a routed read waiting for its window ends with the query", "[io_exec][cpu]")
{
  rig r({.units = 4, .control_units = 1}, 4);
  auto session = r.open(1, 1, 4);
  routed io;
  auto route = io.route(session, r.provider, [&](int, bool) {
    return std::vector<read_path>{{r.source(), cio::copy_kind::host_to_host}};
  });
  std::vector<std::uint8_t> out(k_block);

  SECTION("cancelled while waiting: it holds nothing, and later reads end at once")
  {
    auto holder        = session->acquire(r.id, 0);  // the query's only window
    auto const waiting = route->read(host_read_of(0, out));
    REQUIRE(eventually([&] { return r.manager->snapshot().transports.front().waiters == 1; }));
    CHECK_FALSE(waiting->ready());
    io.stop.request_stop();
    REQUIRE(waiting->wait_for(k_bound));
    CHECK(cancelled(waiting));
    CHECK(r.registry->tracked_extents() == 0);
    CHECK(r.backend->issued().empty());
    auto const late = route->read(host_read_of(0, out));
    CHECK(cancelled(late));
  }
  SECTION("the window comes back: the read goes on")
  {
    auto holder        = session->acquire(r.id, 0);
    auto const waiting = route->read(host_read_of(0, out));
    REQUIRE(eventually([&] { return r.manager->snapshot().transports.front().waiters == 1; }));
    holder.release();
    REQUIRE(waiting->wait_for(k_bound));
    REQUIRE(waiting->result().ok());
    CHECK(holds_object_bytes(out, 0));
  }
  SECTION("the query is over: a datasource that outlived it is refused, not read")
  {
    io.executor->close();
    auto const late = route->read(host_read_of(0, out));
    CHECK(cancelled(late));
    io.executor.reset();
    auto const later = route->read(host_read_of(0, out));
    CHECK(cancelled(later));
    CHECK(r.backend->issued().empty());
    CHECK(io.handed() == 0);
  }
  SECTION("the session closed under a read: it ends as cancelled")
  {
    session->close();
    auto const late = route->read(host_read_of(0, out));
    REQUIRE(late->wait_for(k_bound));
    CHECK_FALSE(late->result().ok());
    CHECK(r.backend->issued().empty());
  }
}

TEST_CASE("a routed read joins what read-ahead staged, and the interest outlives the read",
          "[io_exec][cpu]")
{
  rig r({.units = 6, .control_units = 1}, 32);
  auto session = r.open(1, 1, 4, 1);
  readahead_driver driver(*r.manager, r.provider, false);
  auto const source = driver.add_source(1, 1);
  std::vector<cio::range> const ranges{{0, 4 * k_block}};
  auto interest = driver.install(source, session, r.source(), ranges, 0);
  interest->publish();
  REQUIRE(driver.run_pass() == 1);
  REQUIRE(eventually([&] { return driver.stats().windows_completed == 1; }));
  REQUIRE(r.backend->issued().size() == 1);

  routed io;
  auto route = io.route(
    session,
    r.provider,
    [&](int, bool) { return std::vector<read_path>{{r.source(), cio::copy_kind::host_to_host}}; },
    nullptr,
    [&] { return interest; });

  // A reader that asks chunk by chunk: the first half, then the rest.
  std::vector<std::uint8_t> head(2 * k_block);
  std::vector<std::uint8_t> tail(2 * k_block);
  auto const first = route->read(host_read_of(0, head));
  REQUIRE(first->wait_for(k_bound));
  REQUIRE(first->result().ok());
  // Staged ahead: copied, not read again.
  CHECK(first->result().windows == 0);
  CHECK(holds_object_bytes(head, 0));
  // The read is over; the split's interest is not -- the reader comes back.
  CHECK_FALSE(interest->retired());

  auto const second = route->read(host_read_of(2 * k_block, tail));
  REQUIRE(second->wait_for(k_bound));
  REQUIRE(second->result().ok());
  CHECK(second->result().windows == 0);
  CHECK(holds_object_bytes(tail, 2 * k_block));
  CHECK(r.backend->issued().size() == 1);
  // Everything staged was consumed: the look-ahead window is free again, and
  // ending the interest is still the split's to do.
  CHECK(r.registry->tracked_extents() == 0);
  CHECK(session->borrow(r.id, 0));
  CHECK_FALSE(interest->retired());
  interest->retire();
}
