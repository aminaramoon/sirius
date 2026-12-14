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

// Host-only tests of the I/O execution manager against a scripted provider.
// Nothing here needs a GPU, a CUDA driver or a DuckDB runtime.  Every wait is
// bounded: a test that would hang fails instead.

#include "catch.hpp"
#include "io_exec/fake_provider.hpp"
#include "io_exec/manager.hpp"
#include "io_exec/routing.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <map>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

using namespace sirius::io_exec;
using sirius::io_exec::test::fake_provider;
using namespace std::chrono_literals;

namespace {

constexpr std::size_t k_block  = 4096;
constexpr std::size_t k_window = 4 * k_block;
constexpr auto k_bound         = 10s;

constexpr storage_domain numa0{storage_kind::host_pinned, 0};
constexpr storage_domain numa1{storage_kind::host_pinned, 1};

/// Wait, bounded, until @p pred holds.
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

struct rig {
  std::shared_ptr<fake_provider> provider{std::make_shared<fake_provider>()};
  std::optional<io_exec_manager> manager;

  explicit rig(std::size_t numa0_blocks = 64, std::size_t numa1_blocks = 0)
  {
    provider->add_arena(numa0, {.block_bytes = k_block, .blocks = numa0_blocks});
    if (numa1_blocks != 0) {
      provider->add_arena(numa1, {.block_bytes = k_block, .blocks = numa1_blocks});
    }
  }

  io_exec_manager& mgr(manager_config config = {})
  {
    if (!manager) { manager.emplace(provider, config); }
    return *manager;
  }

  [[nodiscard]] static admission_request request(std::uint64_t query, std::size_t workers = 2)
  {
    admission_request r;
    r.query        = query;
    r.gpus         = {{.gpu = 0, .numa_node = 0, .workers = workers}};
    r.window_bytes = k_window;
    return r;
  }

  [[nodiscard]] std::size_t waiters(transport_id id)
  {
    for (auto const& t : manager->snapshot().transports) {
      if (t.transport.id == id) { return t.waiters; }
    }
    return 0;
  }

  [[nodiscard]] std::size_t in_use(transport_id id, traffic_class c)
  {
    for (auto const& t : manager->snapshot().transports) {
      if (t.transport.id == id) { return t.in_use[index_of(c)]; }
    }
    return 0;
  }

  [[nodiscard]] std::size_t charged(storage_domain d)
  {
    for (auto const& s : manager->snapshot().storage) {
      if (s.domain == d) { return s.blocks; }
    }
    return 0;
  }
};

[[nodiscard]] context_key key(std::string endpoint)
{
  return {.backend = 1, .endpoint = std::move(endpoint)};
}

}  // namespace

TEST_CASE("admission backs every admitted worker's window with real blocks", "[io_exec][cpu]")
{
  rig r(64, 64);
  auto request = rig::request(1);
  request.gpus = {{.gpu = 0, .numa_node = 0, .workers = 2},
                  {.gpu = 1, .numa_node = 1, .workers = 3}};
  auto session = r.mgr().open_session(request);

  auto const report = session->admission();
  REQUIRE(report.admitted);
  REQUIRE(report.domains.size() == 2);
  CHECK(report.domains[0].domain == numa0);
  CHECK(report.domains[0].demand_windows == 2);
  CHECK(report.domains[0].window_bytes == k_window);
  CHECK(report.domains[1].domain == numa1);
  CHECK(report.domains[1].demand_windows == 3);
  CHECK(report.steps.empty());

  // sum(P[g] x W[g]) per NUMA domain, as blocks that really left the allocator.
  CHECK(r.provider->outstanding(numa0) == 2 * 4);
  CHECK(r.provider->outstanding(numa1) == 3 * 4);
  CHECK(r.charged(numa0) == 8);
  CHECK(r.charged(numa1) == 12);

  session->close();
  CHECK(r.provider->outstanding() == 0);
  CHECK(r.manager->snapshot().storage.empty());
}

TEST_CASE("two GPUs on one NUMA node share one arena and keep their own width", "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 8});
  auto request  = rig::request(1);
  request.gpus  = {{.gpu = 0, .numa_node = 0, .workers = 1},
                   {.gpu = 1, .numa_node = 0, .workers = 2}};
  auto session  = r.mgr().open_session(request);

  auto const report = session->admission();
  REQUIRE(report.admitted);
  REQUIRE(report.domains.size() == 1);
  CHECK(report.domains[0].demand_windows == 3);
  CHECK(r.charged(numa0) == 12);
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

  auto a = session->try_acquire(id, 0);
  REQUIRE(a);
  // GPU 0 was admitted one worker: its second task waits although the arena
  // has two idle windows, which are GPU 1's.
  CHECK_FALSE(session->try_acquire(id, 0));
  auto b = session->try_acquire(id, 1);
  auto c = session->try_acquire(id, 1);
  CHECK(b);
  CHECK(c);
  CHECK_FALSE(session->try_acquire(id, 1));
}

TEST_CASE("pageable memory is never counted as a backed window", "[io_exec][cpu]")
{
  auto provider = std::make_shared<fake_provider>();
  provider->add_arena(numa0,
                      {.block_bytes = k_block,
                       .blocks      = 64,
                       .actual      = {storage_kind::host_pageable, 0},
                       .actual_set  = true});
  io_exec_manager manager(provider);
  auto session = manager.open_session(rig::request(1));

  auto const report = session->admission();
  CHECK_FALSE(report.admitted);
  CHECK(report.domains.empty());
  CHECK_FALSE(report.refusal.empty());
  // Every pageable block went straight back; nothing is charged anywhere.
  CHECK(provider->outstanding() == 0);
  CHECK(manager.snapshot().storage.empty());

  auto const id = provider->add_transport("s3", {});
  auto const ep = session->warm_endpoint(key("s3"));
  CHECK(ep.path == execution_path::managed);
  CHECK_THROWS_AS(session->acquire(id, 0), admission_refused);
}

TEST_CASE("a block another NUMA node supplied is charged where it actually is", "[io_exec][cpu]")
{
  auto provider = std::make_shared<fake_provider>();
  provider->add_arena(
    numa0, {.block_bytes = k_block, .blocks = 5, .fallback = numa1, .has_fallback = true});
  provider->add_arena(numa1, {.block_bytes = k_block, .blocks = 64});
  io_exec_manager manager(provider);
  auto session = manager.open_session(rig::request(1));

  auto const report = session->admission();
  REQUIRE(report.admitted);
  REQUIRE(report.domains.size() == 1);
  CHECK(report.domains[0].domain == numa0);
  CHECK(report.domains[0].demand_windows == 2);
  CHECK(report.domains[0].foreign_blocks == 3);

  std::size_t on0 = 0;
  std::size_t on1 = 0;
  for (auto const& s : manager.snapshot().storage) {
    (s.domain == numa0 ? on0 : on1) += s.blocks;
  }
  CHECK(on0 == 5);
  CHECK(on1 == 3);
  CHECK(provider->outstanding(numa1) == 3);

  session->close();
  CHECK(provider->outstanding() == 0);
}

TEST_CASE("admission degrades in the order of the ladder and refuses below one window",
          "[io_exec][cpu]")
{
  SECTION("eligible surplus is reclaimed before anything is cut")
  {
    rig r(16);
    r.provider->set_surplus(numa0, 12);  // an LRU cache holds most of the arena
    auto session      = r.mgr().open_session(rig::request(1, 3));
    auto const report = session->admission();
    REQUIRE(report.admitted);
    CHECK(report.domains[0].demand_windows == 3);
    REQUIRE_FALSE(report.steps.empty());
    CHECK(report.steps.front() == "reclaimed eligible surplus");
    CHECK(r.provider->reclaim_calls() == 1);
  }
  SECTION("optional windows are dropped before guaranteed ones")
  {
    rig r(9);  // two windows and a block
    auto request              = rig::request(1, 2);
    request.lookahead_windows = 2;
    request.policy            = cache_policy::prefetch;
    auto session              = r.mgr().open_session(request);
    auto const report         = session->admission();
    REQUIRE(report.admitted);
    CHECK(report.domains[0].demand_windows == 2);
    CHECK(report.domains[0].optional_windows == 0);
    CHECK(report.steps.empty());  // the guaranteed part needed no step
  }
  SECTION("then the admitted width shrinks")
  {
    rig r(9);
    auto session      = r.mgr().open_session(rig::request(1, 4));
    auto const report = session->admission();
    REQUIRE(report.admitted);
    CHECK(report.domains[0].demand_windows == 2);
    CHECK(report.domains[0].window_bytes == k_window);
    CHECK(r.provider->outstanding() == 8);  // the odd block went back
  }
  SECTION("then the window shrinks, down to the valid minimum")
  {
    rig r(3);
    auto request             = rig::request(1, 4);
    request.min_window_bytes = 2 * k_block;
    auto session             = r.mgr().open_session(request);
    auto const report        = session->admission();
    REQUIRE(report.admitted);
    CHECK(report.domains[0].demand_windows == 1);
    CHECK(report.domains[0].window_bytes == 3 * k_block);
  }
  SECTION("and admission is refused when not one useful window fits")
  {
    rig r(1);
    auto request             = rig::request(1, 4);
    request.min_window_bytes = 2 * k_block;
    auto session             = r.mgr().open_session(request);
    auto const report        = session->admission();
    CHECK_FALSE(report.admitted);
    CHECK_FALSE(report.refusal.empty());
    CHECK(r.provider->outstanding() == 0);
  }
}

TEST_CASE("a second query makes the first give up idle windows above its minimum", "[io_exec][cpu]")
{
  rig r(16);
  auto first = r.mgr().open_session(rig::request(1, 4));
  REQUIRE(first->admission().domains[0].demand_windows == 4);

  auto second       = r.mgr().open_session(rig::request(2, 2));
  auto const report = second->admission();
  REQUIRE(report.admitted);
  CHECK(report.domains[0].demand_windows == 1);
  // The first query kept what the second did not need, and never less than one.
  CHECK(first->admission().domains[0].demand_windows == 3);
  CHECK(r.provider->outstanding() == 16);
}

TEST_CASE("the execution path is settled per query and backend, with a reason", "[io_exec][cpu]")
{
  rig r(64);
  auto const leased = r.provider->add_transport("leased", {.units = 4});
  r.provider->add_transport("unleased", {.leased_rx = false});
  r.provider->add_transport("coarse", {.min_window_bytes = 16 * k_block});
  r.provider->add_transport("tiny", {.units = 1, .control_units = 0});
  auto session = r.mgr().open_session(rig::request(1));

  auto const a = session->warm_endpoint(key("leased"));
  CHECK(a.path == execution_path::leased);
  CHECK(a.guaranteed_units == 2);
  CHECK(a.transport.id == leased);

  auto const b = session->warm_endpoint(key("unleased"));
  CHECK(b.path == execution_path::managed);
  CHECK(b.reason == "backend offers no leased read path");

  auto const c = session->warm_endpoint(key("coarse"));
  CHECK(c.path == execution_path::managed);
  CHECK(c.reason == "backed window is smaller than the backend's minimum");

  // One unit, all of it metadata's: nothing is left to guarantee to a scan.
  auto const d = session->warm_endpoint(key("tiny"));
  CHECK(d.path == execution_path::managed);
  CHECK(d.reason == "no execution unit is left to guarantee");

  // Warming again changes nothing and does not touch the driver again.
  auto const calls = r.provider->warm_calls(leased);
  CHECK(session->warm_endpoint(key("leased")).path == execution_path::leased);
  CHECK(r.provider->warm_calls(leased) == calls);
}

TEST_CASE("read-ahead cannot take the last demand unit", "[io_exec][cpu]")
{
  rig r(64);
  // Three general units and a control unit; the query is guaranteed two.
  auto const id = r.provider->add_transport("s3", {.units = 3, .control_units = 1});
  auto session  = r.mgr().open_session(rig::request(1, 2));
  REQUIRE(session->warm_endpoint(key("s3")).guaranteed_units == 2);

  SECTION("only the unit no guarantee covers can be borrowed")
  {
    auto spare = session->borrow(id, 0);
    REQUIRE(spare);
    CHECK(r.provider->reserved(id, traffic_class::speculative) == 1);
    // Two units are free and two are guaranteed: nothing is spare any more.
    CHECK_FALSE(session->borrow(id, 0));

    // Both guaranteed demand reads start at once while read-ahead holds its unit.
    auto d1 = session->try_acquire(id, 0);
    auto d2 = session->try_acquire(id, 0);
    CHECK(d1);
    CHECK(d2);
    CHECK(r.provider->reserved(id, traffic_class::demand) == 2);
    CHECK(r.in_use(id, traffic_class::speculative) == 1);
  }
  SECTION("with demand saturating its guarantee the spare unit is still only spare")
  {
    auto d1 = session->try_acquire(id, 0);
    auto d2 = session->try_acquire(id, 0);
    REQUIRE((d1 && d2));
    auto spare = session->borrow(id, 0);
    CHECK(spare);
    CHECK_FALSE(session->borrow(id, 0));
  }
  SECTION("a second query's guarantee is as untouchable as the borrower's own")
  {
    auto other = r.mgr().open_session(rig::request(2, 1));
    REQUIRE(other->warm_endpoint(key("s3")).path == execution_path::leased);
    // Three units, three guaranteed across the two queries.
    CHECK_FALSE(session->borrow(id, 0));
    CHECK_FALSE(other->borrow(id, 0));
  }
  SECTION("read-ahead yields to a demand read that is waiting")
  {
    auto d1 = session->try_acquire(id, 0);
    auto d2 = session->try_acquire(id, 0);
    REQUIRE((d1 && d2));
    // Both windows are in use: a third task waits for storage, not execution.
    auto waiting = std::async(std::launch::async, [&] { return session->acquire(id, 0); });
    REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
    CHECK_FALSE(session->borrow(id, 0));
    d1.release();
    REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
    CHECK(waiting.get());
  }
  SECTION("no unit at all beyond the guarantee means no read-ahead")
  {
    r.provider->set_ready_units(id, 2);
    auto other_id = r.provider->add_transport("exact", {.units = 2, .control_units = 1});
    REQUIRE(session->warm_endpoint(key("exact")).guaranteed_units == 2);
    CHECK_FALSE(session->borrow(other_id, 0));
  }
}

TEST_CASE("read-ahead needs a driver of its own and an open speculation", "[io_exec][cpu]")
{
  rig r(64);
  auto const task_driven =
    r.provider->add_transport("ring", {.independent_speculative_driver = false, .units = 8});
  auto const id = r.provider->add_transport("s3", {.units = 8});

  auto session = r.mgr().open_session(rig::request(1, 2));
  REQUIRE(session->warm_endpoint(key("ring")).path == execution_path::leased);
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
  // A background producer must not wait for a scan worker to drive it.
  CHECK_FALSE(session->borrow(task_driven, 0));
  CHECK(session->borrow(id, 0));

  auto request        = rig::request(2, 2);
  request.speculation = false;
  auto quiet          = r.mgr().open_session(request);
  REQUIRE(quiet->warm_endpoint(key("s3")).path == execution_path::leased);
  CHECK_FALSE(quiet->borrow(id, 0));
  // Demand is admitted all the same: the manager exists without read-ahead.
  CHECK(quiet->try_acquire(id, 0));

  session->finish_scans();
  CHECK_FALSE(session->borrow(id, 0));
}

TEST_CASE("metadata keeps capacity for control requests and for ordinary host footer reads",
          "[io_exec][cpu]")
{
  rig r(64);

  SECTION("a driver with a control pool")
  {
    auto const id = r.provider->add_transport("s3", {.units = 3, .control_units = 1});
    auto session  = r.mgr().open_session(rig::request(1, 2));
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

    // Saturate everything a scan can reach: both demand units and the spare.
    auto d1    = session->try_acquire(id, 0);
    auto d2    = session->try_acquire(id, 0);
    auto spare = session->borrow(id, 0);
    REQUIRE((d1 && d2 && spare));
    CHECK(r.provider->reserved(id, traffic_class::demand) == 2);

    // An open (control) starts at once ...
    auto head = r.mgr().try_acquire_metadata(id, metadata_kind::control);
    REQUIRE(head);
    CHECK(head.metadata() == metadata_kind::control);
    head.release();

    // ... and so does an ordinary host read of footer bytes, with its buffer.
    auto footer = r.mgr().try_acquire_metadata(id, metadata_kind::host_read, 64 * 1024);
    REQUIRE(footer);
    CHECK(footer.metadata() == metadata_kind::host_read);
    CHECK(footer.result_bytes() == 64 * 1024);
    CHECK(r.provider->reserved(id, traffic_class::metadata) == 1);
    CHECK(r.manager->snapshot().metadata_buffer_bytes == 64 * 1024);

    // Metadata waits only for other metadata.
    CHECK_FALSE(r.mgr().try_acquire_metadata(id, metadata_kind::control));
    footer.release();
    CHECK(r.mgr().try_acquire_metadata(id, metadata_kind::host_read, 1));
    CHECK(r.manager->snapshot().metadata_buffer_bytes == 0);
  }
  SECTION("a driver without one gets metadata units carved out of its own")
  {
    auto const id = r.provider->add_transport("local", {.units = 3, .control_units = 0});
    auto session  = r.mgr().open_session(rig::request(1, 2));
    auto const ep = session->warm_endpoint(key("local"));
    REQUIRE(ep.path == execution_path::leased);
    CHECK(ep.guaranteed_units == 2);

    auto d1 = session->try_acquire(id, 0);
    auto d2 = session->try_acquire(id, 0);
    REQUIRE((d1 && d2));
    // The third unit is metadata's: neither demand nor read-ahead can have it.
    CHECK_FALSE(session->borrow(id, 0));
    CHECK(r.mgr().try_acquire_metadata(id, metadata_kind::host_read, 4096));
    CHECK(r.mgr().try_acquire_metadata(id, metadata_kind::control));
  }
  SECTION("an endpoint warmed without any query")
  {
    auto const id = r.provider->add_transport("catalog", {.units = 2, .control_units = 1});
    auto const ep = r.mgr().warm_transport(key("catalog"));
    CHECK(ep.path == execution_path::managed);  // no query: nothing to lease to
    CHECK(ep.usable_units == 3);
    // A catalog call still gets protected capacity there.
    CHECK(r.mgr().try_acquire_metadata(id, metadata_kind::control));
  }
}

TEST_CASE("metadata result buffers are budgeted and one request always fits", "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 4, .control_units = 4});
  auto& manager = r.mgr({.metadata_buffer_bytes = 1000});
  REQUIRE(manager.warm_transport(key("s3")).usable_units == 8);

  // Larger than the whole budget, and still admitted: it is the only one.
  auto big = manager.try_acquire_metadata(id, metadata_kind::host_read, 5000);
  REQUIRE(big);
  CHECK_FALSE(manager.try_acquire_metadata(id, metadata_kind::host_read, 10));

  auto waiting = std::async(std::launch::async, [&] {
    return manager.acquire_metadata(id, metadata_kind::host_read, 600);
  });
  REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
  // The real size turned out small: the waiter fits without a release.
  REQUIRE(big.resize_result(300));
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  auto second = waiting.get();
  REQUIRE(second);
  CHECK(manager.snapshot().metadata_buffer_bytes == 900);

  // Growing never waits: it succeeds only when the budget has the room.
  CHECK_FALSE(second.resize_result(5000));
  CHECK(second.result_bytes() == 600);
  CHECK(second.resize_result(700));
  CHECK(manager.snapshot().metadata_buffer_bytes == 1000);
}

TEST_CASE("a metadata grant returns its unit at completion and its buffer when it is dropped",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 3, .control_units = 1});
  auto& manager = r.mgr({.metadata_buffer_bytes = 1000});
  auto session  = manager.open_session(rig::request(1, 2));
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
  // The scans hold everything they can reach: metadata is down to its own unit.
  auto d1    = session->try_acquire(id, 0);
  auto d2    = session->try_acquire(id, 0);
  auto spare = session->borrow(id, 0);
  REQUIRE((d1 && d2 && spare));

  // One metadata unit: a second footer read waits for the first ...
  auto first = manager.try_acquire_metadata(id, metadata_kind::host_read, 400);
  REQUIRE(first);
  CHECK(r.provider->reserved(id, traffic_class::metadata) == 1);
  CHECK_FALSE(manager.try_acquire_metadata(id, metadata_kind::host_read, 400));

  auto waiting = std::async(std::launch::async, [&] {
    return manager.acquire_metadata(id, metadata_kind::host_read, 400);
  });
  REQUIRE(eventually([&] { return r.waiters(id) == 1; }));

  // ... only until its read is off the transport: the footer is still being
  // parsed, and its bytes are still accounted, but the unit has moved on.
  first.release_execution();
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  auto second = waiting.get();
  REQUIRE(second);
  CHECK(first);
  CHECK(first.result_bytes() == 400);
  CHECK(r.provider->reserved(id, traffic_class::metadata) == 1);
  CHECK(manager.snapshot().metadata_buffer_bytes == 800);

  // Returning the unit twice returns it once.
  first.release_execution();
  CHECK_FALSE(manager.try_acquire_metadata(id, metadata_kind::control));
  second.release_execution();
  CHECK(r.provider->reserved(id, traffic_class::metadata) == 0);

  // The buffers still hold the budget: a third footer of 400 bytes waits for
  // one of them, not for a unit.
  CHECK_FALSE(manager.try_acquire_metadata(id, metadata_kind::host_read, 400));
  first.release();
  CHECK(manager.snapshot().metadata_buffer_bytes == 400);
  auto third = manager.try_acquire_metadata(id, metadata_kind::host_read, 400);
  REQUIRE(third);
  second.release();
  third.release();
  CHECK(manager.snapshot().metadata_buffer_bytes == 0);
  CHECK(r.provider->reserved(id, traffic_class::metadata) == 0);
}

TEST_CASE("spill and restore have capacity of their own on the DISK transport", "[io_exec][cpu]")
{
  rig r(64);
  auto const scan = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto const disk = r.provider->add_transport(
    "nvme", {.role = transport_role::disk, .leased_tx = true, .units = 2, .control_units = 0});
  auto& manager = r.mgr();
  REQUIRE(manager.warm_transport(key("nvme")).usable_units == 2);

  auto session = manager.open_session(rig::request(1, 2));
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
  // A DISK context never becomes a scan path.
  CHECK(session->warm_endpoint(key("nvme")).path == execution_path::managed);

  auto d1 = session->try_acquire(scan, 0);
  auto d2 = session->try_acquire(scan, 0);
  REQUIRE((d1 && d2));  // scans saturated

  auto spill = manager.acquire_protected(disk, traffic_class::spill);
  REQUIRE(spill);
  CHECK(r.provider->reserved(disk, traffic_class::spill) == 1);
  // A second spill may not take the unit restore is owed.
  std::stop_source stop;
  auto blocked = std::async(std::launch::async, [&] {
    try {
      return static_cast<bool>(
        manager.acquire_protected(disk, traffic_class::spill, stop.get_token()));
    } catch (admission_cancelled const&) {
      return false;
    }
  });
  REQUIRE(eventually([&] { return r.waiters(disk) == 1; }));
  auto restore = manager.acquire_protected(disk, traffic_class::restore);
  CHECK(restore);
  stop.request_stop();
  REQUIRE(blocked.wait_for(k_bound) == std::future_status::ready);
  CHECK_FALSE(blocked.get());

  CHECK_THROWS_AS(manager.acquire_protected(scan, traffic_class::spill), admission_refused);
  CHECK_THROWS_AS(manager.acquire_protected(disk, traffic_class::demand), std::invalid_argument);
}

TEST_CASE("a DISK transport with one unit shares it between spill and restore", "[io_exec][cpu]")
{
  rig r(64);
  auto const disk = r.provider->add_transport(
    "hdd", {.role = transport_role::disk, .leased_tx = true, .units = 1, .control_units = 0});
  auto& manager = r.mgr();
  REQUIRE(manager.warm_transport(key("hdd")).usable_units == 1);

  auto restore = manager.acquire_protected(disk, traffic_class::restore);
  REQUIRE(restore);
  auto waiting = std::async(std::launch::async,
                            [&] { return manager.acquire_protected(disk, traffic_class::spill); });
  REQUIRE(eventually([&] { return r.waiters(disk) == 1; }));
  restore.release();
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  CHECK(waiting.get());
}

TEST_CASE("execution returns at physical completion, storage when the last reference does",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto session  = r.mgr().open_session(rig::request(1, 1));
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

  auto grant = session->acquire(id, 0);
  REQUIRE(grant);
  REQUIRE(grant.has_execution());
  REQUIRE(grant.execution());
  REQUIRE(grant.storage());
  CHECK(grant.storage()->bytes() == k_window);
  CHECK(grant.storage()->blocks().size() == 4);

  auto const before = r.mgr().generation();
  auto copy_source  = grant.storage();  // a copy in flight keeps the bytes
  grant.release_execution();
  auto const after_execution = r.mgr().generation();
  CHECK(after_execution.execution != before.execution);
  CHECK(after_execution.storage == before.storage);
  CHECK(r.provider->reserved(id, traffic_class::demand) == 0);
  CHECK(r.in_use(id, traffic_class::demand) == 0);
  CHECK_FALSE(grant.execution());

  // The unit is free, the window is not: the next read of this worker waits
  // for storage, and only for storage.
  grant.release();
  CHECK_FALSE(session->try_acquire(id, 0));
  CHECK(r.charged(numa0) == 4);

  copy_source.reset();  // the last copy retired
  CHECK(r.mgr().generation().storage != after_execution.storage);
  auto next = session->try_acquire(id, 0);
  CHECK(next);
}

TEST_CASE("a split larger than one window keeps its window and takes execution again",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto a        = r.mgr().open_session(rig::request(1, 1));
  auto b        = r.mgr().open_session(rig::request(2, 1));
  REQUIRE(a->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(b->warm_endpoint(key("s3")).guaranteed_units == 1);
  // The first query's guarantee followed the second one's arrival.
  REQUIRE(a->warm_endpoint(key("s3")).guaranteed_units == 1);

  auto first = a->acquire(id, 0);
  first.release_execution();  // window 1 read; copies start
  // Between windows the unit is anyone's: the other query takes both.
  auto other  = b->acquire(id, 0);
  auto other2 = b->try_acquire(id, 0);
  CHECK(other);
  CHECK_FALSE(other2);  // b was admitted one worker

  // Query a's unit is still guaranteed: the next window starts without waiting.
  first.reacquire_execution({});
  CHECK(first.has_execution());
  CHECK(first.execution());
  CHECK(r.provider->reserved(id, traffic_class::demand) == 2);

  // And when it has to wait, the wait is cancellable and leaves the window.
  first.release_execution();
  auto hog = a->try_acquire(id, 0);
  CHECK_FALSE(hog);                      // a's only window is first's
  r.provider->set_unleased_busy(id, 1);  // the driver has not caught up
  std::stop_source stop;
  auto waiting = std::async(std::launch::async, [&] {
    try {
      first.reacquire_execution(stop.get_token());
      return true;
    } catch (admission_cancelled const&) {
      return false;
    }
  });
  REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
  stop.request_stop();
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  CHECK_FALSE(waiting.get());
  CHECK_FALSE(first.has_execution());
  CHECK(first.storage());
}

TEST_CASE("a waiter the provider could not serve is granted when the provider says so",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto session  = r.mgr().open_session(rig::request(1, 2));
  REQUIRE(session->warm_endpoint(key("s3")).guaranteed_units == 2);

  // Unleased traffic still runs on both units: the budget has them, the
  // driver does not yet.
  r.provider->set_unleased_busy(id, 2);
  CHECK_FALSE(session->try_acquire(id, 0));
  auto waiting = std::async(std::launch::async, [&] { return session->acquire(id, 0); });
  REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
  CHECK(r.in_use(id, traffic_class::demand) == 0);  // nothing is held while waiting

  r.provider->set_unleased_busy(id, 1);  // one operation finished; the driver notifies
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  CHECK(waiting.get());
}

TEST_CASE("waiting for admission is fair across queries and cancellable", "[io_exec][cpu]")
{
  rig r(64);
  // One demand unit for two queries: neither can be guaranteed it alone.
  auto const id = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto a        = r.mgr().open_session(rig::request(1, 2));
  auto b        = r.mgr().open_session(rig::request(2, 2));
  REQUIRE(a->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(b->warm_endpoint(key("s3")).guaranteed_units == 1);
  // The first query's guarantee followed the second one's arrival.
  REQUIRE(a->warm_endpoint(key("s3")).guaranteed_units == 1);

  auto a1 = a->acquire(id, 0);
  auto b1 = b->acquire(id, 0);
  REQUIRE((a1 && b1));

  SECTION("the query served longest ago goes first")
  {
    std::atomic<int> order{0};
    int a_turn = 0;
    int b_turn = 0;
    // a queues twice before b queues once; b still gets the first free unit
    // after a's turn, instead of a taking both.
    auto wa = std::async(std::launch::async, [&] {
      auto g = a->acquire(id, 0);
      a_turn = ++order;
      return g;
    });
    REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
    auto wb = std::async(std::launch::async, [&] {
      auto g = b->acquire(id, 0);
      b_turn = ++order;
      return g;
    });
    REQUIRE(eventually([&] { return r.waiters(id) == 2; }));
    b1.release();  // b's own guaranteed unit: b's waiter takes it
    REQUIRE(wb.wait_for(k_bound) == std::future_status::ready);
    CHECK(b_turn == 1);
    a1.release();
    REQUIRE(wa.wait_for(k_bound) == std::future_status::ready);
    CHECK(a_turn == 2);
  }
  SECTION("a cancelled wait holds nothing and throws")
  {
    std::stop_source stop;
    auto waiting = std::async(std::launch::async, [&] {
      try {
        static_cast<void>(a->acquire(id, 0, stop.get_token()));
        return false;
      } catch (admission_cancelled const&) {
        return true;
      }
    });
    REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
    stop.request_stop();
    REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
    CHECK(waiting.get());
    CHECK(r.waiters(id) == 0);
    CHECK(r.in_use(id, traffic_class::demand) == 2);
  }
  SECTION("closing the session wakes its waiters")
  {
    auto waiting = std::async(std::launch::async, [&] {
      try {
        static_cast<void>(a->acquire(id, 0));
        return false;
      } catch (admission_cancelled const&) {
        return true;
      }
    });
    REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
    a->close();
    REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
    CHECK(waiting.get());
    CHECK_THROWS_AS(a->acquire(id, 0), admission_cancelled);
  }
  SECTION("shutting the manager down wakes everyone")
  {
    auto waiting = std::async(std::launch::async, [&] {
      try {
        static_cast<void>(b->acquire(id, 0));
        return false;
      } catch (admission_cancelled const&) {
        return true;
      }
    });
    REQUIRE(eventually([&] { return r.waiters(id) == 1; }));
    r.mgr().shutdown();
    REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
    CHECK(waiting.get());
    CHECK_THROWS_AS(r.mgr().acquire_metadata(id), admission_cancelled);
  }
}

TEST_CASE("a finished source returns its guarantee and the transport stays warm", "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 2, .control_units = 1});
  auto a        = r.mgr().open_session(rig::request(1, 2));
  auto b        = r.mgr().open_session(rig::request(2, 2));
  REQUIRE(a->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(b->warm_endpoint(key("s3")).guaranteed_units == 1);
  // The first query's guarantee followed the second one's arrival.
  REQUIRE(a->warm_endpoint(key("s3")).guaranteed_units == 1);

  a->add_source(id);
  a->release_source(id);  // a's last source on this transport is done
  auto b1 = b->try_acquire(id, 0);
  auto b2 = b->try_acquire(id, 0);
  CHECK(b1);
  CHECK(b2);  // b now holds both units
  CHECK(r.provider->warm_calls(id) >= 1);
  CHECK(r.manager->snapshot().transports.size() == 1);
}

TEST_CASE("extension grows the grant and a failed one leaves it intact", "[io_exec][cpu]")
{
  rig r(12);
  auto const id = r.provider->add_transport("s3", {.units = 8});
  auto session  = r.mgr().open_session(rig::request(1, 1));
  REQUIRE(session->warm_endpoint(key("s3")).guaranteed_units == 1);
  REQUIRE(session->admission().domains[0].demand_windows == 1);

  extension_request wider;
  wider.gpus  = {{.gpu = 0, .numa_node = 0, .workers = 3}};
  auto report = session->extend(wider);
  CHECK(report.admitted);
  CHECK(report.domains[0].demand_windows == 3);
  CHECK(r.provider->outstanding() == 12);
  auto g1 = session->try_acquire(id, 0);
  auto g2 = session->try_acquire(id, 0);
  auto g3 = session->try_acquire(id, 0);
  CHECK((g1 && g2 && g3));

  // The arena is empty: asking for more backs nothing more and takes nothing away.
  wider.gpus = {{.gpu = 0, .numa_node = 0, .workers = 6}};
  report     = session->extend(wider);
  CHECK(report.admitted);
  CHECK(report.domains[0].demand_windows == 3);
  CHECK(r.provider->outstanding() == 12);
  CHECK_FALSE(session->try_acquire(id, 0));
}

TEST_CASE("a demand read widens only into capacity nothing protected could use", "[io_exec][cpu]")
{
  rig r(64);
  // 8 units and a control unit for metadata: two queries of two workers each
  // are guaranteed two units apiece, which leaves four units of surplus.
  auto const id = r.provider->add_transport("s3", {.units = 8, .control_units = 1});
  auto first    = r.mgr().open_session(rig::request(1, 2));
  auto second   = r.mgr().open_session(rig::request(2, 2));
  REQUIRE(first->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(second->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(first->warm_endpoint(key("s3")).guaranteed_units == 2);
  REQUIRE(second->warm_endpoint(key("s3")).guaranteed_units == 2);

  auto grant = first->acquire(id, 0);
  REQUIRE(grant.units() == 1);

  SECTION("the surplus is taken, the guarantees are left alone")
  {
    // Free: 7 general units.  Protected: the first query's other worker (1)
    // and the second query's two.  So four can be added, however many are asked.
    CHECK(grant.try_widen(100) == 4);
    CHECK(grant.units() == 5);
    CHECK(r.provider->reserved(id, traffic_class::demand) == 5);
    CHECK(grant.try_widen(1) == 0);

    // Everyone guaranteed still starts at once, read-ahead does not.
    auto other  = first->try_acquire(id, 0);
    auto theirs = second->try_acquire(id, 0);
    auto more   = second->try_acquire(id, 0);
    CHECK(other);
    CHECK(theirs);
    CHECK(more);
    CHECK_FALSE(second->borrow(id, 0));
    auto footer = r.mgr().try_acquire_metadata(id, metadata_kind::host_read, 4096);
    CHECK(footer);

    // The added units go back with the grant's execution, not with its window.
    grant.release_execution();
    CHECK(grant.units() == 0);
    CHECK(r.provider->reserved(id, traffic_class::demand) == 3);
    CHECK(grant.storage() != nullptr);
    auto const usage = r.mgr().snapshot().transports.at(0);
    CHECK(usage.in_use[index_of(traffic_class::demand)] == 3);
  }

  SECTION("a narrower provider is asked for less, and nothing is left counted on refusal")
  {
    // Unleased work holds six general units: with the grant's own, one is left.
    r.provider->set_unleased_busy(id, 6);
    CHECK(grant.try_widen(4) == 1);
    CHECK(grant.units() == 2);
    CHECK(grant.try_widen(4) == 0);
    CHECK(r.provider->reserved(id, traffic_class::demand) == 2);
    grant.release();
    CHECK(r.provider->reserved(id, traffic_class::demand) == 0);
    CHECK(r.mgr().snapshot().transports.at(0).in_use[index_of(traffic_class::demand)] == 0);
  }

  SECTION("execution taken again for the next window starts at one unit")
  {
    REQUIRE(grant.try_widen(2) == 2);
    grant.release_execution();
    grant.reacquire_execution({});
    CHECK(grant.units() == 1);
    CHECK(r.provider->reserved(id, traffic_class::demand) == 1);
  }

  SECTION("an empty or released grant widens nothing")
  {
    demand_grant none;
    CHECK(none.try_widen(3) == 0);
    grant.release();
    CHECK(grant.try_widen(3) == 0);
    CHECK(r.provider->extensions() == 0);
  }
}

TEST_CASE("a task reads through the nearest driver of its backend, and tasks take turns",
          "[io_exec][cpu]")
{
  driver_router router;
  CHECK(router.empty());
  CHECK_FALSE(router.next(0, 0));

  // Two drivers per GPU, as a REST context builds them: GPU 0 on node 0,
  // GPU 1 on node 1.
  router.add({.transport = transport_id{1}, .device = 0, .numa_node = 0});
  router.add({.transport = transport_id{2}, .device = 0, .numa_node = 0});
  router.add({.transport = transport_id{3}, .device = 1, .numa_node = 1});
  router.add({.transport = transport_id{4}, .device = 1, .numa_node = 1});

  SECTION("a GPU's tasks alternate over that GPU's drivers only")
  {
    std::map<transport_id, int> seen;
    for (int i = 0; i < 8; ++i) {
      ++seen[router.next(1, 1)->transport];
    }
    CHECK(seen.size() == 2);
    CHECK(seen[transport_id{3}] == 4);
    CHECK(seen[transport_id{4}] == 4);
  }

  SECTION("a GPU with no driver of its own takes its node's, then anything")
  {
    // GPU 2 shares node 1 with GPU 1.
    auto const on_node = router.nearest(2, 1);
    REQUIRE(on_node.size() == 2);
    CHECK(on_node[0].device == 1);
    // GPU 3 on node 7: nothing is near, so every driver is as good as another.
    CHECK(router.nearest(3, 7).size() == 4);
  }

  SECTION("an unplaced driver is nearer than another GPU's")
  {
    driver_router mixed;
    mixed.add({.transport = transport_id{1}, .device = 0, .numa_node = 0});
    mixed.add({.transport = transport_id{2}, .device = -1, .numa_node = -1});
    mixed.add({.transport = transport_id{3}, .device = -1, .numa_node = 1});
    CHECK(mixed.next(0, 0)->transport == transport_id{1});
    // GPU 1 on node 1: the node's unbound driver, before the unplaced one.
    CHECK(mixed.next(1, 1)->transport == transport_id{3});
    // GPU 2 on node 2: the unplaced driver, before GPU 0's.
    CHECK(mixed.next(2, 2)->transport == transport_id{2});
  }

  SECTION("a driver is asked for its share of the workers that read through it")
  {
    auto const d1 = router.nearest(0, 0)[0];
    auto const d3 = router.nearest(1, 1)[0];
    // Five workers of GPU 0 over its two drivers: three each, so none is left out.
    CHECK(workers_through(router, d1, 0, 0, 5) == 3);
    // GPU 1's workers never go through GPU 0's driver.
    CHECK(workers_through(router, d1, 1, 1, 5) == 0);
    CHECK(workers_through(router, d3, 1, 1, 4) == 2);
    // A GPU with nothing near spreads over all four.
    CHECK(workers_through(router, d1, 3, 7, 8) == 2);
  }

  SECTION("a driver that reads into a GPU's slots is no other GPU's driver, however near")
  {
    // One direct driver per GPU, both GPUs on node 0, as a cuFile context has them.
    driver_router direct;
    direct.add(
      {.transport = transport_id{1}, .device = 0, .numa_node = 0, .storage = storage_kind::device});
    direct.add(
      {.transport = transport_id{2}, .device = 1, .numa_node = 0, .storage = storage_kind::device});
    for (int i = 0; i < 4; ++i) {
      CHECK(direct.next(0, 0)->transport == transport_id{1});
      CHECK(direct.next(1, 0)->transport == transport_id{2});
    }
    // GPU 2 shares the node and gets neither: the bytes would land in
    // another GPU's memory.
    CHECK(direct.nearest(2, 0).empty());
    CHECK_FALSE(direct.next(2, 0));
    CHECK(workers_through(direct, direct.nearest(0, 0)[0], 2, 0, 4) == 0);
    // The host drivers of the same context still take it, as any GPU's.
    driver_router host;
    host.add({.transport = transport_id{3}, .device = 0, .numa_node = 0});
    CHECK(host.next(2, 0)->transport == transport_id{3});
    // A direct driver placed nowhere reads into whichever GPU the task names.
    driver_router unplaced;
    unplaced.add({.transport = transport_id{4}, .storage = storage_kind::device});
    CHECK(unplaced.next(2, 0)->transport == transport_id{4});
  }
}

TEST_CASE("pressure takes idle optional windows, then idle guaranteed ones above the minimum",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id             = r.provider->add_transport("s3", {.units = 8});
  auto request              = rig::request(1, 3);
  request.policy            = cache_policy::prefetch;
  request.lookahead_windows = 2;
  auto session              = r.mgr().open_session(request);
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
  REQUIRE(session->admission().domains[0].optional_windows == 2);
  REQUIRE(r.provider->outstanding() == 20);

  auto busy = session->acquire(id, 0);

  // What could go is known before anything is taken: both optional windows,
  // and the two idle guaranteed ones -- the third is in use.
  CHECK(r.mgr().relievable_bytes(numa0) == 4 * k_window);
  CHECK(r.mgr().relievable_bytes(numa0, true) == 2 * k_window);
  CHECK(r.mgr().relievable_bytes({storage_kind::host_pinned, 1}) == 0);

  // One window's worth: an optional window goes, nothing guaranteed does.
  CHECK(r.mgr().relieve_pressure(numa0, k_window) == k_window);
  auto report = session->admission();
  CHECK(report.domains[0].optional_windows == 1);
  CHECK(report.domains[0].demand_windows == 3);

  // The gentle pass stops at optional windows however much is asked.
  CHECK(r.mgr().relieve_pressure(numa0, 100 * k_window, true) == k_window);
  report = session->admission();
  CHECK(report.domains[0].optional_windows == 0);
  CHECK(report.domains[0].demand_windows == 3);
  CHECK(r.mgr().relievable_bytes(numa0, true) == 0);
  CHECK(r.mgr().relievable_bytes(numa0) == 2 * k_window);

  // Everything that can go: the idle guaranteed windows.  The window in use
  // stays, and the pool keeps a minimum of one.
  CHECK(r.mgr().relieve_pressure(numa0, 100 * k_window) == 2 * k_window);
  report = session->admission();
  CHECK(report.domains[0].optional_windows == 0);
  CHECK(report.domains[0].demand_windows == 1);
  CHECK(r.provider->outstanding() == 4);
  CHECK(busy.storage()->bytes() == k_window);
  CHECK(r.mgr().relievable_bytes(numa0) == 0);
}

TEST_CASE("read-ahead stages into query-owned blocks only under the prefetch policy",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 8});

  SECTION("prefetch: a borrowed grant carries an optional window")
  {
    auto request              = rig::request(1, 1);
    request.policy            = cache_policy::prefetch;
    request.lookahead_windows = 1;
    auto session              = r.mgr().open_session(request);
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

    auto ahead = session->borrow(id, 0);
    REQUIRE(ahead);
    REQUIRE(ahead.storage());
    CHECK(ahead.storage()->optional());
    // The only optional window is out: storage refuses the next borrow, and
    // demand is untouched by it.
    CHECK_FALSE(session->borrow(id, 0));
    CHECK(session->try_acquire(id, 0));
  }
  SECTION("lru: the cache supplies the storage")
  {
    auto session = r.mgr().open_session(rig::request(1, 1));
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
    auto ahead = session->borrow(id, 0);
    REQUIRE(ahead);
    CHECK_FALSE(ahead.storage());
  }
  SECTION("no pinned cache: nothing is staged ahead")
  {
    auto request   = rig::request(1, 1);
    request.policy = cache_policy::none;
    auto session   = r.mgr().open_session(request);
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
    CHECK_FALSE(session->borrow(id, 0));
    CHECK(session->try_acquire(id, 0));  // demand does not depend on the cache
  }
}

TEST_CASE("nothing stays charged after a query drains", "[io_exec][cpu]")
{
  rig r(64);
  auto const id             = r.provider->add_transport("s3", {.units = 8});
  auto request              = rig::request(1, 2);
  request.policy            = cache_policy::prefetch;
  request.lookahead_windows = 1;
  request.overlap_windows   = 1;
  auto session              = r.mgr().open_session(request);
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

  auto demand = session->acquire(id, 0);
  auto extra  = demand.try_extra_window();
  auto ahead  = session->borrow(id, 0);
  REQUIRE((demand && extra && ahead));
  auto copy_source = demand.storage();
  REQUIRE(r.provider->outstanding() == 16);

  session->finish_scans();
  // Idle windows went back at once; the three in use are still charged.
  CHECK(r.provider->outstanding() == 12);
  CHECK(r.charged(numa0) == 12);

  demand.release();
  ahead.release();
  extra.reset();
  CHECK(r.provider->outstanding() == 4);  // one copy still reads its source
  copy_source.reset();

  CHECK(r.provider->outstanding() == 0);
  auto const snapshot = r.manager->snapshot();
  CHECK(snapshot.storage.empty());
  for (auto const& t : snapshot.transports) {
    for (std::size_t i = 0; i < k_traffic_class_count; ++i) {
      CHECK(t.in_use[i] == 0);
    }
  }
  CHECK(r.provider->reserved(id, traffic_class::demand) == 0);
  CHECK(r.provider->reserved(id, traffic_class::speculative) == 0);
  session->close();
  CHECK(r.manager->snapshot().sessions == 0);
}

TEST_CASE("grants and windows may outlive the manager object", "[io_exec][cpu]")
{
  auto provider = std::make_shared<fake_provider>();
  provider->add_arena(numa0, {.block_bytes = k_block, .blocks = 16});
  auto const id = provider->add_transport("s3", {.units = 4});

  demand_grant grant;
  std::shared_ptr<query_session> session;
  {
    io_exec_manager manager(provider);
    session = manager.open_session(rig::request(1, 1));
    REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);
    grant = session->acquire(id, 0);
    REQUIRE(grant);
  }
  // The manager object is gone; what it granted is still valid memory.
  CHECK(provider->outstanding() == 4);
  CHECK(grant.storage()->blocks().front().data != nullptr);
  grant.release();
  CHECK(provider->outstanding() == 0);
  CHECK(provider->reserved(id, traffic_class::demand) == 0);
  session.reset();
}

TEST_CASE("capacity changes reach listeners without a lock and stop with the token",
          "[io_exec][cpu]")
{
  rig r(64);
  auto const id = r.provider->add_transport("s3", {.units = 4});
  auto session  = r.mgr().open_session(rig::request(1, 1));
  REQUIRE(session->warm_endpoint(key("s3")).path == execution_path::leased);

  std::atomic<int> calls{0};
  auto token = r.mgr().subscribe([&] {
    // Calling back into the manager must be safe from a listener.
    static_cast<void>(r.manager->generation());
    ++calls;
  });

  auto const seen = r.mgr().generation();
  auto grant      = session->acquire(id, 0);
  auto const base = calls.load();
  grant.release();
  CHECK(calls.load() > base);
  CHECK_FALSE(r.mgr().generation() == seen);
  // A waiter that recorded the generation before the release cannot miss it.
  CHECK(r.mgr().wait_for_change(seen, {}));

  token.reset();
  auto const after = calls.load();
  auto again       = session->acquire(id, 0);
  again.release();
  CHECK(calls.load() == after);

  // And a wait with nothing to wait for ends when it is told to stop.
  std::stop_source stop;
  auto const now = r.mgr().generation();
  auto waiting   = std::async(std::launch::async,
                            [&] { return r.manager->wait_for_change(now, stop.get_token()); });
  stop.request_stop();
  REQUIRE(waiting.wait_for(k_bound) == std::future_status::ready);
  CHECK_FALSE(waiting.get());
}

TEST_CASE("a query id is open at most once", "[io_exec][cpu]")
{
  rig r(64);
  auto first = r.mgr().open_session(rig::request(7, 1));
  CHECK_THROWS_AS(r.mgr().open_session(rig::request(7, 1)), std::invalid_argument);
  CHECK(r.manager->snapshot().sessions == 1);  // the failed open did not evict it
  first->close();
  CHECK(r.mgr().open_session(rig::request(7, 1))->admission().admitted);
}
