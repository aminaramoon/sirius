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

#include "io_exec/manager.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace sirius::io_exec {
namespace detail {

namespace {

using block_list = std::vector<backed_block>;

[[nodiscard]] std::size_t saturating_sub(std::size_t a, std::size_t b) noexcept
{
  return a > b ? a - b : 0;
}

}  // namespace

/// Width and current use of one GPU within a session.
struct gpu_state {
  int numa_node{0};
  /// Simultaneous demand grants this GPU may hold: its admitted workers.
  std::size_t workers{0};
  std::size_t in_use{0};
};

/// The backed windows of a session on one arena.
struct window_pool {
  storage_domain home{};
  std::size_t block_bytes{0};
  std::size_t blocks_per_window{0};
  /// Windows that exist, idle or in use.
  std::size_t demand_total{0};
  std::size_t optional_total{0};
  /// Blocks of this pool an arena other than @c home supplied.
  std::size_t foreign_blocks{0};
  /// Idle windows.  Reserved to the totals, so a return never allocates.
  std::vector<block_list> free_demand;
  std::vector<block_list> free_optional;

  [[nodiscard]] std::size_t window_bytes() const noexcept
  {
    return blocks_per_window * block_bytes;
  }
};

/// A session's share of one transport.
struct transport_share {
  /// The path settled for this query on this transport; never changes.
  bool leased{false};
  /// Whether the share still counts towards guarantees: false once the
  /// session's last source on the transport finished, or the session closed.
  bool active{false};
  bool explicit_wanted{false};
  bool had_sources{false};
  std::size_t sources{0};
  std::size_t wanted{0};
  std::size_t guaranteed{0};
  std::size_t demand_in_use{0};
  std::size_t speculative_in_use{0};
  endpoint_admission admission{};
};

struct session_core {
  std::shared_ptr<manager_core> manager;
  std::uint64_t query{0};

  // Everything below is guarded by manager->mutex.
  admission_request request{};
  bool admitted{false};
  bool closed{false};
  /// No further admission; returned windows go to the allocator, not the pool.
  bool finished{false};
  bool speculation_open{false};
  /// When this session was last granted something, for round-robin fairness.
  std::uint64_t served_tick{0};
  std::map<int, gpu_state> gpus;
  std::map<storage_domain, window_pool> pools;
  std::map<transport_id, transport_share> shares;
  std::vector<std::string> steps;
  std::string refusal;
};

/// One thread waiting for admission.  Lives on that thread's stack.
struct waiter {
  enum class kind : std::uint8_t { demand, execution, protected_op };

  kind what{kind::demand};
  session_core* session{nullptr};
  transport_id transport{};
  int gpu{-1};
  traffic_class traffic{traffic_class::demand};
  std::size_t result_bytes{0};
  std::uint64_t sequence{0};
  bool granted{false};
  bool cancelled{false};
  /// Set with the grant of a demand waiter.
  storage_domain home{};
  std::size_t block_bytes{0};
  block_list window;
  /// The provider's reservation of the unit, set with the grant.
  std::shared_ptr<void> execution;
  /// The budget had a unit for this waiter but the provider did not, in the
  /// current pump.  It is retried when the provider reports a return.
  bool skip{false};
  std::condition_variable_any cv;
};

struct transport_ledger {
  transport_descriptor desc{};
  std::size_t capacity{0};
  std::array<std::size_t, k_traffic_class_count> floor{};
  std::array<std::size_t, k_traffic_class_count> in_use{};
  /// A DISK transport with fewer units than spill and restore floors ask for:
  /// the two then share what there is instead of one starving the other.
  bool shared_protected{false};
  /// Sessions whose share is active here, by query for a deterministic order.
  std::map<std::uint64_t, session_core*> sessions;
};

struct listener_slot {
  std::mutex mutex;
  std::function<void()> fn;
  bool active{true};
};

struct manager_core : std::enable_shared_from_this<manager_core> {
  manager_core(std::shared_ptr<execution_provider> p, manager_config c)
    : provider(std::move(p)), config(c)
  {
    if (!provider) { throw std::invalid_argument("io_exec_manager needs an execution provider"); }
  }

  std::shared_ptr<execution_provider> provider;
  manager_config config;

  mutable std::mutex mutex;
  mutable std::condition_variable_any change_cv;
  std::map<transport_id, transport_ledger> ledgers;
  std::map<std::uint64_t, session_core*> sessions;
  std::list<waiter*> waiters;
  std::uint64_t tick{0};
  std::uint64_t waiter_sequence{0};
  std::size_t metadata_buffer_in_use{0};
  std::size_t metadata_buffer_holders{0};
  /// Blocks checked out, by the arena that ACTUALLY supplied them and by query.
  std::map<storage_domain, std::map<std::uint64_t, std::size_t>> charges;
  capacity_generation generations{};
  bool closed{false};

  std::mutex listeners_mutex;
  std::vector<std::shared_ptr<listener_slot>> listeners;
  /// Keeps the provider telling this manager when execution came back.
  std::shared_ptr<void> provider_subscription;

  /// Subscribe to the provider.  Separate from the constructor because the
  /// callback needs a weak reference to this object.
  void start()
  {
    provider_subscription = provider->on_execution_returned([weak = weak_from_this()] {
      if (auto core = weak.lock()) { core->execution_returned(); }
    });
  }

  /// The provider has units again: whoever was refused for want of one, or is
  /// waiting for a unit that outlived its reservation, gets another turn.
  void execution_returned() noexcept
  {
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    changed_locked(scope, true, false);
    pump_locked();
  }

  /// The provider's reservation for one unit, or null.  Called under the lock.
  [[nodiscard]] std::shared_ptr<void> reserve_locked(transport_id transport,
                                                     traffic_class traffic) noexcept
  {
    try {
      return provider->try_reserve(transport, traffic, 1);
    } catch (...) {
      return {};
    }
  }

  // ---- notification ---------------------------------------------------------

  /// Fires the listeners when it goes out of scope, if anything changed.
  /// Declare it BEFORE the lock it should fire after.
  struct change_scope {
    explicit change_scope(manager_core& c) noexcept : core(c) {}
    ~change_scope()
    {
      if (fire) { core.fire_listeners(); }
    }
    change_scope(change_scope const&)            = delete;
    change_scope& operator=(change_scope const&) = delete;

    manager_core& core;
    bool fire{false};
  };

  void changed_locked(change_scope& scope, bool execution, bool storage) noexcept
  {
    if (execution) { ++generations.execution; }
    if (storage) { ++generations.storage; }
    scope.fire = true;
    change_cv.notify_all();
  }

  void fire_listeners() noexcept
  {
    std::vector<std::shared_ptr<listener_slot>> snapshot;
    try {
      std::lock_guard lock(listeners_mutex);
      snapshot = listeners;
    } catch (...) {
      // Could not copy the list: waiters blocked in wait_for_change were
      // already notified, and a listener re-checks the generation on its own
      // next turn.
      return;
    }
    for (auto const& slot : snapshot) {
      std::lock_guard lock(slot->mutex);
      if (slot->active && slot->fn) { slot->fn(); }
    }
  }

  // ---- storage accounting ---------------------------------------------------

  void charge_locked(std::span<backed_block const> blocks, std::uint64_t query)
  {
    for (auto const& b : blocks) {
      ++charges[b.placement][query];
    }
  }

  void uncharge_locked(std::span<backed_block const> blocks, std::uint64_t query) noexcept
  {
    for (auto const& b : blocks) {
      auto const domain = charges.find(b.placement);
      if (domain == charges.end()) { continue; }
      auto const entry = domain->second.find(query);
      if (entry == domain->second.end()) { continue; }
      if (--entry->second == 0) { domain->second.erase(entry); }
      if (domain->second.empty()) { charges.erase(domain); }
    }
  }

  /// Check out up to @p count blocks of window-capable memory of the kind of
  /// @p domain.  A block of any other kind -- pageable host memory above all --
  /// goes straight back and is not counted.  Called with no lock held.
  std::size_t checked_checkout(storage_domain domain, std::size_t count, block_list& out)
  {
    if (count == 0) { return 0; }
    block_list got;
    got.reserve(count);
    provider->checkout(domain, count, got);
    block_list rejected;
    std::size_t kept = 0;
    for (auto const& b : got) {
      bool const usable = b.data != nullptr && b.placement.kind == domain.kind &&
                          backs_window(b.placement.kind) && kept < count;
      if (usable) {
        out.push_back(b);
        ++kept;
      } else {
        rejected.push_back(b);
      }
    }
    if (!rejected.empty()) { provider->give_back(rejected); }
    return kept;
  }

  // ---- execution accounting -------------------------------------------------

  [[nodiscard]] static std::size_t used_units(transport_ledger const& ledger) noexcept
  {
    std::size_t used = 0;
    for (auto const n : ledger.in_use) {
      used += n;
    }
    return used;
  }

  [[nodiscard]] static std::size_t free_units(transport_ledger const& ledger) noexcept
  {
    return saturating_sub(ledger.capacity, used_units(ledger));
  }

  /// Units reserved for something that is not using them right now: the
  /// protected floors and every session's guarantee, less what each holds.
  /// Anything a caller takes beyond its own protection must leave this many
  /// free.
  [[nodiscard]] static std::size_t protected_headroom(transport_ledger const& ledger,
                                                      session_core const* except = nullptr) noexcept
  {
    std::size_t headroom = 0;
    for (auto const c : {traffic_class::metadata, traffic_class::spill, traffic_class::restore}) {
      headroom += saturating_sub(ledger.floor[index_of(c)], ledger.in_use[index_of(c)]);
    }
    for (auto const& [query, session] : ledger.sessions) {
      if (session == except) { continue; }
      auto const share = session->shares.find(ledger.desc.id);
      if (share == session->shares.end() || !share->second.active) { continue; }
      headroom += saturating_sub(share->second.guaranteed, share->second.demand_in_use);
    }
    return headroom;
  }

  [[nodiscard]] static std::size_t demand_pool(transport_ledger const& ledger) noexcept
  {
    std::size_t floors = 0;
    for (auto const c : {traffic_class::metadata, traffic_class::spill, traffic_class::restore}) {
      floors += ledger.floor[index_of(c)];
    }
    return saturating_sub(ledger.capacity, floors);
  }

  [[nodiscard]] static bool can_take_demand(transport_ledger const& ledger,
                                            session_core const& session,
                                            transport_share const& share) noexcept
  {
    auto const free = free_units(ledger);
    if (free == 0) { return false; }
    // Inside its guarantee a session needs nothing but a free unit: the
    // guarantees add up to no more than the demand pool, and nothing else may
    // dip into their headroom.
    if (share.active && share.demand_in_use < share.guaranteed) { return true; }
    // Beyond it, only what no one's protection needs.
    if (free <= protected_headroom(ledger, &session)) { return false; }
    return !share.active || share.demand_in_use < std::max<std::size_t>(share.wanted, 1);
  }

  [[nodiscard]] static bool can_take_protected(transport_ledger const& ledger,
                                               traffic_class traffic) noexcept
  {
    auto const free = free_units(ledger);
    if (free == 0) { return false; }
    if (ledger.shared_protected && traffic != traffic_class::metadata) {
      auto const general =
        saturating_sub(ledger.capacity, ledger.floor[index_of(traffic_class::metadata)]);
      return ledger.in_use[index_of(traffic_class::spill)] +
               ledger.in_use[index_of(traffic_class::restore)] <
             general;
    }
    if (ledger.in_use[index_of(traffic)] < ledger.floor[index_of(traffic)]) { return true; }
    return free > protected_headroom(ledger);
  }

  [[nodiscard]] bool has_demand_waiter_locked(transport_id transport) const noexcept
  {
    return std::ranges::any_of(waiters, [transport](waiter const* w) {
      return !w->granted && !w->cancelled && w->what != waiter::kind::protected_op &&
             w->transport == transport;
    });
  }

  [[nodiscard]] bool metadata_buffer_fits(std::size_t bytes) const noexcept
  {
    // One request is always admitted: a footer larger than the whole budget
    // waits for the budget to be idle rather than never being readable.
    if (metadata_buffer_holders == 0) { return true; }
    return bytes <= saturating_sub(config.metadata_buffer_bytes, metadata_buffer_in_use);
  }

  /// Share the demand pool of @p ledger among its active sessions: each gets
  /// what it asked for when that fits, otherwise an equal share, and at least
  /// one unit as long as there is one per session.
  void rebalance_locked(transport_ledger& ledger) noexcept
  {
    std::size_t remaining = demand_pool(ledger);
    std::vector<transport_share*> open;
    try {
      open.reserve(ledger.sessions.size());
    } catch (...) {
      // No memory to rebalance: every share keeps the guarantee it has, which
      // was valid for the previous membership and stays within the pool.
      return;
    }
    for (auto const& [query, session] : ledger.sessions) {
      auto const share = session->shares.find(ledger.desc.id);
      if (share == session->shares.end() || !share->second.active) { continue; }
      share->second.guaranteed = 0;
      open.push_back(&share->second);
    }
    while (!open.empty() && remaining > 0) {
      auto const fair    = std::max<std::size_t>(remaining / open.size(), 1);
      bool satisfied_any = false;
      for (auto it = open.begin(); it != open.end() && remaining > 0;) {
        auto const missing = saturating_sub((*it)->wanted, (*it)->guaranteed);
        if (missing <= fair) {
          auto const give = std::min(missing, remaining);
          (*it)->guaranteed += give;
          remaining -= give;
          it            = open.erase(it);
          satisfied_any = true;
        } else {
          ++it;
        }
      }
      if (satisfied_any) { continue; }
      for (auto* share : open) {
        auto const give = std::min(fair, remaining);
        share->guaranteed += give;
        remaining -= give;
        if (remaining == 0) { break; }
      }
      // Whatever is left is less than one unit each: it stays shared.
      if (remaining < open.size()) { break; }
    }
  }

  void apply_capacity_locked(transport_ledger& ledger, transport_capacity capacity) noexcept
  {
    ledger.floor.fill(0);
    ledger.shared_protected = false;
    ledger.capacity         = capacity.units + capacity.control_units;
    if (ledger.desc.role == transport_role::scan) {
      // A driver with its own control pool: that is the metadata capacity.
      // Without one, metadata gets units of its own out of the general ones.
      ledger.floor[index_of(traffic_class::metadata)] =
        capacity.control_units > 0 ? capacity.control_units
                                   : std::min(config.metadata_units, capacity.units);
    } else {
      auto const spill = std::min(config.spill_units, capacity.units);
      ledger.floor[index_of(traffic_class::metadata)] = capacity.control_units;
      ledger.floor[index_of(traffic_class::spill)]    = spill;
      ledger.floor[index_of(traffic_class::restore)] =
        std::min(config.restore_units, capacity.units - spill);
      ledger.shared_protected =
        capacity.units > 0 && config.spill_units + config.restore_units > capacity.units;
    }
    rebalance_locked(ledger);
  }

  /// Units one demand read of @p session can use at once on @p desc: the
  /// operations of the transport's target size that fit one of its windows.
  [[nodiscard]] std::size_t units_per_read_locked(transport_descriptor const& desc,
                                                  session_core const& session) const noexcept
  {
    if (desc.target_operation_bytes == 0) { return 1; }
    std::size_t window = 0;
    for (auto const& [home, pool] : session.pools) {
      if (home.kind == desc.storage) { window = std::max(window, pool.window_bytes()); }
    }
    auto const operations =
      (window + desc.target_operation_bytes - 1) / desc.target_operation_bytes;
    return std::clamp<std::size_t>(
      operations, 1, std::max<std::size_t>(config.max_units_per_read, 1));
  }

  /// Units to ask the provider for on @p ledger, given everything that wants
  /// to run there plus @p extra_demand not yet registered.
  [[nodiscard]] std::size_t desired_units_locked(transport_ledger const& ledger,
                                                 std::size_t extra_demand) const noexcept
  {
    std::size_t demand = extra_demand;
    for (auto const& [query, session] : ledger.sessions) {
      auto const share = session->shares.find(ledger.desc.id);
      if (share != session->shares.end() && share->second.active) {
        // One unit per worker is the guarantee; the rest is what its reads
        // may widen into, asked for so that the driver keeps it for leases.
        demand += share->second.wanted * units_per_read_locked(ledger.desc, *session);
      }
    }
    std::size_t protected_units = 0;
    if (ledger.desc.role == transport_role::scan) {
      protected_units = config.metadata_units;
    } else {
      protected_units = config.spill_units + config.restore_units;
    }
    return protected_units + demand + demand * config.speculative_units_percent / 100;
  }

  // ---- granting -------------------------------------------------------------

  /// Whether @p w could be granted now; with @p commit, take what it needs.
  bool try_grant_locked(waiter& w, bool commit)
  {
    auto const ledger_it = ledgers.find(w.transport);
    if (ledger_it == ledgers.end()) { return false; }
    auto& ledger = ledger_it->second;

    if (w.what == waiter::kind::protected_op) {
      if (!can_take_protected(ledger, w.traffic)) { return false; }
      bool const buffered = w.traffic == traffic_class::metadata;
      if (buffered && !metadata_buffer_fits(w.result_bytes)) { return false; }
      if (commit) {
        w.execution = reserve_locked(w.transport, w.traffic);
        if (!w.execution) { return false; }
        ++ledger.in_use[index_of(w.traffic)];
        if (buffered) {
          metadata_buffer_in_use += w.result_bytes;
          ++metadata_buffer_holders;
        }
      }
      return true;
    }

    auto& session       = *w.session;
    auto const share_it = session.shares.find(w.transport);
    if (share_it == session.shares.end()) { return false; }
    auto& share = share_it->second;
    if (!can_take_demand(ledger, session, share)) { return false; }

    if (w.what == waiter::kind::execution) {
      if (commit) {
        w.execution = reserve_locked(w.transport, traffic_class::demand);
        if (!w.execution) { return false; }
        ++ledger.in_use[index_of(traffic_class::demand)];
        ++share.demand_in_use;
      }
      return true;
    }

    auto const gpu_it  = session.gpus.find(w.gpu);
    auto const pool_it = session.pools.find(w.home);
    if (gpu_it == session.gpus.end() || pool_it == session.pools.end()) { return false; }
    auto& gpu  = gpu_it->second;
    auto& pool = pool_it->second;
    if (gpu.in_use >= gpu.workers || pool.free_demand.empty()) { return false; }
    if (commit) {
      // Execution first, then the window: the two are granted together or
      // not at all, and nothing is held while this waiter stays queued.
      w.execution = reserve_locked(w.transport, traffic_class::demand);
      if (!w.execution) { return false; }
      ++ledger.in_use[index_of(traffic_class::demand)];
      ++share.demand_in_use;
      ++gpu.in_use;
      w.window = std::move(pool.free_demand.back());
      pool.free_demand.pop_back();
      w.block_bytes = pool.block_bytes;
    }
    return true;
  }

  /// Grant every waiter that can be granted, protected operations first, then
  /// the session served longest ago, oldest waiter first within a session.
  void pump_locked() noexcept
  {
    for (auto* w : waiters) {
      w->skip = false;
    }
    for (;;) {
      waiter* best = nullptr;
      for (auto* w : waiters) {
        if (w->granted || w->cancelled || w->skip || !try_grant_locked(*w, false)) { continue; }
        if (best == nullptr) {
          best = w;
          continue;
        }
        bool const w_protected    = w->what == waiter::kind::protected_op;
        bool const best_protected = best->what == waiter::kind::protected_op;
        if (w_protected != best_protected) {
          if (w_protected) { best = w; }
          continue;
        }
        auto const w_tick    = w_protected ? 0 : w->session->served_tick;
        auto const best_tick = best_protected ? 0 : best->session->served_tick;
        if (w_tick < best_tick || (w_tick == best_tick && w->sequence < best->sequence)) {
          best = w;
        }
      }
      if (best == nullptr) { return; }
      if (!try_grant_locked(*best, true)) {
        // The budget has a unit and the provider does not: an operation is
        // still running on a unit whose reservation was dropped, or unleased
        // traffic has not drained below its limit yet.  The provider says
        // when that changes.
        best->skip = true;
        continue;
      }
      best->granted = true;
      if (best->session != nullptr) { best->session->served_tick = ++tick; }
      best->cv.notify_all();
    }
  }

  /// Queue @p w, grant what can be granted, and wait for its turn.
  /// @return whether it was granted; false only when @p wait is false or the
  ///         wait was cancelled.
  bool admit_locked(std::unique_lock<std::mutex>& lock,
                    waiter& w,
                    bool wait,
                    std::stop_token const& stop)
  {
    w.sequence = ++waiter_sequence;
    waiters.push_back(&w);
    auto const self = std::prev(waiters.end());
    pump_locked();
    if (!w.granted && wait) {
      w.cv.wait(lock, stop, [&w] { return w.granted || w.cancelled; });
    }
    waiters.erase(self);
    return w.granted;
  }

  // ---- window pools ---------------------------------------------------------

  /// Take idle windows holding blocks of @p domain away from sessions other
  /// than @p except until @p bytes of that arena are covered: optional
  /// windows, and unless @p optional_only also guaranteed windows above each
  /// pool's minimum of one.  Called with no lock held.
  /// @return bytes of @p domain handed back to the allocator.
  std::size_t release_idle_windows(storage_domain domain,
                                   std::size_t bytes,
                                   session_core const* except,
                                   bool optional_only)
  {
    if (bytes == 0) { return 0; }
    block_list taken;
    std::size_t freed = 0;
    change_scope scope(*this);
    {
      std::lock_guard lock(mutex);
      auto const take_from = [&](session_core& session,
                                 window_pool& pool,
                                 std::vector<block_list>& list,
                                 std::size_t& total,
                                 std::size_t keep) {
        for (auto it = list.begin(); it != list.end() && freed < bytes && total > keep;) {
          auto const on_domain = static_cast<std::size_t>(std::ranges::count_if(
            *it, [&](backed_block const& b) { return b.placement == domain; }));
          if (on_domain == 0) {
            ++it;
            continue;
          }
          freed += on_domain * pool.block_bytes;
          uncharge_locked(*it, session.query);
          pool.foreign_blocks -=
            std::min(pool.foreign_blocks,
                     static_cast<std::size_t>(std::ranges::count_if(
                       *it, [&](backed_block const& b) { return b.placement != pool.home; })));
          taken.insert(taken.end(), it->begin(), it->end());
          it = list.erase(it);
          --total;
        }
      };
      for (auto const& [query, session] : sessions) {
        if (session == except) { continue; }
        for (auto& [home, pool] : session->pools) {
          take_from(*session, pool, pool.free_optional, pool.optional_total, 0);
        }
      }
      if (!optional_only) {
        for (auto const& [query, session] : sessions) {
          if (session == except) { continue; }
          for (auto& [home, pool] : session->pools) {
            take_from(*session, pool, pool.free_demand, pool.demand_total, 1);
          }
        }
      }
    }
    if (taken.empty()) { return 0; }
    provider->give_back(taken);
    {
      std::lock_guard lock(mutex);
      changed_locked(scope, false, true);
    }
    return freed;
  }

  /// What @ref release_idle_windows could return on @p domain right now, by
  /// the same rules: every idle optional window, and idle guaranteed windows
  /// down to one per pool.
  [[nodiscard]] std::size_t relievable_bytes(storage_domain domain, bool optional_only)
  {
    std::lock_guard lock(mutex);
    std::size_t bytes     = 0;
    auto const count_from = [&](window_pool const& pool,
                                std::vector<block_list> const& list,
                                std::size_t total,
                                std::size_t keep) {
      for (auto const& window : list) {
        if (total <= keep) { break; }
        auto const on_domain = static_cast<std::size_t>(std::ranges::count_if(
          window, [&](backed_block const& b) { return b.placement == domain; }));
        if (on_domain == 0) { continue; }
        bytes += on_domain * pool.block_bytes;
        --total;
      }
    };
    for (auto const& [query, session] : sessions) {
      for (auto const& [home, pool] : session->pools) {
        count_from(pool, pool.free_optional, pool.optional_total, 0);
        if (!optional_only) { count_from(pool, pool.free_demand, pool.demand_total, 1); }
      }
    }
    return bytes;
  }

  /// Split @p blocks into windows of @p per_window blocks and add them to
  /// @p pool.  Blocks that do not make a whole window, and everything on a
  /// failure, are left in @p blocks for the caller to give back.
  std::size_t install_locked(session_core& session,
                             window_pool& pool,
                             block_list& blocks,
                             std::size_t per_window,
                             bool optional)
  {
    auto& list        = optional ? pool.free_optional : pool.free_demand;
    auto& total       = optional ? pool.optional_total : pool.demand_total;
    auto const whole  = per_window == 0 ? 0 : blocks.size() / per_window;
    std::size_t added = 0;
    list.reserve(total + whole);
    for (; added < whole; ++added) {
      auto const first = blocks.end() - static_cast<std::ptrdiff_t>(per_window);
      block_list window(first, blocks.end());
      charge_locked(window, session.query);
      pool.foreign_blocks += static_cast<std::size_t>(std::ranges::count_if(
        window, [&](backed_block const& b) { return b.placement != pool.home; }));
      list.push_back(std::move(window));
      blocks.erase(first, blocks.end());
    }
    total += added;
    return added;
  }

  /// Back the pool of @p session on @p home: @p demand_windows guaranteed
  /// windows and @p optional_windows optional ones, taking the steps of the
  /// degrade ladder as they become necessary.  With @p may_degrade false (an
  /// extension) a shortfall just backs fewer windows and leaves what the pool
  /// already has alone.  Called with no lock held.
  /// @return false when the pool ends up without a single guaranteed window.
  bool back_pool(session_core& session,
                 storage_domain home,
                 std::size_t demand_windows,
                 std::size_t optional_windows,
                 bool may_degrade,
                 std::string& failure)
  {
    auto const block_bytes = provider->block_bytes(home);
    if (block_bytes == 0 || !backs_window(home.kind)) {
      failure = "storage arena cannot back a window";
      return false;
    }

    std::size_t per_window  = 0;
    std::size_t min_blocks  = 0;
    std::size_t have_demand = 0;
    bool existing           = false;
    std::vector<std::string> steps;
    {
      std::lock_guard lock(mutex);
      auto const pool = session.pools.find(home);
      existing        = pool != session.pools.end();
      min_blocks =
        std::max<std::size_t>(blocks_for(session.request.min_window_bytes, block_bytes), 1);
      if (existing) {
        per_window  = pool->second.blocks_per_window;
        have_demand = pool->second.demand_total;
      } else {
        per_window = std::max(blocks_for(session.request.window_bytes, block_bytes), min_blocks);
      }
    }

    auto const give_back_all = [this](block_list& blocks) {
      if (!blocks.empty()) { provider->give_back(blocks); }
      blocks.clear();
    };

    block_list demand;
    auto const need = saturating_sub(demand_windows, have_demand) * per_window;
    try {
      checked_checkout(home, need, demand);
      if (demand.size() < need) {
        auto const missing = (need - demand.size()) * block_bytes;
        if (provider->reclaim_surplus(home, missing) > 0) {
          steps.emplace_back("reclaimed eligible surplus");
          checked_checkout(home, need - demand.size(), demand);
        }
      }
      if (demand.size() < need) {
        // Optional windows go before anything guaranteed is cut: this
        // request's are simply not backed, other queries' idle ones return.
        if (optional_windows > 0) { steps.emplace_back("dropped optional windows"); }
        optional_windows   = 0;
        auto const missing = (need - demand.size()) * block_bytes;
        if (release_idle_windows(home, missing, &session, true) > 0) {
          steps.emplace_back("dropped other queries' idle optional windows");
          checked_checkout(home, need - demand.size(), demand);
        }
      }
      if (demand.size() < need && may_degrade && !existing) {
        if (demand.size() >= per_window) {
          steps.emplace_back("reduced admitted width to " +
                             std::to_string(demand.size() / per_window) + " window(s)");
        } else {
          // Not one window: ask the other queries for what they hold idle
          // above their own minimum, then make the window smaller.
          auto const missing = (per_window - demand.size()) * block_bytes;
          if (release_idle_windows(home, missing, &session, false) > 0) {
            steps.emplace_back("shrank other queries towards their minimum");
            checked_checkout(home, per_window - demand.size(), demand);
          }
          if (demand.size() < per_window) {
            if (demand.size() < min_blocks) {
              give_back_all(demand);
              failure =
                "cannot back one window of " + std::to_string(min_blocks * block_bytes) + " bytes";
              return false;
            }
            per_window = demand.size();
            steps.emplace_back("reduced window size to " +
                               std::to_string(per_window * block_bytes) + " bytes");
          }
        }
      }
    } catch (...) {
      give_back_all(demand);
      throw;
    }

    block_list optional;
    bool const whole_demand = demand.size() >= need;
    try {
      std::size_t have_optional = 0;
      {
        std::lock_guard lock(mutex);
        if (auto const pool = session.pools.find(home); pool != session.pools.end()) {
          have_optional = pool->second.optional_total;
        }
      }
      // Optional windows only once every guaranteed one is backed.
      if (whole_demand && optional_windows > have_optional) {
        checked_checkout(home, (optional_windows - have_optional) * per_window, optional);
      }
    } catch (...) {
      give_back_all(optional);
      // Guaranteed windows are still worth installing.
    }

    bool backed = false;
    change_scope scope(*this);
    {
      std::lock_guard lock(mutex);
      if (session.closed || session.finished) {
        failure = "session is no longer admitting";
      } else {
        try {
          auto& pool = session.pools[home];
          if (!existing) {
            pool.home              = home;
            pool.block_bytes       = block_bytes;
            pool.blocks_per_window = per_window;
          }
          install_locked(session, pool, demand, pool.blocks_per_window, false);
          install_locked(session, pool, optional, pool.blocks_per_window, true);
          backed = pool.demand_total > 0;
          if (!backed) {
            session.pools.erase(home);
            failure = "no guaranteed window could be backed";
          }
          session.steps.insert(session.steps.end(), steps.begin(), steps.end());
          changed_locked(scope, false, true);
          pump_locked();
        } catch (...) {
          // Whatever was not installed is still in the two lists below.
          failure = "out of memory recording backed windows";
        }
      }
    }
    // Blocks that did not make a whole window, or were not installed.
    give_back_all(demand);
    give_back_all(optional);
    return backed;
  }

  void uninstall_pools(session_core& session, block_list& out) noexcept
  {
    // Caller holds the mutex.
    for (auto& [home, pool] : session.pools) {
      for (auto* list : {&pool.free_demand, &pool.free_optional}) {
        for (auto& window : *list) {
          uncharge_locked(window, session.query);
          try {
            out.insert(out.end(), window.begin(), window.end());
          } catch (...) {
            // Cannot batch them: hand this window back on its own.  The
            // provider takes no manager lock, so this is safe here.
            provider->give_back(window);
          }
        }
        list->clear();
      }
      // Windows in use are returned to the allocator as they come back.
      pool.demand_total   = 0;
      pool.optional_total = 0;
    }
  }

  // ---- sessions -------------------------------------------------------------

  void admit(session_core& session)
  {
    std::map<storage_domain, std::size_t> demand_by_domain;
    std::string failure;
    {
      std::lock_guard lock(mutex);
      for (auto const& g : session.request.gpus) {
        if (g.workers == 0) { continue; }
        auto& gpu     = session.gpus[g.gpu];
        gpu.numa_node = g.numa_node;
        gpu.workers   = g.workers;
        demand_by_domain[{storage_kind::host_pinned, g.numa_node}] += g.workers;
      }
      if (session.gpus.empty()) {
        session.refusal = "the query names no GPU with a scan worker";
        return;
      }
      if (!session.request.host_windows) {
        session.admitted = true;
        return;
      }
    }
    auto const optional = session.request.lookahead_windows + session.request.overlap_windows;
    for (auto const& [domain, windows] : demand_by_domain) {
      if (back_pool(session, domain, windows, optional, true, failure)) { continue; }
      block_list idle;
      {
        std::lock_guard lock(mutex);
        uninstall_pools(session, idle);
        session.pools.clear();
        session.refusal = "NUMA node " + std::to_string(domain.id) + ": " + failure;
      }
      if (!idle.empty()) { provider->give_back(idle); }
      return;
    }
    std::lock_guard lock(mutex);
    session.admitted = true;
  }

  [[nodiscard]] admission_report report_locked(session_core const& session) const
  {
    admission_report report;
    report.admitted = session.admitted;
    report.steps    = session.steps;
    report.refusal  = session.refusal;
    for (auto const& [home, pool] : session.pools) {
      report.domains.push_back({.domain           = home,
                                .window_bytes     = pool.window_bytes(),
                                .demand_windows   = pool.demand_total,
                                .optional_windows = pool.optional_total,
                                .foreign_blocks   = pool.foreign_blocks});
    }
    return report;
  }

  [[nodiscard]] static std::size_t total_workers(session_core const& session) noexcept
  {
    std::size_t workers = 0;
    for (auto const& [id, gpu] : session.gpus) {
      workers += gpu.workers;
    }
    return workers;
  }

  endpoint_admission warm_endpoint(session_core* session,
                                   context_key const& key,
                                   std::size_t wanted_units)
  {
    auto const desc = provider->describe(key);
    endpoint_admission result;
    result.transport = desc;

    std::string reason;
    std::vector<std::pair<int, std::size_t>> device_pools;
    if (session != nullptr) {
      std::lock_guard lock(mutex);
      if (auto const share = session->shares.find(desc.id); share != session->shares.end()) {
        // The path never changes; the guarantee follows who else is here.
        auto settled             = share->second.admission;
        settled.guaranteed_units = share->second.guaranteed;
        return settled;
      }
      if (session->closed || session->finished) {
        reason = "session is no longer admitting";
      } else if (!session->admitted) {
        reason = "query was not admitted: " + session->refusal;
      } else if (desc.role != transport_role::scan) {
        reason = "not a scan transport";
      } else if (!desc.leased_rx) {
        reason = "backend offers no leased read path";
      } else if (!backs_window(desc.storage)) {
        reason = "backend reads into memory that cannot back a window";
      } else if (desc.storage == storage_kind::device) {
        // Slots are the memory of one GPU.  A driver placed on a GPU reads
        // into that GPU's slots and serves its workers only; one placed
        // nowhere reads into whichever GPU the task names.
        bool served = false;
        for (auto const& [id, gpu] : session->gpus) {
          if (desc.device >= 0 && desc.device != id) { continue; }
          served = true;
          if (!session->pools.contains({storage_kind::device, id})) {
            device_pools.emplace_back(id, gpu.workers);
          }
        }
        if (!served) { reason = "the driver reads into a GPU the query has no worker on"; }
      } else if (session->pools.empty()) {
        reason = "query backs no pinned HOST windows";
      }
    } else if (desc.role == transport_role::scan && !desc.leased_rx) {
      reason = "backend offers no leased read path";
    }

    // A backend that reads straight into device slots gets them per GPU now.
    for (auto const& [gpu, workers] : device_pools) {
      std::string failure;
      if (!back_pool(*session, {storage_kind::device, gpu}, workers, 0, true, failure)) {
        reason = "GPU " + std::to_string(gpu) + ": " + failure;
        break;
      }
    }

    std::size_t wanted = 0;
    std::size_t ask    = 0;
    {
      std::lock_guard lock(mutex);
      auto& ledger = ledgers[desc.id];
      ledger.desc  = desc;
      if (session != nullptr && reason.empty()) {
        // A window smaller than the backend's useful minimum is not a window.
        for (auto const& [home, pool] : session->pools) {
          if (home.kind != desc.storage) { continue; }
          // Another GPU's slots are not this driver's windows.
          if (home.kind == storage_kind::device && desc.device >= 0 && home.id != desc.device) {
            continue;
          }
          if (pool.window_bytes() < desc.min_window_bytes) {
            reason = "backed window is smaller than the backend's minimum";
          }
        }
      }
      std::size_t per_read = 1;
      if (session != nullptr && reason.empty()) {
        wanted   = wanted_units != 0 ? wanted_units : total_workers(*session);
        per_read = units_per_read_locked(desc, *session);
      } else if (session == nullptr) {
        wanted = wanted_units;
      }
      // The session is not on the ledger yet: its own demand is the extra.
      ask = desired_units_locked(ledger, wanted * per_read);
    }

    auto const capacity = provider->warm(desc.id, ask);

    change_scope scope(*this);
    std::lock_guard lock(mutex);
    auto& ledger = ledgers[desc.id];
    apply_capacity_locked(ledger, capacity);
    result.usable_units = ledger.capacity;
    if (session != nullptr) {
      bool leased = reason.empty() && !session->closed && !session->finished;
      if (leased && demand_pool(ledger) < ledger.sessions.size() + 1) {
        leased = false;
        reason = "no execution unit is left to guarantee";
      }
      transport_share share;
      share.leased          = leased;
      share.active          = leased;
      share.explicit_wanted = wanted_units != 0;
      share.wanted          = leased ? wanted : 0;
      auto const inserted   = session->shares.emplace(desc.id, share).first;
      if (leased) {
        ledger.sessions[session->query] = session;
        rebalance_locked(ledger);
      }
      result.path                = leased ? execution_path::leased : execution_path::managed;
      result.guaranteed_units    = inserted->second.guaranteed;
      result.reason              = reason;
      inserted->second.admission = result;
    } else {
      result.reason = reason;
    }
    changed_locked(scope, true, false);
    pump_locked();
    return result;
  }

  admission_report extend(session_core& session, extension_request const& request)
  {
    std::map<storage_domain, std::size_t> demand_by_domain;
    std::size_t optional = 0;
    std::vector<transport_id> rewarm;
    bool host = false;
    {
      std::lock_guard lock(mutex);
      if (!session.admitted || session.closed || session.finished) {
        return report_locked(session);
      }
      for (auto const& g : request.gpus) {
        if (g.workers == 0) { continue; }
        auto& gpu     = session.gpus[g.gpu];
        gpu.numa_node = g.numa_node;
        gpu.workers   = std::max(gpu.workers, g.workers);
      }
      if (request.lookahead_windows) {
        session.request.lookahead_windows = *request.lookahead_windows;
      }
      if (request.overlap_windows) { session.request.overlap_windows = *request.overlap_windows; }
      optional = session.request.lookahead_windows + session.request.overlap_windows;
      host     = session.request.host_windows;
      for (auto const& [id, gpu] : session.gpus) {
        if (host) { demand_by_domain[{storage_kind::host_pinned, gpu.numa_node}] += gpu.workers; }
        if (session.pools.contains({storage_kind::device, id})) {
          demand_by_domain[{storage_kind::device, id}] += gpu.workers;
        }
      }
      // A wider query may hold more units at once on what it already leased.
      auto const workers = total_workers(session);
      for (auto& [id, share] : session.shares) {
        if (!share.active || share.explicit_wanted || share.wanted >= workers) { continue; }
        share.wanted = workers;
        rewarm.push_back(id);
      }
    }
    for (auto const& [domain, windows] : demand_by_domain) {
      std::string failure;
      bool const is_host = domain.kind == storage_kind::host_pinned;
      // A shortfall leaves what the pool already had; nothing to unwind.
      static_cast<void>(
        back_pool(session, domain, windows, is_host ? optional : 0, false, failure));
    }
    for (auto const id : rewarm) {
      std::size_t ask = 0;
      {
        std::lock_guard lock(mutex);
        ask = desired_units_locked(ledgers[id], 0);
      }
      auto const capacity = provider->warm(id, ask);
      change_scope scope(*this);
      std::lock_guard lock(mutex);
      apply_capacity_locked(ledgers[id], capacity);
      changed_locked(scope, true, false);
      pump_locked();
    }
    std::lock_guard lock(mutex);
    return report_locked(session);
  }

  [[nodiscard]] static storage_domain home_for(session_core const& session,
                                               transport_descriptor const& desc,
                                               int gpu) noexcept
  {
    if (desc.storage == storage_kind::device) {
      // A driver placed on a GPU reads into that GPU's slots: for a task of
      // another GPU it has no window, whatever that GPU backed for itself.
      if (desc.device >= 0 && desc.device != gpu) { return {storage_kind::device, -1}; }
      return {storage_kind::device, gpu};
    }
    auto const it = session.gpus.find(gpu);
    return {storage_kind::host_pinned, it == session.gpus.end() ? -1 : it->second.numa_node};
  }

  demand_grant acquire(std::shared_ptr<session_core> const& session,
                       transport_id transport,
                       int gpu,
                       std::stop_token const& stop,
                       bool wait)
  {
    waiter w;
    w.what      = waiter::kind::demand;
    w.session   = session.get();
    w.transport = transport;
    w.gpu       = gpu;
    {
      std::unique_lock lock(mutex);
      if (session->closed || session->finished) {
        throw admission_cancelled("the query's I/O session is closed");
      }
      auto const share  = session->shares.find(transport);
      auto const ledger = ledgers.find(transport);
      if (share == session->shares.end() || !share->second.leased || ledger == ledgers.end()) {
        throw admission_refused("the transport is not leased by this query");
      }
      w.home = home_for(*session, ledger->second.desc, gpu);
      if (!session->gpus.contains(gpu) || !session->pools.contains(w.home)) {
        throw admission_refused("the query has no backed window for this GPU");
      }
      if (!admit_locked(lock, w, wait, stop)) {
        if (!wait) { return {}; }
        throw admission_cancelled(session->closed || session->finished
                                    ? "the query's I/O session closed while waiting"
                                    : "admission was cancelled");
      }
    }
    demand_grant grant;
    try {
      grant._storage =
        std::make_shared<window_lease>(session, w.home, w.block_bytes, std::move(w.window), false);
    } catch (...) {
      // No lease object: put the window and the units back as a release would.
      w.execution.reset();
      undo_demand(*session, transport, gpu, w);
      throw;
    }
    grant._session       = session;
    grant._transport     = transport;
    grant._gpu           = gpu;
    grant._has_execution = true;
    grant._execution     = std::move(w.execution);
    return grant;
  }

  void undo_demand(session_core& session, transport_id transport, int gpu, waiter& w) noexcept
  {
    change_scope scope(*this);
    block_list lost;
    {
      std::lock_guard lock(mutex);
      release_execution_locked(session, transport, traffic_class::demand);
      if (auto const g = session.gpus.find(gpu); g != session.gpus.end() && g->second.in_use > 0) {
        --g->second.in_use;
      }
      lost = restore_window_locked(session, w.home, std::move(w.window), false);
      changed_locked(scope, true, true);
      pump_locked();
    }
    if (!lost.empty()) { provider->give_back(lost); }
  }

  void release_execution_locked(session_core& session,
                                transport_id transport,
                                traffic_class traffic) noexcept
  {
    if (auto const ledger = ledgers.find(transport); ledger != ledgers.end()) {
      auto& in_use = ledger->second.in_use[index_of(traffic)];
      if (in_use > 0) { --in_use; }
    }
    if (auto const share = session.shares.find(transport); share != session.shares.end()) {
      auto& in_use = traffic == traffic_class::demand ? share->second.demand_in_use
                                                      : share->second.speculative_in_use;
      if (in_use > 0) { --in_use; }
    }
  }

  /// Put a window back into its pool.  @return the blocks, when the pool no
  /// longer takes them and they have to go to the allocator instead.
  [[nodiscard]] block_list restore_window_locked(session_core& session,
                                                 storage_domain home,
                                                 block_list&& blocks,
                                                 bool optional) noexcept
  {
    auto const pool = session.pools.find(home);
    if (pool != session.pools.end() && !session.closed && !session.finished &&
        blocks.size() == pool->second.blocks_per_window) {
      auto& list = optional ? pool->second.free_optional : pool->second.free_demand;
      // The lists are reserved to their totals, so this does not allocate.
      if (list.size() < list.capacity()) {
        list.push_back(std::move(blocks));
        return {};
      }
    }
    if (pool != session.pools.end()) {
      auto& total = optional ? pool->second.optional_total : pool->second.demand_total;
      if (total > 0) { --total; }
    }
    uncharge_locked(blocks, session.query);
    return std::move(blocks);
  }

  void return_window(session_core& session,
                     storage_domain home,
                     block_list&& blocks,
                     bool optional) noexcept
  {
    change_scope scope(*this);
    block_list lost;
    {
      std::lock_guard lock(mutex);
      lost = restore_window_locked(session, home, std::move(blocks), optional);
      if (lost.empty()) {
        changed_locked(scope, false, true);
        pump_locked();
      }
    }
    if (lost.empty()) { return; }
    provider->give_back(lost);
    std::lock_guard lock(mutex);
    changed_locked(scope, false, true);
  }

  void release_demand(session_core& session,
                      transport_id transport,
                      int gpu,
                      bool execution,
                      std::size_t widened = 0) noexcept
  {
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    if (execution) { release_execution_locked(session, transport, traffic_class::demand); }
    if (widened != 0) {
      if (auto const ledger = ledgers.find(transport); ledger != ledgers.end()) {
        auto& in_use = ledger->second.in_use[index_of(traffic_class::demand)];
        in_use -= std::min(in_use, widened);
      }
    }
    if (gpu >= 0) {
      if (auto const g = session.gpus.find(gpu); g != session.gpus.end() && g->second.in_use > 0) {
        --g->second.in_use;
      }
    }
    changed_locked(scope, execution, false);
    pump_locked();
  }

  /// Add up to @p extra units to a demand grant's reservation, from what
  /// nothing protected could use.  The base unit of a grant is what a session
  /// is guaranteed; these are surplus, so every guarantee -- the caller's own
  /// unmet one included -- and every protected floor stays free.
  [[nodiscard]] std::size_t widen_demand(session_core& session,
                                         transport_id transport,
                                         std::shared_ptr<void> const& execution,
                                         std::size_t extra) noexcept
  {
    if (extra == 0 || !execution) { return 0; }
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    if (session.closed || closed) { return 0; }
    auto const ledger_it = ledgers.find(transport);
    if (ledger_it == ledgers.end()) { return 0; }
    auto& ledger        = ledger_it->second;
    auto const free     = free_units(ledger);
    auto const headroom = protected_headroom(ledger);
    if (free <= headroom) { return 0; }
    // The provider extends all or nothing, and may have fewer units free than
    // the budget (unleased work holds some): ask for less until it agrees.
    for (auto units = std::min(extra, free - headroom); units != 0; units /= 2) {
      bool extended = false;
      try {
        extended = provider->try_extend(execution, units);
      } catch (...) {
        extended = false;
      }
      if (extended) {
        ledger.in_use[index_of(traffic_class::demand)] += units;
        changed_locked(scope, true, false);
        return units;
      }
    }
    return 0;
  }

  void release_speculative(session_core& session, transport_id transport) noexcept
  {
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    release_execution_locked(session, transport, traffic_class::speculative);
    changed_locked(scope, true, false);
    pump_locked();
  }

  [[nodiscard]] std::shared_ptr<void> reacquire(std::shared_ptr<session_core> const& session,
                                                transport_id transport,
                                                std::stop_token const& stop)
  {
    waiter w;
    w.what      = waiter::kind::execution;
    w.session   = session.get();
    w.transport = transport;
    std::unique_lock lock(mutex);
    if (session->closed) { throw admission_cancelled("the query's I/O session is closed"); }
    if (!admit_locked(lock, w, true, stop)) {
      throw admission_cancelled(session->closed ? "the query's I/O session closed while waiting"
                                                : "admission was cancelled");
    }
    return std::move(w.execution);
  }

  std::shared_ptr<window_lease> extra_window(std::shared_ptr<session_core> const& session,
                                             storage_domain home)
  {
    block_list blocks;
    std::size_t block_bytes = 0;
    {
      std::lock_guard lock(mutex);
      auto const pool = session->pools.find(home);
      if (session->closed || session->finished || pool == session->pools.end() ||
          pool->second.free_optional.empty()) {
        return {};
      }
      blocks = std::move(pool->second.free_optional.back());
      pool->second.free_optional.pop_back();
      block_bytes = pool->second.block_bytes;
    }
    try {
      return std::make_shared<window_lease>(session, home, block_bytes, std::move(blocks), true);
    } catch (...) {
      return_window(*session, home, std::move(blocks), true);
      throw;
    }
  }

  speculative_grant borrow(std::shared_ptr<session_core> const& session,
                           transport_id transport,
                           int gpu)
  {
    block_list blocks;
    storage_domain home{};
    std::size_t block_bytes = 0;
    bool staged             = false;
    std::shared_ptr<void> execution;
    {
      std::lock_guard lock(mutex);
      if (session->closed || session->finished || !session->speculation_open) { return {}; }
      auto const share  = session->shares.find(transport);
      auto const ledger = ledgers.find(transport);
      if (share == session->shares.end() || !share->second.leased || ledger == ledgers.end()) {
        return {};
      }
      auto& l = ledger->second;
      // A background producer never waits for a scan worker to advance it.
      if (!l.desc.independent_speculative_driver) { return {}; }
      // Demand waiting here gets the next unit, whatever freed it.
      if (has_demand_waiter_locked(transport)) { return {}; }
      // Only what no protection could use: never the last unit of a floor or
      // of any session's guarantee, this session's own included.
      if (free_units(l) <= protected_headroom(l)) { return {}; }
      staged = session->request.policy == cache_policy::prefetch;
      if (staged) {
        home            = home_for(*session, l.desc, gpu);
        auto const pool = session->pools.find(home);
        if (pool == session->pools.end() || pool->second.free_optional.empty()) { return {}; }
        execution = reserve_locked(transport, traffic_class::speculative);
        if (!execution) { return {}; }
        blocks = std::move(pool->second.free_optional.back());
        pool->second.free_optional.pop_back();
        block_bytes = pool->second.block_bytes;
      } else {
        execution = reserve_locked(transport, traffic_class::speculative);
        if (!execution) { return {}; }
      }
      ++l.in_use[index_of(traffic_class::speculative)];
      ++share->second.speculative_in_use;
    }
    speculative_grant grant;
    if (staged) {
      try {
        grant._storage =
          std::make_shared<window_lease>(session, home, block_bytes, std::move(blocks), true);
      } catch (...) {
        execution.reset();
        release_speculative(*session, transport);
        return_window(*session, home, std::move(blocks), true);
        throw;
      }
    }
    grant._session       = session;
    grant._transport     = transport;
    grant._has_execution = true;
    grant._execution     = std::move(execution);
    return grant;
  }

  void source_delta(session_core& session, transport_id transport, bool add) noexcept
  {
    bool left = false;
    {
      change_scope scope(*this);
      std::lock_guard lock(mutex);
      auto const share  = session.shares.find(transport);
      auto const ledger = ledgers.find(transport);
      if (share == session.shares.end() || ledger == ledgers.end() || !share->second.leased) {
        return;
      }
      auto& s = share->second;
      if (add) {
        ++s.sources;
        s.had_sources = true;
        if (!s.active && !session.closed && !session.finished) {
          s.active = true;
          if (!s.explicit_wanted) { s.wanted = total_workers(session); }
          try {
            ledger->second.sessions[session.query] = &session;
          } catch (...) {
            s.active = false;
            return;
          }
        }
      } else {
        if (s.sources > 0) { --s.sources; }
        if (s.sources == 0 && s.had_sources && s.active) {
          // The last source here is done: the guarantee goes back to the
          // others, and the driver is told what is still wanted of it.
          s.active     = false;
          s.guaranteed = 0;
          ledger->second.sessions.erase(session.query);
          left = true;
        }
      }
      rebalance_locked(ledger->second);
      changed_locked(scope, true, false);
      pump_locked();
    }
    if (left) { resettle(transport); }
  }

  /// Tell the provider what is still wanted on @p id after a query left it:
  /// what the queries that remain want, or nothing once nobody leases it, so
  /// that capacity kept away from unleased traffic for leases goes back to it.
  /// Called without the lock: the provider may take its own time.
  void resettle(transport_id id) noexcept
  {
    try {
      std::size_t ask = 0;
      {
        std::lock_guard lock(mutex);
        auto const ledger = ledgers.find(id);
        if (ledger == ledgers.end()) { return; }
        ask = ledger->second.sessions.empty() ? 0 : desired_units_locked(ledger->second, 0);
      }
      auto const capacity = provider->warm(id, ask);
      change_scope scope(*this);
      std::lock_guard lock(mutex);
      auto const ledger = ledgers.find(id);
      if (ledger == ledgers.end()) { return; }
      apply_capacity_locked(ledger->second, capacity);
      changed_locked(scope, true, false);
      pump_locked();
    } catch (...) {
      // The transport keeps what it was last told; the next admission settles it.
    }
  }

  /// Stop admitting for @p session and collect its idle storage in @p idle.
  /// With @p unregister the session is also forgotten by the manager.  The
  /// transports the session stopped counting on are appended to @p left.
  void finish_locked(session_core& session,
                     bool unregister,
                     block_list& idle,
                     std::vector<transport_id>& left) noexcept
  {
    if (unregister && !session.closed) {
      session.closed = true;
      sessions.erase(session.query);
    }
    bool const already       = session.finished;
    session.finished         = true;
    session.speculation_open = false;
    for (auto* w : waiters) {
      if (w->session == &session && !w->granted) {
        w->cancelled = true;
        w->cv.notify_all();
      }
    }
    if (already) { return; }
    for (auto& [id, share] : session.shares) {
      if (!share.active) { continue; }
      share.active     = false;
      share.guaranteed = 0;
      if (auto const ledger = ledgers.find(id); ledger != ledgers.end()) {
        ledger->second.sessions.erase(session.query);
        rebalance_locked(ledger->second);
      }
      try {
        left.push_back(id);
      } catch (...) {
        // Not told now; the next admission on the transport settles it.
      }
    }
    uninstall_pools(session, idle);
  }

  void finish(session_core& session, bool unregister) noexcept
  {
    std::vector<transport_id> left;
    {
      change_scope scope(*this);
      block_list idle;
      {
        std::lock_guard lock(mutex);
        if (unregister && session.closed) { return; }
        finish_locked(session, unregister, idle, left);
        changed_locked(scope, true, idle.empty());
        pump_locked();
      }
      if (!idle.empty()) {
        // Storage is announced once the allocator really has the blocks back.
        provider->give_back(idle);
        std::lock_guard lock(mutex);
        changed_locked(scope, false, true);
      }
    }
    for (auto const id : left) {
      resettle(id);
    }
  }

  protected_grant acquire_protected(transport_id transport,
                                    traffic_class traffic,
                                    metadata_kind kind,
                                    std::size_t result_bytes,
                                    std::stop_token const& stop,
                                    bool wait)
  {
    waiter w;
    w.what         = waiter::kind::protected_op;
    w.transport    = transport;
    w.traffic      = traffic;
    w.result_bytes = result_bytes;
    {
      std::unique_lock lock(mutex);
      if (closed) { throw admission_cancelled("the I/O execution manager is shut down"); }
      auto const ledger = ledgers.find(transport);
      if (ledger == ledgers.end()) { throw admission_refused("the transport was never warmed"); }
      bool const disk_traffic =
        traffic == traffic_class::spill || traffic == traffic_class::restore;
      if (disk_traffic != (ledger->second.desc.role == transport_role::disk) &&
          (disk_traffic || ledger->second.floor[index_of(traffic)] == 0)) {
        throw admission_refused("the transport does not carry this kind of traffic");
      }
      if (ledger->second.capacity == 0) {
        throw admission_refused("the transport has no usable execution unit");
      }
      if (!admit_locked(lock, w, wait, stop)) {
        if (!wait) { return {}; }
        throw admission_cancelled(closed ? "the I/O execution manager shut down while waiting"
                                         : "admission was cancelled");
      }
    }
    protected_grant grant;
    grant._core         = shared_from_this();
    grant._transport    = transport;
    grant._class        = traffic;
    grant._metadata     = kind;
    grant._result_bytes = traffic == traffic_class::metadata ? result_bytes : 0;
    grant._has_unit     = true;
    grant._execution    = std::move(w.execution);
    return grant;
  }

  /// Return what a protected grant still holds: its unit when @p unit, and
  /// its place in the metadata buffer budget when @p buffer.
  void release_protected(transport_id transport,
                         traffic_class traffic,
                         std::size_t bytes,
                         bool unit,
                         bool buffer) noexcept
  {
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    if (unit) {
      if (auto const ledger = ledgers.find(transport); ledger != ledgers.end()) {
        auto& in_use = ledger->second.in_use[index_of(traffic)];
        if (in_use > 0) { --in_use; }
      }
    }
    if (buffer && traffic == traffic_class::metadata) {
      metadata_buffer_in_use = saturating_sub(metadata_buffer_in_use, bytes);
      if (metadata_buffer_holders > 0) { --metadata_buffer_holders; }
    }
    changed_locked(scope, true, false);
    pump_locked();
  }

  bool resize_result(std::size_t current, std::size_t bytes) noexcept
  {
    change_scope scope(*this);
    std::lock_guard lock(mutex);
    if (bytes > current) {
      auto const others = saturating_sub(metadata_buffer_in_use, current);
      // The only holder may grow past the budget, as it could have asked for
      // that much to begin with.
      if (metadata_buffer_holders > 1 &&
          bytes > saturating_sub(config.metadata_buffer_bytes, others)) {
        return false;
      }
    }
    metadata_buffer_in_use = saturating_sub(metadata_buffer_in_use, current) + bytes;
    if (bytes < current) {
      changed_locked(scope, true, false);
      pump_locked();
    }
    return true;
  }

  void shutdown() noexcept
  {
    std::vector<transport_id> left;
    {
      change_scope scope(*this);
      block_list idle;
      {
        std::lock_guard lock(mutex);
        if (closed) { return; }
        closed = true;
        for (auto* w : waiters) {
          if (!w->granted) {
            w->cancelled = true;
            w->cv.notify_all();
          }
        }
        for (auto const& [query, session] : sessions) {
          finish_locked(*session, false, idle, left);
        }
        changed_locked(scope, true, idle.empty());
      }
      if (!idle.empty()) {
        provider->give_back(idle);
        std::lock_guard lock(mutex);
        changed_locked(scope, false, true);
      }
    }
    // Nothing leases the drivers any more: unleased traffic gets them back.
    std::ranges::sort(left);
    left.erase(std::unique(left.begin(), left.end()), left.end());
    for (auto const id : left) {
      resettle(id);
    }
  }
};

}  // namespace detail

// ---- window_lease -----------------------------------------------------------

window_lease::window_lease(std::shared_ptr<detail::session_core> session,
                           storage_domain home,
                           std::size_t block_bytes,
                           std::vector<backed_block> blocks,
                           bool optional) noexcept
  : _session(std::move(session)),
    _home(home),
    _block_bytes(block_bytes),
    _blocks(std::move(blocks)),
    _optional(optional)
{
}

window_lease::~window_lease()
{
  if (_session && !_blocks.empty()) {
    _session->manager->return_window(*_session, _home, std::move(_blocks), _optional);
  }
}

// ---- demand_grant -----------------------------------------------------------

demand_grant::demand_grant(demand_grant&& other) noexcept
  : _session(std::move(other._session)),
    _transport(other._transport),
    _gpu(other._gpu),
    _has_execution(std::exchange(other._has_execution, false)),
    _extra_units(std::exchange(other._extra_units, 0)),
    _execution(std::move(other._execution)),
    _storage(std::move(other._storage))
{
  other._session.reset();
}

demand_grant& demand_grant::operator=(demand_grant&& other) noexcept
{
  if (this != &other) {
    release();
    _session       = std::move(other._session);
    _transport     = other._transport;
    _gpu           = other._gpu;
    _has_execution = std::exchange(other._has_execution, false);
    _extra_units   = std::exchange(other._extra_units, 0);
    _execution     = std::move(other._execution);
    _storage       = std::move(other._storage);
    other._session.reset();
  }
  return *this;
}

void demand_grant::release_execution() noexcept
{
  if (!_session || !_has_execution) { return; }
  _has_execution = false;
  // The provider's units first, so that whoever the budget admits next finds
  // them free.
  _execution.reset();
  _session->manager->release_demand(
    *_session, _transport, -1, true, std::exchange(_extra_units, 0));
}

std::size_t demand_grant::try_widen(std::size_t extra)
{
  if (!_session || !_has_execution) { return 0; }
  auto const added = _session->manager->widen_demand(*_session, _transport, _execution, extra);
  _extra_units += added;
  return added;
}

void demand_grant::reacquire_execution(std::stop_token stop)
{
  if (!_session) { throw admission_refused("an empty grant cannot take execution"); }
  if (_has_execution) { return; }
  _execution     = _session->manager->reacquire(_session, _transport, stop);
  _has_execution = true;
}

std::shared_ptr<window_lease> demand_grant::try_extra_window()
{
  if (!_session || !_storage) { return {}; }
  return _session->manager->extra_window(_session, _storage->home());
}

void demand_grant::release() noexcept
{
  if (!_session) { return; }
  auto session = std::move(_session);
  _session.reset();
  _execution.reset();
  session->manager->release_demand(*session,
                                   _transport,
                                   _gpu,
                                   std::exchange(_has_execution, false),
                                   std::exchange(_extra_units, 0));
  // The window goes back when its last reference does, which may be a copy
  // still in flight rather than this grant.
  _storage.reset();
}

// ---- speculative_grant ------------------------------------------------------

speculative_grant::speculative_grant(speculative_grant&& other) noexcept
  : _session(std::move(other._session)),
    _transport(other._transport),
    _has_execution(std::exchange(other._has_execution, false)),
    _execution(std::move(other._execution)),
    _storage(std::move(other._storage))
{
  other._session.reset();
}

speculative_grant& speculative_grant::operator=(speculative_grant&& other) noexcept
{
  if (this != &other) {
    release();
    _session       = std::move(other._session);
    _transport     = other._transport;
    _has_execution = std::exchange(other._has_execution, false);
    _execution     = std::move(other._execution);
    _storage       = std::move(other._storage);
    other._session.reset();
  }
  return *this;
}

void speculative_grant::release_execution() noexcept
{
  if (!_session || !_has_execution) { return; }
  _has_execution = false;
  _execution.reset();
  _session->manager->release_speculative(*_session, _transport);
}

void speculative_grant::release() noexcept
{
  if (!_session) { return; }
  release_execution();
  _session.reset();
  _storage.reset();
}

// ---- protected_grant --------------------------------------------------------

protected_grant::protected_grant(protected_grant&& other) noexcept
  : _core(std::move(other._core)),
    _transport(other._transport),
    _class(other._class),
    _metadata(other._metadata),
    _result_bytes(std::exchange(other._result_bytes, 0)),
    _has_unit(std::exchange(other._has_unit, false)),
    _execution(std::move(other._execution))
{
  other._core.reset();
}

protected_grant& protected_grant::operator=(protected_grant&& other) noexcept
{
  if (this != &other) {
    release();
    _core         = std::move(other._core);
    _transport    = other._transport;
    _class        = other._class;
    _metadata     = other._metadata;
    _result_bytes = std::exchange(other._result_bytes, 0);
    _has_unit     = std::exchange(other._has_unit, false);
    _execution    = std::move(other._execution);
    other._core.reset();
  }
  return *this;
}

bool protected_grant::resize_result(std::size_t bytes) noexcept
{
  if (!_core || _class != traffic_class::metadata) { return false; }
  if (!_core->resize_result(_result_bytes, bytes)) { return false; }
  _result_bytes = bytes;
  return true;
}

void protected_grant::release_execution() noexcept
{
  if (!_core || !std::exchange(_has_unit, false)) { return; }
  // The provider's reservation goes first: the unit must be free on the
  // driver before the ledger offers it to the next operation.
  _execution.reset();
  _core->release_protected(_transport, _class, 0, true, false);
}

void protected_grant::release() noexcept
{
  if (!_core) { return; }
  auto core = std::move(_core);
  _core.reset();
  _execution.reset();
  core->release_protected(
    _transport, _class, std::exchange(_result_bytes, 0), std::exchange(_has_unit, false), true);
}

// ---- query_session ----------------------------------------------------------

query_session::query_session(std::shared_ptr<detail::session_core> core) noexcept
  : _core(std::move(core))
{
}

query_session::~query_session() { close(); }

std::uint64_t query_session::query() const noexcept { return _core->query; }

admission_report query_session::admission() const
{
  std::lock_guard lock(_core->manager->mutex);
  return _core->manager->report_locked(*_core);
}

endpoint_admission query_session::warm_endpoint(context_key const& key, std::size_t wanted_units)
{
  return _core->manager->warm_endpoint(_core.get(), key, wanted_units);
}

window_geometry query_session::geometry(transport_id transport, int gpu) const
{
  std::lock_guard lock(_core->manager->mutex);
  auto const ledger = _core->manager->ledgers.find(transport);
  if (ledger == _core->manager->ledgers.end()) { return {}; }
  auto const pool =
    _core->pools.find(detail::manager_core::home_for(*_core, ledger->second.desc, gpu));
  if (pool == _core->pools.end()) { return {}; }
  return {pool->second.blocks_per_window, pool->second.block_bytes};
}

admission_report query_session::extend(extension_request const& request)
{
  return _core->manager->extend(*_core, request);
}

demand_grant query_session::acquire(transport_id transport, int gpu, std::stop_token stop)
{
  return _core->manager->acquire(_core, transport, gpu, stop, true);
}

demand_grant query_session::try_acquire(transport_id transport, int gpu)
{
  return _core->manager->acquire(_core, transport, gpu, {}, false);
}

speculative_grant query_session::borrow(transport_id transport, int gpu)
{
  return _core->manager->borrow(_core, transport, gpu);
}

void query_session::release_source(transport_id transport)
{
  _core->manager->source_delta(*_core, transport, false);
}

void query_session::add_source(transport_id transport)
{
  _core->manager->source_delta(*_core, transport, true);
}

void query_session::finish_scans() { _core->manager->finish(*_core, false); }

void query_session::close() noexcept { _core->manager->finish(*_core, true); }

bool query_session::closed() const noexcept
{
  std::lock_guard lock(_core->manager->mutex);
  return _core->closed;
}

// ---- io_exec_manager --------------------------------------------------------

io_exec_manager::io_exec_manager(std::shared_ptr<execution_provider> provider,
                                 manager_config config)
  : _core(std::make_shared<detail::manager_core>(std::move(provider), config))
{
  _core->start();
}

io_exec_manager::~io_exec_manager() { shutdown(); }

manager_config const& io_exec_manager::config() const noexcept { return _core->config; }

std::shared_ptr<query_session> io_exec_manager::open_session(admission_request const& request)
{
  auto core     = std::make_shared<detail::session_core>();
  core->manager = _core;
  core->query   = request.query;
  core->request = request;
  if (core->request.window_bytes == 0) { core->request.window_bytes = _core->config.window_bytes; }
  core->speculation_open = request.speculation && speculates(request.policy);
  auto session           = std::make_shared<query_session>(core);
  {
    std::lock_guard lock(_core->mutex);
    if (_core->closed) {
      core->refusal  = "the I/O execution manager is shut down";
      core->closed   = true;
      core->finished = true;
      return session;
    }
    if (!_core->sessions.emplace(request.query, core.get()).second) {
      // The wrapper's destructor must not unregister the session that owns
      // this id.
      core->closed   = true;
      core->finished = true;
      throw std::invalid_argument("the query already has an open I/O session");
    }
  }
  _core->admit(*core);
  return session;
}

endpoint_admission io_exec_manager::warm_transport(context_key const& key, std::size_t wanted_units)
{
  return _core->warm_endpoint(nullptr, key, wanted_units);
}

protected_grant io_exec_manager::acquire_metadata(transport_id transport,
                                                  metadata_kind kind,
                                                  std::size_t result_bytes,
                                                  std::stop_token stop)
{
  return _core->acquire_protected(
    transport, traffic_class::metadata, kind, result_bytes, stop, true);
}

protected_grant io_exec_manager::try_acquire_metadata(transport_id transport,
                                                      metadata_kind kind,
                                                      std::size_t result_bytes)
{
  return _core->acquire_protected(
    transport, traffic_class::metadata, kind, result_bytes, {}, false);
}

protected_grant io_exec_manager::acquire_protected(transport_id transport,
                                                   traffic_class traffic,
                                                   std::stop_token stop)
{
  if (traffic != traffic_class::spill && traffic != traffic_class::restore) {
    throw std::invalid_argument("acquire_protected serves spill and restore traffic only");
  }
  return _core->acquire_protected(transport, traffic, metadata_kind::control, 0, stop, true);
}

void io_exec_manager::shutdown() noexcept { _core->shutdown(); }

std::size_t io_exec_manager::relieve_pressure(storage_domain domain,
                                              std::size_t bytes,
                                              bool optional_only)
{
  return _core->release_idle_windows(domain, bytes, nullptr, optional_only);
}

std::size_t io_exec_manager::relievable_bytes(storage_domain domain, bool optional_only) const
{
  return _core->relievable_bytes(domain, optional_only);
}

capacity_generation io_exec_manager::generation() const noexcept
{
  std::lock_guard lock(_core->mutex);
  return _core->generations;
}

bool io_exec_manager::wait_for_change(capacity_generation seen, std::stop_token stop) const
{
  std::unique_lock lock(_core->mutex);
  return _core->change_cv.wait(
    lock, stop, [&] { return _core->closed || !(_core->generations == seen); });
}

std::shared_ptr<void> io_exec_manager::subscribe(std::function<void()> listener)
{
  auto slot = std::make_shared<detail::listener_slot>();
  slot->fn  = std::move(listener);
  {
    std::lock_guard lock(_core->listeners_mutex);
    _core->listeners.push_back(slot);
  }
  std::weak_ptr<detail::manager_core> weak = _core;
  // The token points at the slot, so that it reads as held; what it owns is
  // the removal below.
  return std::shared_ptr<void>(slot.get(), [slot, weak](void*) {
    {
      // Waits out a call in progress, so the listener is not running once the
      // token is gone.
      std::lock_guard lock(slot->mutex);
      slot->active = false;
      slot->fn     = nullptr;
    }
    if (auto core = weak.lock()) {
      std::lock_guard lock(core->listeners_mutex);
      std::erase(core->listeners, slot);
    }
  });
}

manager_snapshot io_exec_manager::snapshot() const
{
  manager_snapshot out;
  std::lock_guard lock(_core->mutex);
  for (auto const& [id, ledger] : _core->ledgers) {
    transport_usage usage;
    usage.transport = ledger.desc;
    usage.capacity  = ledger.capacity;
    for (std::size_t i = 0; i < k_traffic_class_count; ++i) {
      usage.in_use[i] = ledger.in_use[i];
      usage.floor[i]  = ledger.floor[i];
    }
    usage.waiters =
      static_cast<std::size_t>(std::ranges::count_if(_core->waiters, [&](detail::waiter const* w) {
        return w->transport == id && !w->granted && !w->cancelled;
      }));
    out.transports.push_back(std::move(usage));
  }
  for (auto const& [domain, by_query] : _core->charges) {
    storage_usage usage;
    usage.domain = domain;
    for (auto const& [query, blocks] : by_query) {
      usage.blocks_by_query.emplace_back(query, blocks);
      usage.blocks += blocks;
    }
    out.storage.push_back(std::move(usage));
  }
  out.metadata_buffer_bytes = _core->metadata_buffer_in_use;
  out.sessions              = _core->sessions.size();
  return out;
}

}  // namespace sirius::io_exec
