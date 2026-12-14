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

#include "io_exec/contract_provider.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::io_exec {

namespace {

namespace cio = cucascade::io;

struct transport {
  transport_id id{};
  context_binding binding;
  /// Size of the driver's control pool, as last warmed.  Guarded by the core's mutex.
  std::size_t control_units{0};
  /// The pool the driver came with, before anything was set aside here.
  /// Guarded by the core's mutex.
  std::optional<std::size_t> original_control_units;
  cio::capacity_notifier::subscription returned;
  /// The GPU whose slots the read context reads into, or -1 for a context
  /// that reads into host memory.  Set when the transport is bound.
  int slot_gpu{-1};

  /// The context whose ledger this transport is: both directions of a driver
  /// share one, so either stands for it.
  [[nodiscard]] cio::execution_context* primary() const noexcept
  {
    if (binding.rx) { return binding.rx.get(); }
    return binding.tx.get();
  }
};

using listener      = std::function<void()>;
using listener_list = std::vector<std::shared_ptr<listener>>;

}  // namespace

struct contract_provider::core {
  mutable std::mutex mutex;
  std::uint64_t next_transport{0};
  std::map<context_key, transport_id> by_key;
  /// The driver behind a context, by the identity of its execution-return
  /// notifier, and the role it is bound in.
  std::map<std::pair<void const*, transport_role>, transport_id> by_driver;
  std::map<transport_id, std::shared_ptr<transport>> transports;

  struct arena {
    std::shared_ptr<cio::storage_pool> pool;
    std::function<std::size_t(std::size_t)> reclaim;
  };
  std::map<storage_domain, arena> arenas;
  /// Blocks handed to the manager, by their @c origin.
  std::unordered_map<std::uint32_t, cio::owned_span> held_blocks;
  std::uint32_t next_block{0};

  struct held_lease;
  /// Reservation tokens alive, by address, so a foreign token is never cast.
  std::unordered_map<void const*, held_lease*> leases;

  std::mutex listeners_mutex;
  /// Replaced, never modified, so a notification iterates its own copy.
  std::shared_ptr<listener_list const> listeners;

  void fire() noexcept
  {
    std::shared_ptr<listener_list const> current;
    {
      std::lock_guard lock(listeners_mutex);
      current = listeners;
    }
    if (!current) { return; }
    for (auto const& fn : *current) {
      (*fn)();
    }
  }

  [[nodiscard]] std::shared_ptr<transport> find(transport_id id) const
  {
    std::lock_guard lock(mutex);
    auto const it = transports.find(id);
    return it == transports.end() ? nullptr : it->second;
  }

  /// Where blocks of @p domain come from when no pool was bound for it: for a
  /// GPU, the read context that reads into that GPU's slots.  The slots are
  /// the arena's, shared by every context of the GPU, so any of them will do.
  [[nodiscard]] std::shared_ptr<cio::rx_context> slot_source(storage_domain domain) const
  {
    if (domain.kind != storage_kind::device) { return nullptr; }
    std::lock_guard lock(mutex);
    if (arenas.contains(domain)) { return nullptr; }
    for (auto const& [id, bound] : transports) {
      if (bound->binding.rx && bound->slot_gpu == domain.id) { return bound->binding.rx; }
    }
    return nullptr;
  }
};

namespace {
/// Size of one slot of the device staging @p source reads into, starting its
/// lanes if they are not running yet: a context reports no slots before then.
[[nodiscard]] std::size_t slot_bytes_of(cio::rx_context& source)
{
  auto capacity = source.capacity();
  if (capacity.device_slot_bytes == 0) { capacity = source.warmup(1); }
  return capacity.device_slots == 0 ? 0 : capacity.device_slot_bytes;
}
}  // namespace

/// What a reservation token points at: the lease, and the way back to the
/// provider's index.
struct contract_provider::core::held_lease {
  held_lease(std::shared_ptr<core> c, cio::execution_lease l) noexcept
    : owner(std::move(c)), lease(std::move(l))
  {
  }
  held_lease(held_lease const&)            = delete;
  held_lease& operator=(held_lease const&) = delete;
  ~held_lease()
  {
    {
      std::lock_guard lock(owner->mutex);
      owner->leases.erase(this);
    }
    // Idle units go back now and the ledger says so; a unit still running an
    // operation goes back, and is announced, when that operation ends.
    lease.release();
  }

  std::shared_ptr<core> owner;
  cio::execution_lease lease;
};

contract_provider::contract_provider() : _core(std::make_shared<core>()) {}

contract_provider::~contract_provider() = default;

transport_id contract_provider::bind(context_key const& key, context_binding binding)
{
  cio::execution_context* const primary =
    binding.rx ? static_cast<cio::execution_context*>(binding.rx.get()) : binding.tx.get();
  void const* const driver = primary != nullptr ? &primary->execution_returned() : nullptr;
  // A context that reads into device memory reads into the slots of the GPU it
  // serves; asked before the lock, as the context has locks of its own.
  int slot_gpu = -1;
  if (binding.rx) {
    auto const caps = binding.rx->capabilities();
    if (caps.rx_device && !caps.rx_host) { slot_gpu = binding.rx->capacity().device; }
  }

  std::shared_ptr<transport> created;
  transport_id id{};
  {
    std::lock_guard lock(_core->mutex);
    if (auto const known = _core->by_key.find(key); known != _core->by_key.end()) {
      return known->second;
    }
    if (driver != nullptr) {
      auto const same = _core->by_driver.find({driver, binding.role});
      if (same != _core->by_driver.end()) {
        _core->by_key.emplace(key, same->second);
        return same->second;
      }
    }
    id                = static_cast<transport_id>(++_core->next_transport);
    created           = std::make_shared<transport>();
    created->id       = id;
    created->binding  = std::move(binding);
    created->slot_gpu = slot_gpu;
    _core->transports.emplace(id, created);
    _core->by_key.emplace(key, id);
    if (driver != nullptr) {
      _core->by_driver.emplace(std::pair{driver, created->binding.role}, id);
    }
  }
  if (auto* context = created->primary()) {
    // Whatever returns a unit of this driver -- a lease released, an operation
    // that outlived its lease finishing, unleased work draining -- may be what
    // an admission waiter needs.
    created->returned =
      context->execution_returned().subscribe([weak = std::weak_ptr<core>(_core)](std::uint64_t) {
        if (auto alive = weak.lock()) { alive->fire(); }
      });
  }
  return id;
}

void contract_provider::unbind_backend(std::uintptr_t backend)
{
  // Let go of contexts and subscriptions outside the lock: dropping the last
  // reference to a context may run its teardown.
  std::vector<std::shared_ptr<transport>> dropped;
  {
    std::lock_guard lock(_core->mutex);
    std::vector<transport_id> touched;
    for (auto it = _core->by_key.begin(); it != _core->by_key.end();) {
      if (it->first.backend == backend) {
        touched.push_back(it->second);
        it = _core->by_key.erase(it);
      } else {
        ++it;
      }
    }
    for (auto const id : touched) {
      bool const still_bound =
        std::ranges::any_of(_core->by_key, [id](auto const& entry) { return entry.second == id; });
      if (still_bound) { continue; }
      auto const found = _core->transports.find(id);
      if (found == _core->transports.end()) { continue; }
      std::erase_if(_core->by_driver, [id](auto const& entry) { return entry.second == id; });
      dropped.push_back(std::move(found->second));
      _core->transports.erase(found);
    }
  }
}

void contract_provider::bind_storage(storage_domain domain,
                                     std::shared_ptr<cio::storage_pool> pool,
                                     std::function<std::size_t(std::size_t)> reclaim)
{
  std::lock_guard lock(_core->mutex);
  _core->arenas[domain] = {std::move(pool), std::move(reclaim)};
}

cio::lease_ref contract_provider::lease_of(std::shared_ptr<void> const& token) const
{
  if (!token) { return {}; }
  std::lock_guard lock(_core->mutex);
  auto const it = _core->leases.find(token.get());
  // The token keeps the record alive, so the pointer is valid while we hold it.
  return it == _core->leases.end() ? cio::lease_ref{} : cio::lease_ref{it->second->lease};
}

std::shared_ptr<cio::rx_context> contract_provider::rx_of(transport_id id) const
{
  auto const found = _core->find(id);
  return found ? found->binding.rx : nullptr;
}

std::shared_ptr<cio::tx_context> contract_provider::tx_of(transport_id id) const
{
  auto const found = _core->find(id);
  return found ? found->binding.tx : nullptr;
}

cio::backed_window contract_provider::to_backed_window(std::shared_ptr<window_lease> const& window)
{
  std::vector<cio::owned_span> spans;
  if (!window) { return cio::backed_window{}; }
  spans.reserve(window->blocks().size());
  for (auto const& block : window->blocks()) {
    // The span says where the block ACTUALLY is, which the manager recorded
    // when it was checked out, not the arena the window was asked from.
    spans.emplace_back(reinterpret_cast<std::uint8_t*>(block.data),
                       window->block_bytes(),
                       window,
                       to_contract(block.placement));
  }
  return cio::backed_window{std::move(spans)};
}

transport_descriptor contract_provider::describe(context_key const& key)
{
  std::shared_ptr<transport> found;
  {
    std::lock_guard lock(_core->mutex);
    auto it = _core->by_key.find(key);
    if (it == _core->by_key.end()) {
      // Nothing was bound for this key: it gets an identity of its own and no
      // capability, so the manager keeps the backend on the managed path
      // rather than guaranteeing what nothing can deliver.
      auto const id          = static_cast<transport_id>(++_core->next_transport);
      auto unbound           = std::make_shared<transport>();
      unbound->id            = id;
      unbound->binding.label = key.endpoint.empty() ? "unbound" : key.endpoint;
      _core->transports.emplace(id, std::move(unbound));
      it = _core->by_key.emplace(key, id).first;
    }
    found = _core->transports.at(it->second);
  }

  transport_descriptor d;
  d.id    = found->id;
  d.role  = found->binding.role;
  d.label = found->binding.label;
  if (auto const* primary = found->primary()) {
    // Where the driver really is, as it reports it.
    auto const capacity = primary->capacity();
    d.device            = capacity.device;
    d.numa_node         = capacity.numa_node;
  }
  if (auto const& rx = found->binding.rx) {
    auto const caps = rx->capabilities();
    d.backend       = to_sirius(caps.backend);
    // A leased read path exists only when it is complete: reservations that
    // hold their units, and reads into storage the submitter attached.
    d.leased_rx = caps.leases && (caps.rx_host || caps.rx_device);
    d.storage   = caps.rx_host ? storage_kind::host_pinned : storage_kind::device;
    // A context its owner drives cannot run read-ahead: the producer would
    // wait for a scan worker to turn the ring.
    d.independent_speculative_driver = caps.fixed_driver;
    d.min_window_bytes               = std::max(caps.min_op_bytes, caps.alignment);
    d.target_operation_bytes         = caps.target_op_bytes;
  }
  if (auto const& tx = found->binding.tx) {
    auto const caps = tx->capabilities();
    if (!found->binding.rx) { d.backend = to_sirius(caps.backend); }
    d.leased_tx = caps.leases && (caps.tx_host || caps.tx_device);
  }
  return d;
}

transport_capacity contract_provider::warm(transport_id id, std::size_t wanted_units)
{
  auto const found = _core->find(id);
  if (!found) { return {}; }
  auto* context = found->primary();
  if (context == nullptr) { return {}; }

  auto capacity                = context->warmup(wanted_units);
  std::size_t original_control = 0;
  {
    std::lock_guard lock(_core->mutex);
    if (!found->original_control_units) { found->original_control_units = capacity.control_units; }
    original_control = *found->original_control_units;
  }
  if (wanted_units == 0) {
    // Nobody leases this driver now: unleased traffic gets back every unit
    // that was kept from it, and the metadata pool is the driver's own again.
    static_cast<void>(context->set_protected_units(0));
    auto const restored = context->set_control_units(original_control);
    std::lock_guard lock(_core->mutex);
    found->control_units = restored;
    return {0, restored};
  }
  // Metadata first, before anything is kept for leases: a driver that serves
  // existing callers usually starts with no pool of its own, and metadata
  // would then queue behind the scans admitted here.  Never the driver's last
  // general units, and only as far as idle units allow -- the next warm-up
  // completes a change that could not take full effect.
  if (context->capabilities().leases && capacity.control_units < found->binding.control_units &&
      capacity.units > found->binding.control_units) {
    static_cast<void>(context->set_control_units(found->binding.control_units));
    capacity = context->capacity();
  }
  auto const control = std::min(capacity.control_units, capacity.units);
  auto const general = capacity.units - control;
  // Keep for leases what was asked, less what must stay reachable for unleased
  // traffic.  Only protected units can be guaranteed: any other general unit
  // may be busy with unleased work at the moment a reservation is tried.
  auto const reachable = std::min(general, found->binding.unleased_units);
  auto const in_force  = context->set_protected_units(std::min(wanted_units, general - reachable));
  {
    std::lock_guard lock(_core->mutex);
    found->control_units = control;
  }
  return {in_force, control};
}

std::shared_ptr<void> contract_provider::try_reserve(transport_id id,
                                                     traffic_class traffic,
                                                     std::size_t units)
{
  std::shared_ptr<transport> found;
  std::size_t control = 0;
  {
    std::lock_guard lock(_core->mutex);
    auto const it = _core->transports.find(id);
    if (it == _core->transports.end()) { return {}; }
    found   = it->second;
    control = found->control_units;
  }
  // Spill writes go through the TX side; everything else reads.
  cio::execution_context* context =
    traffic == traffic_class::spill ? static_cast<cio::execution_context*>(found->binding.tx.get())
                                    : found->binding.rx.get();
  if (context == nullptr) { return {}; }

  auto contract_class = to_contract(traffic);
  if (traffic == traffic_class::metadata && control == 0) {
    // A driver with no control pool: the manager set a general unit aside for
    // metadata, and holding it means reserving it exclusively.  A metadata
    // lease would only be a ticket for a pool that does not exist here.
    contract_class = cio::traffic_class::demand;
  }
  auto lease = context->try_acquire({contract_class, units, 0});
  if (!lease) { return {}; }

  auto token = std::make_shared<core::held_lease>(_core, std::move(lease));
  {
    std::lock_guard lock(_core->mutex);
    _core->leases.emplace(token.get(), token.get());
  }
  return token;
}

bool contract_provider::try_extend(std::shared_ptr<void> const& token, std::size_t units)
{
  if (!token || units == 0) { return false; }
  std::lock_guard lock(_core->mutex);
  auto const it = _core->leases.find(token.get());
  // The caller holds the token, so the record is alive; the lock keeps the
  // lease from being read (lease_of) while it grows.
  return it != _core->leases.end() && it->second->lease.try_extend(units);
}

std::shared_ptr<void> contract_provider::on_execution_returned(std::function<void()> fn)
{
  auto entry = std::make_shared<listener>(std::move(fn));
  {
    std::lock_guard lock(_core->listeners_mutex);
    auto next = _core->listeners ? std::make_shared<listener_list>(*_core->listeners)
                                 : std::make_shared<listener_list>();
    next->push_back(entry);
    _core->listeners = std::move(next);
  }
  // The token points at the entry so that it reads as held; dropping it
  // removes the entry from the list.
  return std::shared_ptr<void>(entry.get(), [entry, weak = std::weak_ptr<core>(_core)](void*) {
    auto alive = weak.lock();
    if (!alive) { return; }
    try {
      std::lock_guard lock(alive->listeners_mutex);
      if (!alive->listeners) { return; }
      auto next = std::make_shared<listener_list>();
      for (auto const& other : *alive->listeners) {
        if (other != entry) { next->push_back(other); }
      }
      alive->listeners = std::move(next);
    } catch (...) {
      // Out of memory: the entry stays listed.  Its callback only holds weak
      // references, so calling it late is harmless.
    }
  });
}

std::size_t contract_provider::block_bytes(storage_domain domain) const
{
  if (auto const slots = _core->slot_source(domain)) {
    try {
      return slot_bytes_of(*slots);
    } catch (...) {
      // A driver that cannot start has no slots: the domain backs no window.
      return 0;
    }
  }
  std::lock_guard lock(_core->mutex);
  auto const it = _core->arenas.find(domain);
  return it == _core->arenas.end() || !it->second.pool ? 0 : it->second.pool->block_bytes();
}

std::size_t contract_provider::checkout(storage_domain domain,
                                        std::size_t count,
                                        std::vector<backed_block>& out)
{
  if (count == 0) { return 0; }
  std::vector<cio::owned_span> spans;
  if (auto const slots = _core->slot_source(domain)) {
    // Real slots of the GPU's arena, taken as unleased work takes them: out of
    // what no lease reserved, and from then on out of every other user's reach.
    spans = slots->checkout_slots({}, count);
  } else {
    std::shared_ptr<cio::storage_pool> pool;
    {
      std::lock_guard lock(_core->mutex);
      auto const it = _core->arenas.find(domain);
      if (it == _core->arenas.end()) { return 0; }
      pool = it->second.pool;
    }
    if (!pool) { return 0; }
    spans = pool->checkout(count);
  }
  out.reserve(out.size() + spans.size());
  std::lock_guard lock(_core->mutex);
  _core->held_blocks.reserve(_core->held_blocks.size() + spans.size());
  for (auto& span : spans) {
    auto const origin = _core->next_block++;
    // What the manager accounts is where the pool says the block really is.
    out.push_back({reinterpret_cast<std::byte*>(span.data), to_sirius(span.placement), origin});
    _core->held_blocks.emplace(origin, std::move(span));
  }
  return spans.size();
}

void contract_provider::give_back(std::span<backed_block const> blocks) noexcept
{
  for (auto const& block : blocks) {
    // One at a time: extracting a node allocates nothing, and the block's
    // owner runs -- returning it to its arena and reservation -- unlocked.
    std::unordered_map<std::uint32_t, cio::owned_span>::node_type node;
    {
      std::lock_guard lock(_core->mutex);
      node = _core->held_blocks.extract(block.origin);
    }
  }
}

std::size_t contract_provider::reclaim_surplus(storage_domain domain, std::size_t bytes)
{
  std::function<std::size_t(std::size_t)> reclaim;
  {
    std::lock_guard lock(_core->mutex);
    auto const it = _core->arenas.find(domain);
    if (it == _core->arenas.end()) { return 0; }
    reclaim = it->second.reclaim;
  }
  return reclaim ? reclaim(bytes) : 0;
}

}  // namespace sirius::io_exec
