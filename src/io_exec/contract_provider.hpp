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

#include "io_exec/manager.hpp"
#include "io_exec/provider.hpp"

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/ledger.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/execution/types.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

/// The provider over cuCascade's I/O execution contract.
///
/// This is the only place where Sirius' admission vocabulary meets the
/// contract's.  The two sets of enumerations look alike and are deliberately
/// never cast into each other: every value is mapped by what it means, in the
/// functions below, so that a reordering on either side cannot silently change
/// what Sirius accounts.
///
/// It depends only on the header-only part of the contract (no CUDA, cuDF or
/// RMM header), so it builds and runs in the host-only tests against
/// cuCascade's own fake backend.
namespace sirius::io_exec {

/// The Sirius name of a contract backend.
[[nodiscard]] constexpr transport_backend to_sirius(cucascade::io::execution_backend b) noexcept
{
  switch (b) {
    case cucascade::io::execution_backend::fake: return transport_backend::fake;
    case cucascade::io::execution_backend::uring: return transport_backend::uring;
    case cucascade::io::execution_backend::rest: return transport_backend::rest;
    case cucascade::io::execution_backend::cufile: return transport_backend::cufile;
    case cucascade::io::execution_backend::s3rdma: return transport_backend::s3rdma;
  }
  return transport_backend::fake;
}

/// The contract's class for a Sirius traffic class.  Sirius never issues the
/// contract's @c legacy class: that is what unleased, managed traffic is.
[[nodiscard]] constexpr cucascade::io::traffic_class to_contract(traffic_class c) noexcept
{
  switch (c) {
    case traffic_class::metadata: return cucascade::io::traffic_class::metadata;
    case traffic_class::demand: return cucascade::io::traffic_class::demand;
    case traffic_class::speculative: return cucascade::io::traffic_class::speculative;
    case traffic_class::spill: return cucascade::io::traffic_class::spill;
    case traffic_class::restore: return cucascade::io::traffic_class::restore;
  }
  return cucascade::io::traffic_class::demand;
}

/// Where a span actually is, as a Sirius storage arena: the real memory kind,
/// and the real NUMA node (host) or GPU (device) -- not the one asked for.
[[nodiscard]] constexpr storage_domain to_sirius(cucascade::io::storage_placement const& p) noexcept
{
  switch (p.kind) {
    case cucascade::io::storage_kind::host_pinned: return {storage_kind::host_pinned, p.numa_node};
    case cucascade::io::storage_kind::host_pageable:
      return {storage_kind::host_pageable, p.numa_node};
    case cucascade::io::storage_kind::device: return {storage_kind::device, p.device};
  }
  return {storage_kind::host_pageable, -1};
}

/// The contract's placement of a Sirius storage arena.
[[nodiscard]] constexpr cucascade::io::storage_placement to_contract(storage_domain d) noexcept
{
  switch (d.kind) {
    case storage_kind::host_pinned: return {cucascade::io::storage_kind::host_pinned, d.id, -1};
    case storage_kind::host_pageable: return {cucascade::io::storage_kind::host_pageable, d.id, -1};
    case storage_kind::device: return {cucascade::io::storage_kind::device, -1, d.id};
  }
  return {cucascade::io::storage_kind::host_pageable, -1, -1};
}

/// The contexts of one physical driver, as Sirius resolved them for a key.
struct context_binding {
  /// Reads.  Null when the backend has no context of the contract yet: the
  /// transport is then described without a leased path and stays managed.
  std::shared_ptr<cucascade::io::rx_context> rx;
  /// Writes (spill), for a DISK-tier context.
  std::shared_ptr<cucascade::io::tx_context> tx;
  transport_role role{transport_role::scan};
  std::string label;
  /// General units left within reach of unleased traffic.  The rest are kept
  /// for leases, so a managed query's backlog can never hold what an admitted
  /// query was guaranteed -- and one unit stays so that the managed path, which
  /// other queries may still be on, never stops altogether.
  std::size_t unleased_units{1};
  /// Units set aside for metadata while the transport is leased, when the
  /// driver came with fewer (@c execution_context::set_control_units): control
  /// calls and ordinary host reads of footer bytes then wait only for other
  /// metadata, never for the scans admitted here.  The driver's own pool size
  /// is restored once nobody leases it.  0 leaves the driver's pool as it is.
  std::size_t control_units{1};
};

class contract_provider final : public execution_provider {
 public:
  contract_provider();
  ~contract_provider() override;
  contract_provider(contract_provider const&)            = delete;
  contract_provider& operator=(contract_provider const&) = delete;

  /// Say what @p key resolves to.  Keys whose contexts are the same driver in
  /// the same role share one transport, and so one ledger.  Binding a key
  /// again replaces nothing: the first binding stands.
  transport_id bind(context_key const& key, context_binding binding);

  /// Forget every key of @p backend (see @ref context_key::backend), and each
  /// transport no key resolves to any more: its contexts are let go and its
  /// keys describe themselves as unbound again.  For a backend context that
  /// was retired; reservations still held keep their own units until dropped.
  void unbind_backend(std::uintptr_t backend);

  /// Say where blocks of @p domain come from, and who can be asked to give
  /// surplus back (the pinned caches that draw on the same arena).
  ///
  /// A GPU's device slots need no binding: where none was made, blocks of
  /// `{device, gpu}` are slots checked out through a bound read context that
  /// reads into that GPU's memory (`checkout_slots`), sized as that context
  /// reports them.  They are real slots of the arena every user of the GPU
  /// shares, so a slot backing a window is out of reach of all of them.
  void bind_storage(storage_domain domain,
                    std::shared_ptr<cucascade::io::storage_pool> pool,
                    std::function<std::size_t(std::size_t bytes)> reclaim = {});

  /// The lease behind a reservation token this provider handed out; an empty
  /// reference for a null token or one of another provider.
  [[nodiscard]] cucascade::io::lease_ref lease_of(std::shared_ptr<void> const& token) const;

  [[nodiscard]] std::shared_ptr<cucascade::io::rx_context> rx_of(transport_id id) const;
  [[nodiscard]] std::shared_ptr<cucascade::io::tx_context> tx_of(transport_id id) const;

  /// The blocks of @p window as a contract window.  Every span keeps
  /// @p window alive, so the window returns to its query's pool only when the
  /// last extent, pin and copy that reads it is gone.
  [[nodiscard]] static cucascade::io::backed_window to_backed_window(
    std::shared_ptr<window_lease> const& window);

  // ---- execution_provider --------------------------------------------------

  [[nodiscard]] transport_descriptor describe(context_key const& key) override;
  [[nodiscard]] transport_capacity warm(transport_id id, std::size_t wanted_units) override;
  [[nodiscard]] std::shared_ptr<void> try_reserve(transport_id id,
                                                  traffic_class traffic,
                                                  std::size_t units) override;
  [[nodiscard]] bool try_extend(std::shared_ptr<void> const& token, std::size_t units) override;
  [[nodiscard]] std::shared_ptr<void> on_execution_returned(std::function<void()> fn) override;
  [[nodiscard]] std::size_t block_bytes(storage_domain domain) const override;
  std::size_t checkout(storage_domain domain,
                       std::size_t count,
                       std::vector<backed_block>& out) override;
  void give_back(std::span<backed_block const> blocks) noexcept override;
  std::size_t reclaim_surplus(storage_domain domain, std::size_t bytes) override;

 private:
  struct core;
  std::shared_ptr<core> _core;
};

}  // namespace sirius::io_exec
