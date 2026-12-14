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

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/execution/types.hpp>

#include <atomic>
#include <cstddef>
#include <memory>
#include <system_error>
#include <utility>
#include <vector>

namespace sirius::io_exec::testing {

/**
 * @brief A read context that reads straight into the slots of one GPU, for tests without one.
 *
 * It stands in for a cuFile lane context as the adapter sees it: device capabilities, the GPU it
 * serves, and slots handed out by @c checkout_slots from an arena every user of that GPU shares.
 * Everything else -- leases, submissions, completion -- is the wrapped context's.  The "device"
 * memory is host memory labelled as the GPU's, so a host copy engine can read it.
 *
 * Thread safety: as the wrapped context.
 */
class fake_device_context final : public cucascade::io::rx_context {
 public:
  /// @param slots the GPU's arena: every block it hands out is one slot.  It reports nothing,
  ///              and hands out nothing, until the context was warmed, as lanes that have not
  ///              started do.
  fake_device_context(std::shared_ptr<cucascade::io::rx_context> inner,
                      int gpu,
                      int numa_node,
                      std::shared_ptr<cucascade::io::storage_pool> slots,
                      std::size_t slot_count)
    : _inner(std::move(inner)),
      _gpu(gpu),
      _numa_node(numa_node),
      _slots(std::move(slots)),
      _slot_count(slot_count)
  {
  }

  /// Whether the lanes "run": false models a driver that cannot start (no slots, ever).
  void allow_start(bool allow) noexcept { _may_start.store(allow); }
  /// Whether the driver refuses every read as one it has no path for, the way
  /// a direct driver refuses a file it holds no handle of.
  void refuse(bool refuses) noexcept { _refuses.store(refuses); }
  [[nodiscard]] bool started() const noexcept { return _started.load(); }

  [[nodiscard]] cucascade::io::io_capabilities capabilities() const noexcept override
  {
    auto caps      = _inner->capabilities();
    caps.rx_device = true;
    caps.rx_host   = false;
    return caps;
  }

  [[nodiscard]] cucascade::io::usable_capacity capacity() const noexcept override
  {
    auto capacity      = _inner->capacity();
    capacity.device    = _gpu;
    capacity.numa_node = _numa_node;
    if (_started.load()) {
      capacity.device_slots            = _slot_count;
      capacity.device_slot_bytes       = _slots->block_bytes();
      capacity.reservable_device_slots = _slot_count - _slots->outstanding_blocks();
    }
    return capacity;
  }

  cucascade::io::usable_capacity warmup(std::size_t units) override
  {
    static_cast<void>(_inner->warmup(units));
    if (_may_start.load()) { _started.store(true); }
    return capacity();
  }

  std::size_t warm(cucascade::io::execution_lease const& lease) override
  {
    return _inner->warm(lease);
  }
  std::size_t set_protected_units(std::size_t units) noexcept override
  {
    return _inner->set_protected_units(units);
  }
  std::size_t set_control_units(std::size_t units) noexcept override
  {
    return _inner->set_control_units(units);
  }
  [[nodiscard]] cucascade::io::execution_lease try_acquire(
    cucascade::io::execution_request const& request) override
  {
    return _inner->try_acquire(request);
  }

  [[nodiscard]] std::vector<cucascade::io::owned_span> checkout_slots(
    cucascade::io::lease_ref const& /*lease*/, std::size_t slots) override
  {
    if (!_started.load()) { return {}; }
    auto spans = _slots->checkout(slots);
    for (auto& span : spans) {
      span.placement = {cucascade::io::storage_kind::device, -1, _gpu};
    }
    return spans;
  }

  std::size_t progress(std::size_t max_completions) override
  {
    return _inner->progress(max_completions);
  }
  [[nodiscard]] cucascade::io::capacity_notifier& execution_returned() noexcept override
  {
    return _inner->execution_returned();
  }
  void shutdown() noexcept override { _inner->shutdown(); }

  [[nodiscard]] std::shared_ptr<cucascade::io::rx_operation> submit(
    cucascade::io::lease_ref const& lease, cucascade::io::rx_request request) override
  {
    // A direct driver has no path for a file it holds no handle of, and says
    // so when the read is submitted, before a byte moved.
    if (_refuses.load()) {
      throw std::system_error(
        cucascade::io::make_error_code(cucascade::io::io_exec_errc::not_supported));
    }
    return _inner->submit(lease, std::move(request));
  }
  [[nodiscard]] std::shared_ptr<cucascade::io::rx_operation> submit_unleased(
    cucascade::io::rx_request request, cucascade::io::traffic_class traffic) override
  {
    return _inner->submit_unleased(std::move(request), traffic);
  }

 private:
  std::shared_ptr<cucascade::io::rx_context> _inner;
  int _gpu;
  int _numa_node;
  std::shared_ptr<cucascade::io::storage_pool> _slots;
  std::size_t _slot_count;
  std::atomic<bool> _may_start{true};
  std::atomic<bool> _started{false};
  std::atomic<bool> _refuses{false};
};

}  // namespace sirius::io_exec::testing
