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

#include <compare>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

/// Admission and scheduling of scan I/O.
///
/// This layer is host-only by construction: nothing here names a cuDF, CUDA or
/// DuckDB type, so the whole of it builds and runs in a test binary that needs
/// no GPU driver.  The execution layer it schedules is reached through
/// @c execution_provider (provider.hpp), never directly.
namespace sirius::io_exec {

/// The kinds of traffic the manager keeps apart.  Each of the protected kinds
/// has capacity that no other kind can occupy, so saturating one cannot stall
/// another.
enum class traffic_class : std::uint8_t {
  /// LIST, HEAD, suffix probes and footer reads: what a scan needs before it
  /// can name a single data range.
  metadata,
  /// A read an executor task is blocked on.
  demand,
  /// Read-ahead.  Runs only on capacity nothing protected could use right now.
  speculative,
  /// HOST or GPU batches written to the DISK tier.
  spill,
  /// DISK batches read back.
  restore,
};

inline constexpr std::size_t k_traffic_class_count = 5;

[[nodiscard]] constexpr std::size_t index_of(traffic_class c) noexcept
{
  return static_cast<std::size_t>(c);
}

[[nodiscard]] constexpr std::string_view to_string(traffic_class c) noexcept
{
  switch (c) {
    case traffic_class::metadata: return "metadata";
    case traffic_class::demand: return "demand";
    case traffic_class::speculative: return "speculative";
    case traffic_class::spill: return "spill";
    case traffic_class::restore: return "restore";
  }
  return "unknown";
}

/// The backend a transport runs on, which decides what one unit of execution
/// is.  Sirius's own enumeration: the execution layer has one of its own, and
/// the adapter maps between them value by value, by meaning, never by cast.
enum class transport_backend : std::uint8_t {
  rest,    ///< one ready connection
  uring,   ///< ring operations of a local io_uring driver
  cufile,  ///< one cuFile lane together with a slot of the GPU arena
  s3rdma,  ///< one lane of an RDMA object-store transport
  fake,    ///< a test double; never leased outside tests
};

[[nodiscard]] constexpr std::string_view to_string(transport_backend k) noexcept
{
  switch (k) {
    case transport_backend::rest: return "rest";
    case transport_backend::uring: return "uring";
    case transport_backend::cufile: return "cufile";
    case transport_backend::s3rdma: return "s3rdma";
    case transport_backend::fake: return "fake";
  }
  return "unknown";
}

/// What a transport is used for.  A DISK-tier context runs on the same
/// backends as a scan, but carries only spill and restore, and scans never
/// count against it.
enum class transport_role : std::uint8_t {
  scan,  ///< metadata, demand and speculative reads
  disk,  ///< spill writes and restore reads of the DISK tier
};

/// Identity of one physical execution resource: a REST connection pool for an
/// endpoint, the ring of a local device, the lanes of a GPU's cuFile arena.
/// Assigned by the provider, so that several context keys resolving to the same
/// resource share one ledger.
enum class transport_id : std::uint64_t {};

[[nodiscard]] constexpr std::uint64_t value_of(transport_id id) noexcept
{
  return static_cast<std::uint64_t>(id);
}

/// What memory a block is made of.  Only the first and the last can back a
/// window: a pageable block is not an H2D source without a bounce, so it never
/// counts as backed storage however it was obtained.
enum class storage_kind : std::uint8_t {
  host_pinned,    ///< page-locked blocks of a HOST arena; the domain id is its NUMA node
  host_pageable,  ///< ordinary host memory; never a window
  device,         ///< slots of a GPU arena (cuFile); the domain id is the device
};

[[nodiscard]] constexpr std::string_view to_string(storage_kind k) noexcept
{
  switch (k) {
    case storage_kind::host_pinned: return "host_pinned";
    case storage_kind::host_pageable: return "host_pageable";
    case storage_kind::device: return "device";
  }
  return "unknown";
}

/// Whether memory of @p k can back a window.
[[nodiscard]] constexpr bool backs_window(storage_kind k) noexcept
{
  return k == storage_kind::host_pinned || k == storage_kind::device;
}

/// One physical storage arena, by where its memory ACTUALLY is: the NUMA node
/// of pinned host pages (-1 when the allocator could not say) or the GPU of
/// device slots.  The unit a storage ledger is kept for.
struct storage_domain {
  storage_kind kind{storage_kind::host_pinned};
  int id{0};

  auto operator<=>(storage_domain const&) const = default;
};

/// What a metadata operation does on its transport.  Both kinds draw on the
/// same protected capacity: an ordinary host read of footer bytes is as much
/// a precondition of the scan as the open that preceded it.
enum class metadata_kind : std::uint8_t {
  control,    ///< LIST, HEAD, suffix probe, batch resolution
  host_read,  ///< ordinary host read of footer bytes on a metadata-store miss
};

/// Which path a query's reads take on one backend.  Resolved once per query
/// and backend and never changed under a live grant.
enum class execution_path : std::uint8_t {
  /// The pre-existing path: shared queues, managed @c ioctx staging.
  managed,
  /// Admission through the manager, reads through a leased context.
  leased,
};

[[nodiscard]] constexpr std::string_view to_string(execution_path p) noexcept
{
  return p == execution_path::leased ? "leased" : "managed";
}

/// Parse an @ref execution_path from its lowercase YAML spelling.
inline bool string_to_enum(std::string_view sv, execution_path& out)
{
  if (sv == "managed") {
    out = execution_path::managed;
    return true;
  }
  if (sv == "leased") {
    out = execution_path::leased;
    return true;
  }
  return false;
}

/// Render an @ref execution_path as its canonical lowercase name.
inline bool enum_to_string(execution_path p, std::string& out)
{
  out = std::string(to_string(p));
  return true;
}

/// How the pinned cache treats what a query stages (see the cache policy table
/// of the I/O execution plan).
enum class cache_policy : std::uint8_t {
  none,      ///< no pinned cache; direct access
  os,        ///< no pinned cache; buffered access
  lru,       ///< persistent cache: reuse generations, fill claimable blocks
  prefetch,  ///< transient staging: query-owned blocks, returned after use
};

[[nodiscard]] constexpr std::string_view to_string(cache_policy p) noexcept
{
  switch (p) {
    case cache_policy::none: return "none";
    case cache_policy::os: return "os";
    case cache_policy::lru: return "lru";
    case cache_policy::prefetch: return "prefetch";
  }
  return "unknown";
}

/// Whether a policy stages speculative bytes in the pinned cache at all.
[[nodiscard]] constexpr bool speculates(cache_policy p) noexcept
{
  return p == cache_policy::lru || p == cache_policy::prefetch;
}

/// When a filled window is copied to its logical destinations.
enum class copy_mode : std::uint8_t {
  /// One batch of copies once the window has filled.
  window_batched,
  /// Copy each physical read as it completes.  Kept for comparison.
  immediate,
};

/// A wait for admission ended because the session or the manager closed, or
/// the caller's stop token fired.  Never thrown while a grant is held.
class admission_cancelled : public std::runtime_error {
 public:
  explicit admission_cancelled(std::string const& what) : std::runtime_error(what) {}
};

/// The manager could not guarantee what was asked: nothing is granted and the
/// caller stays on the managed path.
class admission_refused : public std::runtime_error {
 public:
  explicit admission_refused(std::string const& what) : std::runtime_error(what) {}
};

/// Round @p bytes up to whole @p block_bytes blocks.
[[nodiscard]] constexpr std::size_t blocks_for(std::size_t bytes, std::size_t block_bytes) noexcept
{
  return block_bytes == 0 ? 0 : (bytes + block_bytes - 1) / block_bytes;
}

}  // namespace sirius::io_exec
