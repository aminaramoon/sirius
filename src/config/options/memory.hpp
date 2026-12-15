// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "config/block.hpp"
#include "config/option.hpp"
#include "config/size.hpp"
#include "config/validators.hpp"

#include <cucascade/io/object_store_config.hpp>
#include <cucascade/memory/config.hpp>

#include <cctype>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sirius::config {

namespace detail {

/// cuCascade's rule for a REMOTE space's `s3://bucket[/prefix]`, reported with its own reason.
inline parse_status check_remote_uri(const std::string& uri)
{
  try {
    (void)cucascade::memory::validate_remote_uri_prefix(uri);
  } catch (const std::invalid_argument& e) {
    return parse_status::failure(e.what());
  }
  return {};
}

/// An object-store endpoint is exactly `http(s)://host[:port]`: credentials never travel in it,
/// and the bucket and prefix belong to the space's URI.
inline parse_status check_remote_endpoint(const std::string& endpoint)
{
  if (endpoint.empty()) { return {}; }
  std::string_view rest{endpoint};
  if (rest.starts_with("http://")) {
    rest.remove_prefix(7);
  } else if (rest.starts_with("https://")) {
    rest.remove_prefix(8);
  } else {
    return parse_status::failure("must start with http:// or https://");
  }
  if (rest.empty() || rest.front() == ':') { return parse_status::failure("has no host"); }
  for (char const c : rest) {
    auto const u = static_cast<unsigned char>(c);
    if (c == '@') { return parse_status::failure("must not contain URL credentials"); }
    if (c == '/' || c == '?' || c == '#') {
      return parse_status::failure("must be http(s)://host[:port], without a path or query");
    }
    if (std::isspace(u) != 0 || std::iscntrl(u) != 0) {
      return parse_status::failure("must not contain whitespace or control characters");
    }
  }
  return {};
}

}  // namespace detail

/// `sirius.memory.gpu`: every selected GPU's memory space.
struct gpu_memory_options : block_base<gpu_memory_options> {
  /// The space's capacity: absolute bytes or a fraction of the GPU's memory.
  config_option<ubytes, double> usage_limit =
    option<ubytes>("usage_limit_bytes")
      .or_type<double>("usage_limit_fraction")
      .validate(fraction{})
      .fallback(0.95)
      .mark_production()
      .describe("GPU memory capacity Sirius may use on each GPU")
      .build();

  /// How much of the capacity reservations may take: bytes or a fraction of it.
  config_option<ubytes, double> reservation_limit =
    option<ubytes>("reservation_limit_bytes")
      .or_type<double>("reservation_limit_fraction")
      .validate(positive_fraction{})
      .fallback(1.0)
      .mark_production()
      .describe("part of the GPU capacity that reservations may take")
      .build();

  config_option<double> downgrade_trigger_fraction =
    option<double>("downgrade_trigger_fraction")
      .validate(fraction{})
      .fallback(0.8)
      .mark_production()
      .describe("GPU memory usage that starts spilling to host")
      .build();
  config_option<double> downgrade_stop_fraction =
    option<double>("downgrade_stop_fraction")
      .validate(fraction{})
      .fallback(0.6)
      .mark_production()
      .describe("GPU memory usage at which spilling stops")
      .build();

  auto fields()
  {
    return field_list(
      usage_limit, reservation_limit, downgrade_trigger_fraction, downgrade_stop_fraction);
  }

  void validate(std::string_view path) const
  {
    check_downgrade_fractions(
      path, downgrade_trigger_fraction.get(), downgrade_stop_fraction.get());
  }
};

/// `sirius.memory.host`: one pinned host memory space per NUMA node.
struct host_memory_options : block_base<host_memory_options> {
  /// Each space's capacity: absolute bytes, or a fraction of its NUMA node's memory.
  config_option<ubytes, double> capacity = option<ubytes>("capacity_bytes")
                                             .validate(positive<ubytes>{})
                                             .or_type<double>("capacity_fraction")
                                             .validate(positive_fraction{})
                                             .fallback(0.9)
                                             .mark_production()
                                             .describe("pinned host memory capacity per NUMA node")
                                             .build();

  config_option<ubytes, double> reservation_limit =
    option<ubytes>("reservation_limit_bytes")
      .or_type<double>("reservation_limit_fraction")
      .validate(positive_fraction{})
      .fallback(1.0)
      .mark_production()
      .describe("part of the host capacity that reservations may take")
      .build();

  config_option<double> downgrade_trigger_fraction =
    option<double>("downgrade_trigger_fraction")
      .validate(fraction{})
      .fallback(0.9)
      .mark_production()
      .describe("host memory usage that starts reclamation")
      .build();
  config_option<double> downgrade_stop_fraction =
    option<double>("downgrade_stop_fraction")
      .validate(fraction{})
      .fallback(0.8)
      .mark_production()
      .describe("host memory usage at which reclamation stops")
      .build();

  config_option<ubytes> block_size = option<ubytes>("block_size")
                                       .validate(positive<ubytes>{})
                                       .fallback(ubytes(cucascade::memory::default_block_size))
                                       .mark_production()
                                       .describe("allocation block size of the pinned host pools")
                                       .build();
  config_option<std::size_t> pool_size = option<std::size_t>("pool_size")
                                           .validate(positive<std::size_t>{})
                                           .fallback(cucascade::memory::default_pool_size)
                                           .mark_production()
                                           .describe("allocation blocks per pinned host pool")
                                           .build();
  /// Unset: sized from the NUMA node's memory when the configuration is resolved.
  config_option<std::size_t> initial_number_pools =
    option<std::size_t>("initial_number_pools")
      .mark_production()
      .describe("pinned host pools pre-allocated at startup")
      .build();

  auto fields()
  {
    return field_list(capacity,
                      reservation_limit,
                      downgrade_trigger_fraction,
                      downgrade_stop_fraction,
                      block_size,
                      pool_size,
                      initial_number_pools);
  }

  void validate(std::string_view path) const
  {
    check_downgrade_fractions(
      path, downgrade_trigger_fraction.get(), downgrade_stop_fraction.get());
  }
};

/// `sirius.memory.disk`: the disk tier batches spill to. Off unless downgrade_root_dirs is set and
/// capacity_bytes is nonzero.
struct disk_memory_options : block_base<disk_memory_options> {
  config_option<int> disk_id = option<int>("disk_id")
                                 .fallback(0)
                                 .mark_production()
                                 .describe("identifier of the disk spill space")
                                 .build();
  config_option<ubytes> capacity_bytes = option<ubytes>("capacity_bytes")
                                           .fallback(tebibytes(1))
                                           .mark_production()
                                           .describe("maximum disk space for spill files")
                                           .build();
  /// The spill directory; empty turns the disk tier off.
  config_option<std::string> downgrade_root_dirs = option<std::string>("downgrade_root_dirs")
                                                     .fallback(std::string{})
                                                     .mark_production()
                                                     .describe("directory for disk spill files")
                                                     .build();
  /// false: the spill files are always read and written through io_uring.
  config_option<bool> allow_gds = option<bool>("allow_gds")
                                    .fallback(true)
                                    .describe("let spills use GPUDirect Storage where it is served")
                                    .build();

  auto fields() { return field_list(disk_id, capacity_bytes, downgrade_root_dirs, allow_gds); }
};

/// `sirius.memory.remote`: the object-store tier batches spill to after host and disk. Off unless
/// uri is set and credentials are available when Sirius starts; credentials are never read from a
/// configuration file. The transport keys (endpoint to shutdown_removal_timeout_ms) describe how
/// every REMOTE space reaches its store; with sirius.space lists they keep their fallbacks.
struct remote_memory_options : block_base<remote_memory_options> {
  using signing = cucascade::io::object_store_config::signing_mode;

  config_option<int> remote_id = option<int>("remote_id")
                                   .validate(non_negative<int>{})
                                   .fallback(0)
                                   .mark_production()
                                   .describe("identifier of the remote spill space")
                                   .build();
  /// `s3://bucket[/prefix]`; empty turns the remote tier off.
  config_option<std::string> uri =
    option<std::string>("uri")
      .validate([](const std::string& value) {
        return value.empty() ? parse_status{} : detail::check_remote_uri(value);
      })
      .fallback(std::string{})
      .mark_production()
      .describe("s3://bucket[/prefix] remote spill objects are written under")
      .build();
  /// Bounds the spills in flight, not the bytes stored.
  config_option<ubytes> capacity_bytes =
    option<ubytes>("capacity_bytes")
      .validate(positive<ubytes>{})
      .fallback(ubytes(cucascade::memory::unbounded_remote_capacity))
      .mark_production()
      .describe("reservation bound of the remote spill space")
      .build();

  /// Empty: the object-store configuration's endpoint, else AWS's for the region.
  config_option<std::string> endpoint =
    option<std::string>("endpoint")
      .validate(detail::check_remote_endpoint)
      .fallback(std::string{})
      .mark_production()
      .describe("object-store endpoint of the remote spill tier")
      .build();
  /// Empty: the object-store configuration's region, else AWS_REGION / AWS_DEFAULT_REGION, else
  /// us-east-1.
  config_option<std::string> region = option<std::string>("region")
                                        .fallback(std::string{})
                                        .mark_production()
                                        .describe("object-store region of the remote spill tier")
                                        .build();
  /// Unset: the object-store configuration's signing mode.
  config_option<signing> signing_mode =
    option<signing>("signing_mode")
      .choices({{"presigned", signing::presigned}, {"header", signing::header}})
      .describe("how remote spill requests are signed")
      .build();
  config_option<std::size_t> n_reactors =
    option<std::size_t>("n_reactors")
      .validate(between<std::size_t>{1, 64})
      .fallback(std::size_t{2})
      .describe("REST reactors of the remote spill tier, per GPU")
      .build();
  /// Pinned host memory for the upload parts being assembled: n_reactors times this in total.
  config_option<ubytes> staging_bytes =
    option<ubytes>("staging_bytes")
      .validate(at_least<ubytes>{ubytes(mebibytes(1))})
      .fallback(ubytes(mebibytes(256)))
      .describe("pinned upload staging per remote spill reactor")
      .build();
  /// 0 = cancel pending removals at once.
  config_option<std::chrono::milliseconds> shutdown_removal_timeout =
    option<std::chrono::milliseconds>("shutdown_removal_timeout_ms")
      .validate(non_negative<std::chrono::milliseconds>{})
      .fallback(std::chrono::milliseconds(10000))
      .describe("wait for pending remote object removals at shutdown")
      .build();

  auto fields()
  {
    return field_list(remote_id,
                      uri,
                      capacity_bytes,
                      endpoint,
                      region,
                      signing_mode,
                      n_reactors,
                      staging_bytes,
                      shutdown_removal_timeout);
  }
};

/// `sirius.memory`: memory spaces described per tier. Mutually exclusive with non-empty
/// sirius.space lists; a tier block counts as used when present, even empty.
struct memory_options : block_base<memory_options> {
  gpu_memory_options gpu;
  host_memory_options host;
  disk_memory_options disk;
  remote_memory_options remote;

  auto fields()
  {
    return field_list(sub("gpu", gpu), sub("host", host), sub("disk", disk), sub("remote", remote));
  }

  /// Whether any tier is in use: present in the file (even empty) or holding a user value.
  [[nodiscard]] bool configured() const
  {
    return gpu.has_user_values() || host.has_user_values() || disk.has_user_values() ||
           remote.has_user_values();
  }
};

}  // namespace sirius::config
