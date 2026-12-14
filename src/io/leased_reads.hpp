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

#include <cuda/stream>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/range.hpp>
#include <cucascade/io/types.hpp>

#include <cstddef>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace sirius::io {

/**
 * @brief One split's standing interest in the bytes it will read from one source on the leased
 *        path.
 *
 * Installed before the split is published (@c leased_reads::install), it tells read-ahead what
 * the split will read without allocating anything.  It ends exactly once -- consumed, rejected at
 * publication, or disposed -- whichever path gets there first; destroying it retires it.
 */
class split_interest {
 public:
  virtual ~split_interest() = default;

  /// The split is visible to its consumer: read-ahead may issue for it from now on.  Never waits,
  /// so it may be called under the publication gate.
  virtual void publish() = 0;

  /// The consumer has reached the split.  Nothing more is read ahead for it -- the capacity goes
  /// to splits still ahead -- and what was staged stays for the consumer.
  virtual void overtake() noexcept = 0;

  /// Drop the interest and what was staged for it.  Idempotent.
  virtual void retire() noexcept = 0;
};

/**
 * @brief The reads of one query that are admitted through the I/O execution manager.
 *
 * A split carries one when its query was admitted on the leased path
 * (@c scan_manager.io_execution: @c leased).  A read route asks it whether a source is covered
 * and, if so, hands it the read instead of calling the datasource: the read then takes execution
 * and a backed window from the query's own grant, goes to the driver assigned to the task's GPU,
 * and never enters the backend's shared queue.  A source that is not covered -- a backend with no
 * leased path, a query that stayed managed -- is read through its datasource as before.
 */
class leased_reads {
 public:
  virtual ~leased_reads() = default;

  /// Whether reads of @p source take the leased path for this query.
  [[nodiscard]] virtual bool covers(cucascade::io::datasource const& source) const noexcept = 0;

  /**
   * @brief One logical vectored read of @p slices of @p source into device memory.
   *
   * The contract of @c cucascade::io::datasource::device_read_ranges_async: the future yields the
   * bytes read, a slice that passes the end of the object is clipped, the future settles only
   * once nothing touches a destination any more, and on success the bytes are in place without
   * further synchronization of @p stream.  The caller keeps @p slices and every destination
   * alive until the future is ready.  Call it on the thread whose current CUDA device owns the
   * destinations.
   */
  [[nodiscard]] virtual std::future<std::size_t> device_read_ranges_async(
    std::shared_ptr<cucascade::io::datasource> source,
    std::span<cucascade::io::slice const> slices,
    ::cuda::stream_ref stream) = 0;

  /**
   * @brief Read @p size bytes at @p offset of @p source as metadata of the query: footer bytes
   *        on a metadata-store miss, the trailer check after a failed parse.
   *
   * The contract of the allocating @c cudf::io::datasource::host_read.  On the leased path the
   * read is admitted on protected metadata capacity together with its result buffer: it waits
   * only for other metadata, never for scan traffic, and the buffer stays accounted until it is
   * destroyed.  Bytes the backend already holds -- the trailing window an object-store open
   * fetched together with the size -- are served from there and admit nothing.
   */
  [[nodiscard]] virtual std::unique_ptr<cudf::io::datasource::buffer> metadata_read(
    cucascade::io::datasource& source, std::size_t offset, std::size_t size, std::stop_token stop)
  {
    static_cast<void>(stop);
    return source.host_read(offset, size);
  }

  /**
   * @brief Take over every read of @p source for the query, whichever reader issues it.
   *
   * The bulk route hands this object one vectored read per file.  Every other reader of a split
   * -- cuDF's general Parquet reader, the native decoder -- calls the datasource itself, one read
   * per column chunk or segment.  After this call those reads are admitted like the bulk one:
   * the datasource sends them to a route of the query (@c cucascade::io::datasource::bind_route),
   * which takes execution and a backed window from the query's grant for them.
   *
   * Call it before the split is published, and so before anything reads @p source.  It does
   * nothing for a source that is not covered or that already has a route.
   */
  virtual void bind(std::shared_ptr<cucascade::io::datasource> const& source)
  {
    static_cast<void>(source);
  }

  /**
   * @brief Install the interest of a split in @p ranges of @p source, before the split is
   *        published.
   *
   * Call it outside any publication gate.  On the leased path this stands in for the cache
   * hints of the managed one: nothing is allocated for a split until read-ahead borrowed a
   * window for it.
   *
   * @param ranges      what the split will read of the source, in any order
   * @param gpu         the GPU the split is placed on, which decides the arena its read-ahead is
   *                    staged in
   * @param operator_id the scan operator that emits the split
   * @return the interest, or null when nothing is read ahead for this source: the query does not
   *         read ahead, the source is not covered, or the GPU has no leased driver or window.
   */
  [[nodiscard]] virtual std::shared_ptr<split_interest> install(
    std::shared_ptr<cucascade::io::datasource> const& source,
    std::span<cucascade::io::range const> ranges,
    std::optional<int> gpu,
    std::size_t operator_id)
  {
    static_cast<void>(source);
    static_cast<void>(ranges);
    static_cast<void>(gpu);
    static_cast<void>(operator_id);
    return nullptr;
  }
};

}  // namespace sirius::io
