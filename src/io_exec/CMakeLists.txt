# Admission and scheduling of scan I/O. Everything here is host-only: it names
# no CUDA, cuDF or DuckDB type, so the same sources also build into the
# host-only test binary (see cmake/sirius-tests.cmake).
target_sources(
  sirius_objects
  PRIVATE manager.cpp contract_provider.cpp split_io.cpp split_route.cpp
          readahead_scheduler.cpp readahead_driver.cpp)
