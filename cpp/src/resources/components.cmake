proofline_primitives(resources hardware occupancy layout microarch)
proofline_service(resources architecture NO_BINDING)
proofline_service(resources capability)
proofline_service(resources profile)
proofline_service(resources constraints)

target_sources(proofline_kernel
  PRIVATE src/resources/hardware/nonnegative.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/storage.hpp
    include/proofline/resources/memory_tier.hpp
    include/proofline/resources/residual.hpp)
