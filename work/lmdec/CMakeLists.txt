cmake_minimum_required(VERSION 3.22)
find_package(pva-sdk 2.10 REQUIRED)
project(lmdec C CXX)

pva_device(lmdec_dev vpu/lmdec_top.c PVA_GENS GEN2 GEN3)

add_executable_pva(lmdec
    HOST
        host/lmdec.c
    DEVICE
        lmdec_dev)
target_include_directories(lmdec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lmdec PRIVATE cupva_host)

# same decode step with the per-section cycle profiler (real PVA only; adds perfmon sampling overhead)
pva_device(lmdec_prof_dev vpu/lmdec_prof.c PVA_GENS GEN2 GEN3)
add_executable_pva(lmdec_prof
    HOST
        host/lmdec.c
    DEVICE
        lmdec_prof_dev)
target_include_directories(lmdec_prof PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(lmdec_prof PRIVATE LMDEC_DEV=lmdec_prof_dev)
target_link_libraries(lmdec_prof PRIVATE cupva_host)
