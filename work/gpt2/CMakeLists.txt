cmake_minimum_required(VERSION 3.22)
find_package(pva-sdk 2.10 REQUIRED)
project(gpt2 C CXX)

pva_device(gpt2_dev vpu/gpt2_top.c PVA_GENS GEN2 GEN3)

add_executable_pva(gpt2
    HOST
        host/gpt2.c
    DEVICE
        gpt2_dev)
target_include_directories(gpt2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpt2 PRIVATE cupva_host)

# same decode step with the per-section cycle profiler (real PVA only; adds perfmon sampling overhead)
pva_device(gpt2_prof_dev vpu/gpt2_prof.c PVA_GENS GEN2 GEN3)
add_executable_pva(gpt2_prof
    HOST
        host/gpt2.c
    DEVICE
        gpt2_prof_dev)
target_include_directories(gpt2_prof PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(gpt2_prof PRIVATE GPT2_DEV=gpt2_prof_dev)
target_link_libraries(gpt2_prof PRIVATE cupva_host)
