cmake_minimum_required(VERSION 3.22)
find_package(pva-sdk 2.10 REQUIRED)
project(attn C CXX)

pva_device(attn_dev vpu/attn_top.c PVA_GENS GEN2 GEN3)

add_executable_pva(attn
    HOST
        host/attn.c
    DEVICE
        attn_dev)
target_include_directories(attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(attn PRIVATE cupva_host)
