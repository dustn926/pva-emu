cmake_minimum_required(VERSION 3.22)
find_package(pva-sdk 2.10 REQUIRED)
project(gemv C CXX)

pva_device(gemv_dev vpu/gemv_top.c PVA_GENS GEN2 GEN3)

add_executable_pva(gemv
    HOST
        host/gemv.c
    DEVICE
        gemv_dev)
target_include_directories(gemv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gemv PRIVATE cupva_host)
