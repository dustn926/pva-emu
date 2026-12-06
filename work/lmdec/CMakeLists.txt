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
