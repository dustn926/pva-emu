# Hooked into pva-solutions/samples/deep_learning/CMakeLists.txt via
#   add_subdirectory(/work/dit/runner ${CMAKE_CURRENT_BINARY_DIR}/dit_runner)
# Every <name>_processed.onnx in work/dit is compiled (pva-onnx-compiler + llc) into dit_runner as network <name>.
# Re-run cmake after adding a model.
# -DDIT_NETS="tiny_dit_n32;..." limits the build to those networks (each costs minutes under Rosetta).
set(DIT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(DIT_NETS "" CACHE STRING "networks to compile into dit_runner (empty = every *_processed.onnx)")
if(DIT_NETS)
    set(_processed "")
    foreach(n ${DIT_NETS})
        list(APPEND _processed "${DIT_DIR}/${n}_processed.onnx")
    endforeach()
else()
    file(GLOB _processed "${DIT_DIR}/*_processed.onnx")
endif()
set(_nets "")
foreach(p ${_processed})
    get_filename_component(f "${p}" NAME)
    string(REPLACE "_processed.onnx" "" n "${f}")
    list(APPEND _nets "${p}|${n}|CHW|HWC")
endforeach()
pva_compile_networks(dit_networks NETWORKS ${_nets})

add_executable(dit_runner dit_runner.c)
target_link_libraries(dit_runner PRIVATE dit_networks cupva_host nvcv_types pva_operator CUDA::cudart_static)
target_link_options(dit_runner PRIVATE "-Wl,--export-dynamic")
