# Hooked into pva-solutions/samples/deep_learning/CMakeLists.txt via
#   add_subdirectory(/work/dit/runner ${CMAKE_CURRENT_BINARY_DIR}/dit_runner)
# Every <name>_processed.onnx in work/dit is compiled (pva-onnx-compiler + llc) into dit_runner as network <name>.
# Re-run cmake after adding a model.
set(DIT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
file(GLOB _processed "${DIT_DIR}/*_processed.onnx")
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
