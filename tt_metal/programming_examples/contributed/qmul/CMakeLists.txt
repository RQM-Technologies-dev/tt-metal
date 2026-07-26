cmake_minimum_required(VERSION 3.22...4.2)
project(metal_example_qmul)

add_executable(qmul qmul.cpp)

find_package(TT-Metalium REQUIRED)
target_link_libraries(qmul PUBLIC TT::Metalium)
target_compile_definitions(qmul PRIVATE OVERRIDE_KERNEL_PREFIX="")
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(qmul TT::CommonPCH)
endif()
