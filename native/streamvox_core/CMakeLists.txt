cmake_minimum_required(VERSION 3.20)

project(streamvox_core VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 默认在 x86_64 / AMD64 上启用 AVX2+FMA 向量化快路径，ARM64 自动回退标量路径。
set(_svx_default_avx2 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_svx_default_avx2 ON)
endif()

option(SVX_ENABLE_AVX2 "Enable AVX2+FMA+F16C SIMD fast paths on x86_64" ${_svx_default_avx2})
option(SVX_BUILD_TESTS "Build streamvox_core C++ unit tests" ON)

# 统一产物输出目录，确保 Windows 下测试可执行文件与 streamvox_core.dll 位于同一目录。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

add_library(streamvox_core SHARED
    src/abi_loader.cpp
    src/sampler.cpp
    src/gemv_ops.cpp
    src/depth_loop.cpp
)

target_include_directories(streamvox_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(streamvox_core
    PRIVATE
        SVX_CORE_BUILDING_DLL
)

set_target_properties(streamvox_core PROPERTIES
    OUTPUT_NAME "streamvox_core"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    # 静态链接 CRT，纯 C-ABI 共享库不跨界暴露 C++ 对象，产物仅依赖 KERNEL32.dll。
    set_property(TARGET streamvox_core PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
    target_compile_options(streamvox_core PRIVATE
        /W4
        /utf-8
        /EHsc
        $<$<CONFIG:Release>:/O2>
    )
    if(SVX_ENABLE_AVX2)
        target_compile_options(streamvox_core PRIVATE /arch:AVX2)
    endif()
else()
    target_compile_options(streamvox_core PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -fvisibility=hidden
        $<$<CONFIG:Release>:-O3>
    )
    if(SVX_ENABLE_AVX2)
        target_compile_options(streamvox_core PRIVATE -mavx2 -mfma -mf16c)
    endif()
    # 纯动态符号解析仅需系统 dl（glibc 2.34+ 内置，老版本自动展开 -ldl）。
    target_link_libraries(streamvox_core PRIVATE ${CMAKE_DL_LIBS})
endif()

if(SVX_BUILD_TESTS)
    enable_testing()
    add_executable(streamvox_core_tests
        tests/test_core.cpp
    )
    target_link_libraries(streamvox_core_tests PRIVATE streamvox_core)
    if(MSVC)
        target_compile_options(streamvox_core_tests PRIVATE /W4 /utf-8 /EHsc)
    else()
        target_compile_options(streamvox_core_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME streamvox_core_tests COMMAND streamvox_core_tests)
endif()
