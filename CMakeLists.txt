cmake_minimum_required(VERSION 3.24)
project(SpecVerify LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;89")
endif()

option(SPECVERIFY_BUILD_TESTS "Build C++ and CUDA unit tests" ON)
option(SPECVERIFY_BUILD_BENCH "Build C++ microbenchmarks" ON)
option(SPECVERIFY_BUILD_PYTHON "Build pybind11 Python extension" ON)

file(GLOB_RECURSE SPECVERIFY_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_library(specverify_core STATIC ${SPECVERIFY_CORE_SOURCES})
target_include_directories(specverify_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_target_properties(specverify_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(specverify_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)

if(SPECVERIFY_BUILD_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/bindings.cpp")
    if(NOT DEFINED Python3_INCLUDE_DIR AND DEFINED ENV{PYTHON3_INCLUDE_DIR} AND NOT "$ENV{PYTHON3_INCLUDE_DIR}" STREQUAL "")
        set(Python3_INCLUDE_DIR "$ENV{PYTHON3_INCLUDE_DIR}" CACHE PATH "Python 3.12 headers")
    endif()
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKEDIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE PYBIND11_RES
        )
        if(PYBIND11_RES EQUAL 0)
            list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKEDIR}")
            find_package(pybind11 CONFIG REQUIRED)
        endif()
    endif()
    pybind11_add_module(_specverify "${CMAKE_CURRENT_SOURCE_DIR}/python/bindings.cpp")
    target_link_libraries(_specverify PRIVATE specverify_core)
    target_include_directories(_specverify PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(DEFINED ENV{PYTHON3_MULTIARCH_INCLUDE_DIR} AND NOT "$ENV{PYTHON3_MULTIARCH_INCLUDE_DIR}" STREQUAL "")
        target_include_directories(_specverify PRIVATE "$ENV{PYTHON3_MULTIARCH_INCLUDE_DIR}")
    endif()
endif()

if(SPECVERIFY_BUILD_TESTS)
    file(GLOB_RECURSE SPECVERIFY_TEST_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cu"
    )
    if(SPECVERIFY_TEST_SOURCES)
        enable_testing()
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.16.0.tar.gz
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
        add_executable(specverify_tests ${SPECVERIFY_TEST_SOURCES})
        target_link_libraries(specverify_tests PRIVATE specverify_core GTest::gtest_main)
        include(GoogleTest)
        gtest_discover_tests(specverify_tests)
    endif()
endif()

if(SPECVERIFY_BUILD_BENCH)
    file(GLOB_RECURSE SPECVERIFY_BENCH_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cu"
    )
    if(SPECVERIFY_BENCH_SOURCES)
        add_executable(specverify_bench ${SPECVERIFY_BENCH_SOURCES})
        target_link_libraries(specverify_bench PRIVATE specverify_core)
    endif()
endif()
