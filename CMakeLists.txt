cmake_minimum_required(VERSION 3.20)
project(litelt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # /utf-8: sources are UTF-8 without BOM; without it MSVC assumes the ANSI code
    # page (936 here) and a byte inside a Chinese comment can end the line with a
    # trailing backslash, silently swallowing the following code lines.
    add_compile_options(/W4 /permissive- /arch:AVX2 /openmp /utf-8)
    add_compile_definitions(NOMINMAX _USE_MATH_DEFINES)
    add_link_options(/STACK:67108864)
else()
    add_compile_options(-Wall -Wextra -mavx2 -fopenmp)
endif()

add_compile_definitions(EIGEN_DONT_PARALLELIZE)

find_package(Eigen3 3.4 CONFIG QUIET)
if(Eigen3_FOUND)
    set(LITELT_EIGEN Eigen3::Eigen)
else()
    add_library(litelt_eigen INTERFACE)
    target_include_directories(litelt_eigen INTERFACE ${CMAKE_SOURCE_DIR}/third_party/eigen)
    set(LITELT_EIGEN litelt_eigen)
endif()

enable_testing()
add_subdirectory(tests)
add_subdirectory(apps)
