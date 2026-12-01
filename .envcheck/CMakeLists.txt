cmake_minimum_required(VERSION 3.20)
project(litelt_envcheck LANGUAGES CXX)

# ---- Requirements: C++20, /W4, /arch:AVX2, /openmp, /permissive-, 64MB stack ----
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- zh-CN MSVC /showIncludes fix (Ninja only) -------------------------------
# cl emits the include notice as UTF-8, but CMake decodes it with the ANSI code
# page (GBK on zh-CN) and caches mojibake such as "娉ㄦ剰: 鍖呭惈鏂囦欢:". Ninja then
# never matches msvc_deps_prefix: headers are dropped from the dependency graph
# (stale builds) and every include line is echoed to the console.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
  if(NOT CMAKE_CXX_CL_SHOWINCLUDES_PREFIX MATCHES "^Note: including file:")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")
  endif()
endif()

# ---- Eigen 3.4.0: find_package first, third_party/eigen fallback ----
set(EIGEN_FALLBACK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen" CACHE PATH "Eigen fallback root")
find_package(Eigen3 3.4 CONFIG QUIET)
if(Eigen3_FOUND)
  message(STATUS "Eigen3: using find_package (${Eigen3_DIR})")
elseif(EXISTS "${EIGEN_FALLBACK_DIR}/Eigen/Dense")
  message(STATUS "Eigen3: fallback header dir ${EIGEN_FALLBACK_DIR}")
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${EIGEN_FALLBACK_DIR}")
else()
  message(FATAL_ERROR "Eigen 3.4.0 not found: neither find_package(Eigen3) nor ${EIGEN_FALLBACK_DIR}/Eigen/Dense")
endif()

add_executable(envcheck src/main.cpp)
target_link_libraries(envcheck PRIVATE Eigen3::Eigen)

target_compile_definitions(envcheck PRIVATE NOMINMAX _USE_MATH_DEFINES EIGEN_DONT_PARALLELIZE)
target_compile_options(envcheck PRIVATE
  /W4 /arch:AVX2 /openmp /permissive- /Zc:__cplusplus /utf-8 /EHsc
  $<$<CONFIG:Release>:/O2>
  $<$<CONFIG:Debug>:/Od>)
# /STACK is a LINKER option: it must not be passed to cl (cl silently ignores it with D9002).
target_link_options(envcheck PRIVATE /STACK:67108864)

enable_testing()
foreach(case avx2 eigen omp stack)
  add_test(NAME ${case} COMMAND envcheck ${case})
  set_tests_properties(${case} PROPERTIES FAIL_REGULAR_EXPRESSION "FAIL")
endforeach()
