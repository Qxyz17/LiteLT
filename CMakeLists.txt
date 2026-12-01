cmake_minimum_required(VERSION 3.20)
project(litelt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
  # /utf-8：源码为 UTF-8 无 BOM，否则 MSVC 按 ANSI 代码页读中文注释会吞行
  # /arch:AVX2 同时打开 __AVX2__，ops.cpp 的 FMA 路径才会编译
  add_compile_options(/W4 /permissive- /arch:AVX2 /openmp /utf-8 /EHsc /Zc:__cplusplus)
  add_compile_definitions(NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
  add_link_options(/STACK:67108864)
else()
  add_compile_options(-O3 -funroll-loops -mavx2 -mfma -fopenmp)
  add_link_options(-fopenmp)
endif()

add_library(litelt
  src/tensor.cpp src/ops.cpp src/model.cpp src/tokenizer.cpp
  src/trainer.cpp src/weight_io.cpp src/infer.cpp)
target_include_directories(litelt PUBLIC include)

foreach(app gen_data bpe_train train_main infer_main bench_main)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE litelt)
endforeach()

enable_testing()
add_executable(grad_check tests/grad_check.cpp)
target_link_libraries(grad_check PRIVATE litelt)
add_test(NAME grad_check COMMAND grad_check)
