# apps/CMakeLists.txt
foreach(app train_main gen_main bench_main)
    add_executable(${app} ${app}.cpp
        ../litelt/rng.cpp ../litelt/io/weight_io.cpp ../litelt/io/bpe_tokenizer.cpp)
    target_link_libraries(${app} PRIVATE ${LITELT_EIGEN})
endforeach()
