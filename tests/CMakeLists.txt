# tests/CMakeLists.txt
add_executable(litelt_tests test_main.cpp ../litelt/rng.cpp ../litelt/io/weight_io.cpp ../litelt/io/bpe_tokenizer.cpp)
target_link_libraries(litelt_tests PRIVATE ${LITELT_EIGEN})
add_test(NAME litelt_tests COMMAND litelt_tests)
