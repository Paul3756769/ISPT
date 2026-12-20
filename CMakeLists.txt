cmake_minimum_required(VERSION 3.16)
project(InfiniteSwappingPT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_library(sim_io STATIC
    cpp/src/io/json_tools.cpp
    cpp/src/io/data_reader.cpp
)
target_include_directories(sim_io PUBLIC cpp/include)

add_executable(sim_tests cpp/tests/run_tests.cpp)
target_link_libraries(sim_tests PRIVATE sim_io OpenMP::OpenMP_CXX)
target_compile_options(sim_tests PRIVATE -Wall -Wextra)

add_executable(lj4_validation cpp/tests/run_lj4_validation.cpp)
target_link_libraries(lj4_validation PRIVATE sim_io OpenMP::OpenMP_CXX)
target_compile_options(lj4_validation PRIVATE -Wall -Wextra)

enable_testing()
add_test(NAME sim_tests COMMAND sim_tests)
add_test(NAME lj4_validation COMMAND lj4_validation)
