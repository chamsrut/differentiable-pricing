cmake_minimum_required(VERSION 3.20)

# Fast American pricers, their benchmark, and the dataset generator (task 10A), the pricer that uses a
# small network (task 10B), and prices for stocks with cash dividends (task 10C). Linux x86-64 only.
#
# The root CMakeLists.txt is locked by checksum, so this is a separate project that includes the
# root one and links the project's own engines from it, unchanged.
project(dp_fast LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(DP_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory(../.. ${CMAKE_CURRENT_BINARY_DIR}/root EXCLUDE_FROM_ALL)
enable_testing()

set(
    DP_FAST_SOURCES
    src/alo.cpp
    src/approximations.cpp
    src/boundary.cpp
    src/boundary_table.cpp
    src/call_steps.cpp
    src/contract_file.cpp
    src/dividend_model.cpp
    src/dividend_option.cpp
    src/dividend_put.cpp
    src/math.cpp
    src/model_file.cpp
    src/network.cpp
    src/pde.cpp
    src/sha256.cpp
    src/table.cpp
    src/trees.cpp
)
# Without AVX-512, a vector of sixteen floats is passed in memory. GCC notes that other flags would
# change that, but every program here is built with the same flags as its library.
set(DP_FAST_WARNINGS -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -Wno-psabi)

# The same sources are built twice.
#
# dp_fast uses every instruction this machine has. The benchmark uses it, and the project's own
# engines get the same flags, so that no method is timed at a disadvantage.
#
# dp_fast_portable uses a fixed instruction set and never fuses a multiplication with an addition,
# so its results are identical on every x86-64 machine with AVX2. The generator uses it.
set(DP_FAST_NATIVE_FLAGS -march=native)
set(DP_FAST_PORTABLE_FLAGS -march=x86-64-v3 -ffp-contract=off)
target_compile_options(dp_core PRIVATE ${DP_FAST_NATIVE_FLAGS})

# A cloud machine can come back with another processor and with the old build folder. The old programs
# would then be slow, or would not run at all. So a digest of what "native" means to the compiler
# here is a part of the flags, and when it changes, everything is compiled again.
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -march=native "-###" -E -x c++ /dev/null
                OUTPUT_QUIET ERROR_VARIABLE DP_FAST_PROCESSOR)
string(MD5 DP_FAST_PROCESSOR "${DP_FAST_PROCESSOR}")
target_compile_definitions(dp_core PRIVATE DP_FAST_PROCESSOR="${DP_FAST_PROCESSOR}")

# The speed of a short loop can depend on the address where it starts, and any change to the code can
# move it. So the loops of the trees always start at a multiple of 64 bytes.
set(DP_FAST_TREE_FLAGS -falign-loops=64)
target_compile_options(dp_core PRIVATE ${DP_FAST_TREE_FLAGS})
set_source_files_properties(src/trees.cpp PROPERTIES COMPILE_OPTIONS ${DP_FAST_TREE_FLAGS})

function(dp_fast_library name)
    add_library(${name} STATIC ${DP_FAST_SOURCES})
    target_compile_features(${name} PUBLIC cxx_std_20)
    target_include_directories(${name} PUBLIC include ../include)
    target_compile_options(${name} PUBLIC ${ARGN} PRIVATE ${DP_FAST_WARNINGS})
endfunction()
dp_fast_library(dp_fast ${DP_FAST_NATIVE_FLAGS})
target_compile_definitions(dp_fast PUBLIC DP_FAST_PROCESSOR="${DP_FAST_PROCESSOR}")
dp_fast_library(dp_fast_portable ${DP_FAST_PORTABLE_FLAGS})
target_compile_definitions(dp_fast_portable PUBLIC DP_FAST_PORTABLE)

# With other flags, the portable build could give other results, so it must not compile.
add_test(NAME dp_fast_portable_refuses_avx512
         COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -DDP_FAST_PORTABLE -mavx512f -fsyntax-only
                 -x c++ ${PROJECT_SOURCE_DIR}/include/dp/fast/simd.hpp)
set_tests_properties(dp_fast_portable_refuses_avx512 PROPERTIES
                     PASS_REGULAR_EXPRESSION "must not use AVX-512")

# Reports name the flags that the compiler really got.
string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type)
separate_arguments(DP_FAST_COMMON_FLAGS UNIX_COMMAND
                   "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type}}")
function(dp_fast_record_flags program)
    string(JOIN " " flags ${DP_FAST_COMMON_FLAGS} ${ARGN})
    target_compile_definitions(${program} PRIVATE DP_FAST_FLAGS="${flags}")
endfunction()

foreach(library dp_fast dp_fast_portable)
    foreach(subject math pricers boundary network dividend_put wide dividend_curves dividend_network
                    dividend_waiting dividend_formula dividend_model call_steps dividend_option)
        set(name ${library}_test_${subject})
        add_executable(${name} tests/test_${subject}.cpp)
        target_link_libraries(${name} PRIVATE ${library} dp::core)
        target_compile_options(${name} PRIVATE ${DP_FAST_WARNINGS})
        target_compile_definitions(${name} PRIVATE DP_FAST_DATA="${PROJECT_SOURCE_DIR}/data"
                                   DP_FAST_MODELS="${PROJECT_SOURCE_DIR}/tests/models")
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
endforeach()

# The programs that write labels, and the tests of their random contracts, in the portable build only.
foreach(program generate near_boundary)
    add_executable(dp_${program} apps/${program}.cpp)
    target_link_libraries(dp_${program} PRIVATE dp_fast_portable)
    target_compile_options(dp_${program} PRIVATE ${DP_FAST_WARNINGS})
endforeach()
dp_fast_record_flags(dp_generate ${DP_FAST_PORTABLE_FLAGS})
foreach(subject sampling dividend_sampling dividend_calls price_lines)
    set(name dp_fast_portable_test_${subject})
    add_executable(${name} tests/test_${subject}.cpp)
    target_link_libraries(${name} PRIVATE dp_fast_portable dp::core)
    target_compile_options(${name} PRIVATE ${DP_FAST_WARNINGS})
    add_test(NAME ${name} COMMAND ${name})
endforeach()

find_package(Threads REQUIRED)
foreach(program compare_dividend_labels generate_dividends reprice_dividends)
    add_executable(dp_${program} apps/${program}.cpp)
    target_link_libraries(dp_${program} PRIVATE dp_fast_portable Threads::Threads)
    target_compile_options(dp_${program} PRIVATE ${DP_FAST_WARNINGS})
endforeach()
dp_fast_record_flags(dp_generate_dividends ${DP_FAST_PORTABLE_FLAGS})
# The formula has other code for processors without AVX-512, so it is checked with both libraries.
foreach(library dp_fast dp_fast_portable)
    string(REPLACE dp_fast dp_check_dividend_formula name ${library})
    add_executable(${name} apps/check_dividend_formula.cpp)
    target_link_libraries(${name} PRIVATE ${library} Threads::Threads)
    target_compile_options(${name} PRIVATE ${DP_FAST_WARNINGS})
endforeach()
foreach(program all_cores benchmark check_dividend_shape compare_labels price
                price_dividend_options price_dividends time)
    add_executable(dp_${program} apps/${program}.cpp)
    target_link_libraries(dp_${program} PRIVATE dp_fast dp::core Threads::Threads)
    target_compile_options(dp_${program} PRIVATE ${DP_FAST_WARNINGS})
endforeach()
# Python loads this one. It cannot use the libraries above, because they are made for programs.
add_library(dp_dividend_training SHARED apps/dividend_training.cpp src/math.cpp)
target_compile_features(dp_dividend_training PRIVATE cxx_std_20)
target_include_directories(dp_dividend_training PRIVATE include ../include)
target_compile_options(dp_dividend_training PRIVATE ${DP_FAST_NATIVE_FLAGS} ${DP_FAST_WARNINGS})
set_target_properties(dp_dividend_training PROPERTIES PREFIX "" SUFFIX "")
add_executable(dp_fast_test_timing tests/test_timing.cpp)
target_link_libraries(dp_fast_test_timing PRIVATE dp_fast dp::core Threads::Threads)
target_compile_options(dp_fast_test_timing PRIVATE ${DP_FAST_WARNINGS})
target_compile_definitions(dp_fast_test_timing PRIVATE DP_FAST_DATA="${PROJECT_SOURCE_DIR}/data"
                           DP_FAST_MODELS="${PROJECT_SOURCE_DIR}/tests/models")
add_test(NAME dp_fast_test_timing COMMAND dp_fast_test_timing)
dp_fast_record_flags(dp_benchmark ${DP_FAST_NATIVE_FLAGS} ${DP_FAST_TREE_FLAGS})
dp_fast_record_flags(dp_time ${DP_FAST_NATIVE_FLAGS} ${DP_FAST_TREE_FLAGS})

# Run both on a few contracts, to see that they work. The last contract, from the stress list, needs
# more steps than the coarsest trees have.
file(STRINGS data/random.csv lines LIMIT_COUNT 9)
list(APPEND lines "put,94.17,95.41,4.507145,0.059507,0.0033,0.030664,1.24")
list(JOIN lines "\n" text)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/few.csv "${text}\n")
add_test(NAME dp_benchmark_runs
         COMMAND dp_benchmark ${CMAKE_CURRENT_BINARY_DIR}/few.csv --errors)
add_test(NAME dp_compare_labels_runs
         COMMAND dp_compare_labels ${CMAKE_CURRENT_BINARY_DIR}/few.csv 16 10 16 96)
add_test(NAME dp_compare_labels_runs_one_method
         COMMAND dp_compare_labels ${CMAKE_CURRENT_BINARY_DIR}/few.csv 16 10 16 96 grid 200 400)
add_test(NAME dp_compare_dividend_labels_runs
         COMMAND sh -c "$<TARGET_FILE:dp_compare_dividend_labels> < ${PROJECT_SOURCE_DIR}/tests/dividend_labels.txt")
# This program needs no grids of the PDE.
foreach(program dp_check_dividend_formula dp_check_dividend_formula_portable)
    add_test(NAME ${program}_runs
             COMMAND sh -c "grep -v grids ${PROJECT_SOURCE_DIR}/tests/dividend_labels.txt | $<TARGET_FILE:${program}>")
endforeach()
add_test(NAME dp_check_dividend_shape_runs
         COMMAND sh -c "grep -v grids ${PROJECT_SOURCE_DIR}/tests/dividend_labels.txt | cat - ${PROJECT_SOURCE_DIR}/tests/dividend_shape.txt | $<TARGET_FILE:dp_check_dividend_shape> ${PROJECT_SOURCE_DIR}/tests/models/dividends_32")
