cmake_minimum_required(VERSION 3.20)

# Fast American pricers, their benchmark, and the dataset generator (task 10A). Linux x86-64 only.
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
    src/contract_file.cpp
    src/math.cpp
    src/pde.cpp
    src/table.cpp
    src/trees.cpp
)
set(DP_FAST_WARNINGS -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)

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

function(dp_fast_library name)
    add_library(${name} STATIC ${DP_FAST_SOURCES})
    target_compile_features(${name} PUBLIC cxx_std_20)
    target_include_directories(${name} PUBLIC include ../include)
    target_compile_options(${name} PUBLIC ${ARGN} PRIVATE ${DP_FAST_WARNINGS})
endfunction()
dp_fast_library(dp_fast ${DP_FAST_NATIVE_FLAGS})
dp_fast_library(dp_fast_portable ${DP_FAST_PORTABLE_FLAGS})
target_compile_definitions(dp_fast_portable PUBLIC DP_FAST_PORTABLE)

foreach(library dp_fast dp_fast_portable)
    foreach(subject math pricers)
        set(name ${library}_test_${subject})
        add_executable(${name} tests/test_${subject}.cpp)
        target_link_libraries(${name} PRIVATE ${library} dp::core)
        target_compile_options(${name} PRIVATE ${DP_FAST_WARNINGS})
        target_compile_definitions(${name} PRIVATE DP_FAST_DATA="${PROJECT_SOURCE_DIR}/data")
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
endforeach()

# The dataset generator and the test of its random contracts, in the portable build only.
add_executable(dp_generate apps/generate.cpp)
target_link_libraries(dp_generate PRIVATE dp_fast_portable)
target_compile_options(dp_generate PRIVATE ${DP_FAST_WARNINGS})
string(JOIN " " flags -O3 ${DP_FAST_PORTABLE_FLAGS})
target_compile_definitions(dp_generate PRIVATE DP_FAST_FLAGS="${flags}")
add_executable(dp_fast_portable_test_sampling tests/test_sampling.cpp)
target_link_libraries(dp_fast_portable_test_sampling PRIVATE dp_fast_portable)
target_compile_options(dp_fast_portable_test_sampling PRIVATE ${DP_FAST_WARNINGS})
add_test(NAME dp_fast_portable_test_sampling COMMAND dp_fast_portable_test_sampling)

find_package(Threads REQUIRED)
foreach(program benchmark compare_labels)
    add_executable(dp_${program} apps/${program}.cpp)
    target_link_libraries(dp_${program} PRIVATE dp_fast dp::core Threads::Threads)
    target_compile_options(dp_${program} PRIVATE ${DP_FAST_WARNINGS})
endforeach()
target_compile_definitions(dp_benchmark PRIVATE DP_FAST_FLAGS="-O3 ${DP_FAST_NATIVE_FLAGS}")
