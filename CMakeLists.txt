cmake_minimum_required(VERSION 3.20)

project(
    gen_crowds
    VERSION 0.1.0
    LANGUAGES CXX
)

option(GEN_CROWDS_BUILD_PYTHON "Build the Python extension module" ON)
option(GEN_CROWDS_BUILD_CPP_TESTS "Build standalone C++ tests" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(gen_crowds_core STATIC
    cpp/src/version.cpp
    cpp/src/nav/nav_mesh.cpp
    cpp/src/nav/clearance.cpp
    cpp/src/nav/pathfinder.cpp
    cpp/src/nav/prep.cpp
    cpp/src/sim/spatial_hash.cpp
    cpp/src/sim/steering.cpp
    cpp/src/sim/kinematics.cpp
    cpp/src/sim/world_stepper.cpp
)
add_library(gen_crowds::core ALIAS gen_crowds_core)

target_include_directories(gen_crowds_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/cpp/third_party"
)

target_compile_definitions(gen_crowds_core
    PRIVATE
        GEN_CROWDS_VERSION="${PROJECT_VERSION}"
)

if(MSVC)
    target_compile_options(gen_crowds_core PUBLIC /Zc:__cplusplus)
endif()

if(GEN_CROWDS_BUILD_PYTHON)
    find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nanobind_cmake_result
    )
    if(NOT nanobind_cmake_result EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind CMake directory via '${Python_EXECUTABLE} -m nanobind --cmake_dir'")
    endif()

    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_core
        cpp/bindings/module.cpp
    )
    target_link_libraries(_core PRIVATE gen_crowds::core)

    install(TARGETS _core LIBRARY DESTINATION gen_crowds)
endif()

if(GEN_CROWDS_BUILD_CPP_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(tests/cpp)
    endif()
endif()
