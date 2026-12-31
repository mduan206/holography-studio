cmake_minimum_required(VERSION 3.20)
project(holoresnet_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

pybind11_add_module(_holoresnet_core MODULE
    src/contour_core.cpp
    src/morph_core.cpp
    src/bindings.cpp
)

target_include_directories(_holoresnet_core PRIVATE src)
target_link_libraries(_holoresnet_core PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(_holoresnet_core PRIVATE /O2 /arch:AVX2 /fp:precise /W3 /EHsc /bigobj)
else()
    target_compile_options(_holoresnet_core PRIVATE -O3 -mavx2 -mfma -Wall -Wextra)
endif()

set_target_properties(_holoresnet_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
)
