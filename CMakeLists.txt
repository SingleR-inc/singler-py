cmake_minimum_required(VERSION 3.24)

project(singler
    VERSION 1.0.0
    DESCRIPTION "Building the singler shared library"
    LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_lib_singler
    lib/find_classic_markers.cpp
    lib/train_single.cpp
    lib/classify_single.cpp
#    lib/train_integrated.cpp
#    lib/classify_integrated.cpp
    lib/init.cpp
)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import assorthead; print(assorthead.includes())"
    OUTPUT_VARIABLE ASSORTHEAD_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_singler PRIVATE "${ASSORTHEAD_INCLUDE_DIR}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import mattress; print(mattress.includes())"
    OUTPUT_VARIABLE MATTRESS_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_singler PRIVATE "${MATTRESS_INCLUDE_DIR}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_lib_singler PRIVATE -Wall -Wpedantic -Wextra)
endif()

set_property(TARGET _lib_singler PROPERTY CXX_STANDARD 17)
install(TARGETS _lib_singler LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
