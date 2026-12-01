cmake_minimum_required(VERSION 3.16)
project(drawing_demo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GTKMM REQUIRED IMPORTED_TARGET gtkmm-4.0)

find_package(ROOT REQUIRED)
include(${ROOT_USE_FILE})

add_executable(gtk4canv main.cpp)
target_link_libraries(gtk4canv PRIVATE PkgConfig::GTKMM ${ROOT_LIBRARIES} ROOT::Gpad ROOT::ROOTGtk4Canvas)
