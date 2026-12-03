cmake_minimum_required(VERSION 3.16)
project(AutoRESuM)

find_package(Geant4 REQUIRED ui_all vis_all)
include(${Geant4_USE_FILE})

include_directories(${PROJECT_SOURCE_DIR}/include)

file(GLOB sources ${PROJECT_SOURCE_DIR}/src/*.cc)
file(GLOB headers ${PROJECT_SOURCE_DIR}/include/*.hh)

add_executable(AutoRESuM main.cc ${sources} ${headers})
target_link_libraries(AutoRESuM ${Geant4_LIBRARIES})

# Interactive mode (no macro argument) runs vis.mac from the working directory
configure_file(${PROJECT_SOURCE_DIR}/vis.mac ${PROJECT_BINARY_DIR}/vis.mac COPYONLY)
