cmake_minimum_required(VERSION 3.20)
project(tides LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_path(TIDES_BOOST_INCLUDE_DIR boost/graph/adjacency_list.hpp REQUIRED)

set(TIDES_CORE_SOURCES
    src/ConfigLoader.cpp src/EventQueue.cpp src/GraphNetwork.cpp src/Heuristic.cpp
    src/HistoryEvent.cpp src/LegendLoader.cpp src/MarkovModel.cpp
    src/PortArrivalLedger.cpp src/Ship.cpp src/Simulation.cpp
    src/SimulationReport.cpp src/TidesRunner.cpp src/WarmStart.cpp)

add_library(tides_cjson_obj OBJECT third_party/cjson/cJSON.c)
set_target_properties(tides_cjson_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tides_cjson_obj PRIVATE third_party/cjson)
add_library(tides_core STATIC ${TIDES_CORE_SOURCES} $<TARGET_OBJECTS:tides_cjson_obj>)
set_target_properties(tides_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tides_core PUBLIC include src third_party/cjson ${TIDES_BOOST_INCLUDE_DIR})
add_library(tides_native SHARED src/tides_native.cpp)
set_target_properties(tides_native PROPERTIES OUTPUT_NAME "_tides_native" PREFIX "")
target_link_libraries(tides_native PRIVATE tides_core)

install(TARGETS tides_native LIBRARY DESTINATION tides RUNTIME DESTINATION tides)
install(DIRECTORY tides/ DESTINATION tides FILES_MATCHING PATTERN "*.py")
install(DIRECTORY data/ DESTINATION tides/data)
