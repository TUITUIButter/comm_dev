cmake_minimum_required(VERSION 3.16)
project(comm_topology LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(jsoncpp CONFIG REQUIRED)

add_library(topology STATIC src/topology.cpp src/topology_json.cpp)
target_include_directories(topology PUBLIC src)
target_link_libraries(topology PRIVATE JsonCpp::JsonCpp)

add_executable(topo src/main.cpp)
target_link_libraries(topo PRIVATE topology)
if(MINGW)
    target_link_options(topo PRIVATE -municode)
endif()

add_library(atlas_allgather STATIC src/allgather.cpp src/allgather_fabric.cpp src/allgather_world.cpp src/allgather_partition.cpp)
target_link_libraries(atlas_allgather PUBLIC topology)

add_executable(allgather src/allgather_main.cpp)
target_link_libraries(allgather PRIVATE atlas_allgather)

add_library(collectives STATIC src/collective.cpp src/collective_graph.cpp src/collective_fabric.cpp)
target_link_libraries(collectives PUBLIC atlas_allgather)
add_executable(collective src/collective_main.cpp)
target_link_libraries(collective PRIVATE collectives JsonCpp::JsonCpp)

include(CTest)
if(BUILD_TESTING)
    add_executable(collective_test tests/collective_test.cpp)
    target_link_libraries(collective_test PRIVATE collectives)
    add_test(NAME collective_four_card COMMAND collective_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/collective-4.jsonc")
    add_test(NAME collective_atlas_hand_checks COMMAND collective_test --atlas
        "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-1024.jsonc" "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-131072.jsonc")
    add_executable(topology_test tests/topology_test.cpp)
    target_link_libraries(topology_test PRIVATE topology)
    add_test(NAME topology_roundtrip COMMAND topology_test "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-1024.jsonc")
    add_executable(allgather_test tests/allgather_test.cpp)
    target_link_libraries(allgather_test PRIVATE atlas_allgather)
    add_test(NAME atlas_allgather COMMAND allgather_test "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-1024.jsonc")
    add_executable(allgather_cluster_test tests/allgather_cluster_test.cpp)
    target_link_libraries(allgather_cluster_test PRIVATE atlas_allgather)
    add_test(NAME atlas_cluster_allgather COMMAND allgather_cluster_test "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-131072.jsonc")
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME collective_reference COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/collective_reference.py" "$<TARGET_FILE:collective>" "${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME allgather_small_reference COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/allgather_small_reference.py" "$<TARGET_FILE:allgather>"
            "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-1024.jsonc")
        add_test(NAME allgather_world_reference COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/allgather_small_reference.py" "$<TARGET_FILE:allgather>"
            "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-1024.jsonc" --world)
        add_test(NAME allgather_cluster_reference COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/allgather_cluster_reference.py" "$<TARGET_FILE:allgather>"
            "${CMAKE_CURRENT_SOURCE_DIR}/topo-atlas950-131072.jsonc")
        if(Python3_VERSION VERSION_GREATER_EQUAL "3.10")
            add_test(NAME allgather_python_parity COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_parity.py" "$<TARGET_FILE:allgather>" "$<TARGET_FILE:topo>")
        endif()
    endif()
endif()
