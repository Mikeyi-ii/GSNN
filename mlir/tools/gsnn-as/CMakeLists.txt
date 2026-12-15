add_executable(gsnn-as gsnn-as.cpp Assembler.cpp GNXWriter.cpp)
target_include_directories(gsnn-as PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
