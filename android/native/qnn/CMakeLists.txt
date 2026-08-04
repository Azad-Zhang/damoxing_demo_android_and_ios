cmake_minimum_required(VERSION 3.22.1)
project(parakeet_qnn LANGUAGES CXX)

if(NOT QNN_SDK_ROOT OR NOT EXISTS "${QNN_SDK_ROOT}/include/QNN/QnnInterface.h")
    message(FATAL_ERROR "QNN_SDK_ROOT must point to a QAIRT SDK when building the Android QNN worktree")
endif()

add_library(parakeet_qnn SHARED parakeet_qnn_jni.cpp)
target_include_directories(parakeet_qnn PRIVATE
    "${QNN_SDK_ROOT}/include/QNN"
    "${QNN_SDK_ROOT}/include/QNN/System"
)
target_link_libraries(parakeet_qnn PRIVATE android log dl)
