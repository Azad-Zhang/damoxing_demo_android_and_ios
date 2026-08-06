cmake_minimum_required(VERSION 3.22.1)
project(mediatek_nnapi LANGUAGES CXX)

add_library(mediatek_nnapi SHARED mediatek_nnapi_jni.cpp)
target_compile_features(mediatek_nnapi PRIVATE cxx_std_17)
target_compile_options(mediatek_nnapi PRIVATE -O3 -ffast-math)
target_link_libraries(mediatek_nnapi PRIVATE android dl log neuralnetworks)

set(CRISPASR_SOURCE_ROOT "" CACHE PATH "CrispASR source tree used for GGML headers")
if(NOT EXISTS "${CRISPASR_SOURCE_ROOT}/ggml/include/ggml-vulkan.h")
    message(FATAL_ERROR "CRISPASR_SOURCE_ROOT must contain ggml/include/ggml-vulkan.h")
endif()

set(PREBUILT_JNI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../app/src/main/jniLibs/${ANDROID_ABI}")
foreach(GGML_LIBRARY IN ITEMS ggml ggml-base ggml-vulkan)
    add_library(${GGML_LIBRARY} SHARED IMPORTED)
    set_target_properties(
        ${GGML_LIBRARY}
        PROPERTIES IMPORTED_LOCATION "${PREBUILT_JNI_DIR}/lib${GGML_LIBRARY}.so"
    )
endforeach()

target_include_directories(mediatek_nnapi PRIVATE "${CRISPASR_SOURCE_ROOT}/ggml/include")
target_compile_definitions(mediatek_nnapi PRIVATE MEDIATEK_HAS_GGML_VULKAN=1)
target_link_libraries(mediatek_nnapi PRIVATE ggml-vulkan ggml-base ggml)
