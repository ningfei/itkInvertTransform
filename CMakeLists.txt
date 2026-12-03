cmake_minimum_required(VERSION 3.16)

if(POLICY CMP0091)
  cmake_policy(SET CMP0091 NEW)
endif()

project(itkInvertTransform VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(_superbuild_default ON)
if(DEFINED ITK_DIR AND NOT "${ITK_DIR}" STREQUAL "")
  set(_superbuild_default OFF)
endif()

option(ITK_INVERT_SUPERBUILD "Automatically download and build minimal static ITK via ExternalProject" ${_superbuild_default})
option(BUILD_TESTING "Build unit tests" ON)
option(ITK_INVERT_STATIC_LIBSTDCPP "Statically link libstdc++ and libgcc on Linux" ON)

if(ITK_INVERT_SUPERBUILD)
  include(${CMAKE_CURRENT_SOURCE_DIR}/SuperBuild.cmake)
  return()
endif()

find_package(ITK REQUIRED COMPONENTS
  ITKCommon
  ITKTransform
  ITKDisplacementField
  ITKImageFunction
  ITKIOImageBase
  ITKIONIFTI
  ITKIONRRD
  ITKIOMeta
  ITKIOTransformBase
  ITKIOTransformHDF5
  ITKIOTransformInsightLegacy
  ITKIOTransformMatlab
)
include(${ITK_USE_FILE})

add_executable(itkInvertTransform src/main.cpp)
target_link_libraries(itkInvertTransform PRIVATE ${ITK_LIBRARIES})

if(UNIX AND NOT APPLE AND ITK_INVERT_STATIC_LIBSTDCPP)
  target_link_options(itkInvertTransform PRIVATE -static-libstdc++ -static-libgcc)
endif()

if(MSVC)
  target_compile_options(itkInvertTransform PRIVATE /W3 /bigobj)
else()
  target_compile_options(itkInvertTransform PRIVATE -Wall -Wextra)
endif()

install(TARGETS itkInvertTransform RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_invert_transform tests/test_invert_transform.cpp)
  target_link_libraries(test_invert_transform PRIVATE ${ITK_LIBRARIES})
  if(UNIX AND NOT APPLE AND ITK_INVERT_STATIC_LIBSTDCPP)
    target_link_options(test_invert_transform PRIVATE -static-libstdc++ -static-libgcc)
  endif()
  add_test(
    NAME itkInvertTransformTests
    COMMAND test_invert_transform $<TARGET_FILE:itkInvertTransform> ${CMAKE_CURRENT_BINARY_DIR}/test_data
  )
endif()
