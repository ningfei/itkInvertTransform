include(ExternalProject)

set(ITK_VERSION "5.4.8" CACHE STRING "ITK version to build in SuperBuild")
set(ITK_DOWNLOAD_URL
  "https://github.com/InsightSoftwareConsortium/ITK/archive/refs/tags/v${ITK_VERSION}.tar.gz"
  CACHE STRING "URL for ITK source archive"
)

set(ITK_INSTALL_DIR "${CMAKE_BINARY_DIR}/ITK-install" CACHE PATH "Install prefix for minimal static ITK")

set(_common_cmake_args
  -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
  -DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}
  -DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}
  -DCMAKE_CXX_STANDARD:STRING=17
)

if(APPLE)
  if(CMAKE_OSX_ARCHITECTURES)
    string(REPLACE ";" "|" _osx_archs "${CMAKE_OSX_ARCHITECTURES}")
    list(APPEND _common_cmake_args -DCMAKE_OSX_ARCHITECTURES:STRING=${_osx_archs})
  endif()
  if(CMAKE_OSX_DEPLOYMENT_TARGET)
    list(APPEND _common_cmake_args -DCMAKE_OSX_DEPLOYMENT_TARGET:STRING=${CMAKE_OSX_DEPLOYMENT_TARGET})
  endif()
  if(CMAKE_OSX_SYSROOT)
    list(APPEND _common_cmake_args -DCMAKE_OSX_SYSROOT:PATH=${CMAKE_OSX_SYSROOT})
  endif()
endif()

if(MSVC AND CMAKE_MSVC_RUNTIME_LIBRARY)
  list(APPEND _common_cmake_args -DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=${CMAKE_MSVC_RUNTIME_LIBRARY})
  if(CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreaded")
    list(APPEND _common_cmake_args -DITK_MSVC_STATIC_RUNTIME_LIBRARY:BOOL=ON)
  endif()
endif()

ExternalProject_Add(ITK
  URL "${ITK_DOWNLOAD_URL}"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  PREFIX "${CMAKE_BINARY_DIR}/ITK-prefix"
  SOURCE_DIR "${CMAKE_BINARY_DIR}/ITK-src"
  BINARY_DIR "${CMAKE_BINARY_DIR}/ITK-build"
  INSTALL_DIR "${ITK_INSTALL_DIR}"
  LIST_SEPARATOR |
  CMAKE_ARGS
    ${_common_cmake_args}
    -DCMAKE_INSTALL_PREFIX:PATH=${ITK_INSTALL_DIR}
    -DBUILD_SHARED_LIBS:BOOL=OFF
    -DBUILD_TESTING:BOOL=OFF
    -DBUILD_EXAMPLES:BOOL=OFF
    -DITK_BUILD_DEFAULT_MODULES:BOOL=OFF
    -DModule_ITKCommon:BOOL=ON
    -DModule_ITKTransform:BOOL=ON
    -DModule_ITKDisplacementField:BOOL=ON
    -DModule_ITKImageFunction:BOOL=ON
    -DModule_ITKIOImageBase:BOOL=ON
    -DModule_ITKIONIFTI:BOOL=ON
    -DModule_ITKIONRRD:BOOL=ON
    -DModule_ITKIOMeta:BOOL=ON
    -DModule_ITKIOTransformBase:BOOL=ON
    -DModule_ITKIOTransformHDF5:BOOL=ON
    -DModule_ITKIOTransformInsightLegacy:BOOL=ON
    -DModule_ITKIOTransformMatlab:BOOL=ON
    -DITK_LEGACY_REMOVE:BOOL=ON
)

string(REGEX MATCH "^[0-9]+\\.[0-9]+" _itk_major_minor "${ITK_VERSION}")
set(_itk_cmake_dir "${ITK_INSTALL_DIR}/lib/cmake/ITK-${_itk_major_minor}")

ExternalProject_Add(itkInvertTransform_inner
  DEPENDS ITK
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  BINARY_DIR "${CMAKE_BINARY_DIR}/itkInvertTransform-build"
  INSTALL_COMMAND ""
  LIST_SEPARATOR |
  CMAKE_ARGS
    ${_common_cmake_args}
    -DITK_INVERT_SUPERBUILD:BOOL=OFF
    -DITK_DIR:PATH=${_itk_cmake_dir}
    -DBUILD_TESTING:BOOL=${BUILD_TESTING}
    -DITK_INVERT_STATIC_LIBSTDCPP:BOOL=${ITK_INVERT_STATIC_LIBSTDCPP}
    -DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_INSTALL_PREFIX}
  BUILD_ALWAYS TRUE
)
