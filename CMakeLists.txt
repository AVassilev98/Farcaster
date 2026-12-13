cmake_minimum_required(VERSION 3.24)
# CXX is needed at the top level: KTX-Software (via Photon) uses C++
# compile features, which CMake can only resolve for top-level languages.
project(Farcaster LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJC)
endif()

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE AND NOT DEFINED ENV{VULKAN_SDK})
    execute_process(
        COMMAND brew --prefix vulkan-loader
        OUTPUT_VARIABLE VULKAN_LOADER_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND brew --prefix molten-vk
        OUTPUT_VARIABLE MOLTENVK_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND brew --prefix vulkan-headers
        OUTPUT_VARIABLE VULKAN_HEADERS_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(VULKAN_LOADER_PREFIX)
        set(Vulkan_LIBRARY     "${VULKAN_LOADER_PREFIX}/lib/libvulkan.dylib"  CACHE PATH "" FORCE)
        set(Vulkan_INCLUDE_DIR "${VULKAN_HEADERS_PREFIX}/include"             CACHE PATH "" FORCE)
        list(APPEND CMAKE_BUILD_RPATH "${VULKAN_LOADER_PREFIX}/lib")
    elseif(MOLTENVK_PREFIX)
        set(Vulkan_LIBRARY     "${MOLTENVK_PREFIX}/lib/libMoltenVK.dylib" CACHE PATH "" FORCE)
        set(Vulkan_INCLUDE_DIR "${MOLTENVK_PREFIX}/libexec/include"       CACHE PATH "" FORCE)
        list(APPEND CMAKE_BUILD_RPATH "${MOLTENVK_PREFIX}/lib")
    endif()
endif()
find_package(Vulkan REQUIRED)

add_subdirectory(external/Photon)

# The `ktx` tool, for converting the Sponza textures below (KTX::ktx_tool).
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/KtxTool.cmake)

file(GLOB_RECURSE SOURCES src/*.c)
if(APPLE)
    # Display queries (HDR headroom) through AppKit.
    list(APPEND SOURCES src/platform_macos.m)
endif()
add_executable(${PROJECT_NAME} ${SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    photon
)
if(APPLE)
    target_link_libraries(${PROJECT_NAME} PRIVATE "-framework AppKit")
endif()


set(SHADER_SOURCES
    shaders/triangle.slang
    shaders/shadow.slang
    shaders/sky.slang
    shaders/forward.slang
    shaders/ssao.slang
    shaders/composite.slang
    shaders/ssgi.slang
    shaders/bloom_down.slang
    shaders/bloom_up.slang
    shaders/tonemap.slang
    shaders/taa.slang
    shaders/volumetric.slang
    shaders/volumetric_apply.slang
    shaders/ssr.slang
    shaders/exposure.slang
)
set(SHADER_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/shading.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/screenspace.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/bloom.slang
)

set(SHADER_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUTPUT_DIR})

foreach(SHADER ${SHADER_SOURCES})
    get_filename_component(SHADER_NAME ${SHADER} NAME)
    string(REPLACE ".slang" ".spv" OUTPUT_NAME ${SHADER_NAME})

    set(OUTPUT_FILE ${SHADER_OUTPUT_DIR}/${OUTPUT_NAME})

    add_custom_command(
        OUTPUT  ${OUTPUT_FILE}
        COMMAND ${SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER} -o ${OUTPUT_FILE} -target spirv -fvk-use-scalar-layout
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER} ${SHADER_INCLUDES}
        COMMENT "Compiling ${SHADER}"
    )

    list(APPEND SHADER_OUTPUTS ${OUTPUT_FILE})
endforeach()

add_custom_target(${PROJECT_NAME}Shaders ALL DEPENDS ${SHADER_OUTPUTS})
add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}Shaders)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    SHADER_DIR="${SHADER_OUTPUT_DIR}"
    ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)

# ---- Asset downloads --------------------------------------------------------
set(ASSET_DIR ${CMAKE_CURRENT_SOURCE_DIR}/assets)
set(SPONZA_DIR ${ASSET_DIR}/sponza)
set(SPONZA_STAMP ${SPONZA_DIR}/.downloaded)
set(CURTAINS_STAMP ${SPONZA_DIR}/.curtains_downloaded)

add_custom_command(
    OUTPUT  ${SPONZA_STAMP}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SPONZA_DIR}
    COMMAND curl -L -o ${SPONZA_DIR}/sponza_base.zip
            "https://cdrdv2.intel.com/v1/dl/getContent/830833"
    COMMAND ${CMAKE_COMMAND} -E chdir ${SPONZA_DIR}
            ${CMAKE_COMMAND} -E tar xf ${SPONZA_DIR}/sponza_base.zip --format=zip
    COMMAND ${CMAKE_COMMAND} -E rm ${SPONZA_DIR}/sponza_base.zip
    COMMAND ${CMAKE_COMMAND} -E touch ${SPONZA_STAMP}
    COMMENT "Downloading Intel Sponza base scene"
)

add_custom_command(
    OUTPUT  ${CURTAINS_STAMP}
    DEPENDS ${SPONZA_STAMP}
    COMMAND curl -L -o ${SPONZA_DIR}/curtains.zip
            "https://cdrdv2.intel.com/v1/dl/getContent/726650"
    COMMAND ${CMAKE_COMMAND} -E chdir ${SPONZA_DIR}
            ${CMAKE_COMMAND} -E tar xf ${SPONZA_DIR}/curtains.zip --format=zip
    COMMAND ${CMAKE_COMMAND} -E rm ${SPONZA_DIR}/curtains.zip
    COMMAND ${CMAKE_COMMAND} -E touch ${CURTAINS_STAMP}
    COMMENT "Downloading Intel Sponza colorful curtains add-on"
)

# Convert the PNG textures to GPU-ready KTX2 (BC7, with mips) once, after the
# downloads. The PNGs stay, and the loader falls back to them for any texture
# that has no .ktx2. To force a full re-conversion, delete this stamp and the
# .ktx2 files (the script skips any BC7 .ktx2 that is newer than its PNG).
set(KTX2_STAMP ${SPONZA_DIR}/.ktx2_bc7_converted)
add_custom_command(
    OUTPUT  ${KTX2_STAMP}
    DEPENDS ${SPONZA_STAMP} ${CURTAINS_STAMP}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/convert_textures.sh
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/scripts/convert_textures.sh
            $<TARGET_FILE:KTX::ktx_tool>
            ${SPONZA_DIR}/main_sponza/textures
            ${SPONZA_DIR}/pkg_a_curtains/textures
    COMMAND ${CMAKE_COMMAND} -E touch ${KTX2_STAMP}
    COMMENT "Converting Sponza textures to KTX2 (one-time, takes several minutes)"
    USES_TERMINAL
)

# Bake the Sponza geometry (and the curtains add-on) once: the assimp import and processing (~0.7 s at
# every launch otherwise) happen here, and the app loads the result
# directly. Depending on the tool target re-bakes whenever Photon's mesh
# code changes.
set(SPONZA_GLTF ${SPONZA_DIR}/main_sponza/NewSponza_Main_glTF_003.gltf)
set(SPONZA_MESH ${SPONZA_DIR}/main_sponza/NewSponza_Main_glTF_003.phmesh)
add_custom_command(
    OUTPUT  ${SPONZA_MESH}
    DEPENDS ${SPONZA_STAMP} photon_bake_mesh
    COMMAND $<TARGET_FILE:photon_bake_mesh> ${SPONZA_GLTF} ${SPONZA_MESH}
    COMMENT "Baking Sponza geometry"
)
set(CURTAINS_GLTF ${SPONZA_DIR}/pkg_a_curtains/NewSponza_Curtains_glTF.gltf)
set(CURTAINS_MESH ${SPONZA_DIR}/pkg_a_curtains/NewSponza_Curtains_glTF.phmesh)
add_custom_command(
    OUTPUT  ${CURTAINS_MESH}
    DEPENDS ${CURTAINS_STAMP} photon_bake_mesh
    COMMAND $<TARGET_FILE:photon_bake_mesh> ${CURTAINS_GLTF} ${CURTAINS_MESH}
    COMMENT "Baking Sponza curtains geometry"
)

add_custom_target(${PROJECT_NAME}Assets DEPENDS ${SPONZA_STAMP} ${CURTAINS_STAMP} ${KTX2_STAMP} ${SPONZA_MESH} ${CURTAINS_MESH})
add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}Assets)
