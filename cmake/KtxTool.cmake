# Finds the `ktx` command-line tool from an installed KTX-Software release
# package (nothing is compiled) and provides it as the imported executable
# KTX::ktx_tool. It converts the textures to BC7 KTX2 at build time; the
# renderer reads those files itself, so libktx is not linked.
#
# Install the release package first:
#   Linux:  sudo apt install ./KTX-Software-<version>-Linux-<arch>.deb
#   macOS:  sudo installer -pkg KTX-Software-<version>-Darwin-<arch>.pkg -target /
# For an install somewhere else, set KTX_ROOT to its prefix.

set(KTX_MIN_VERSION 4.4)
set(KTX_ROOT "" CACHE PATH "Prefix of a KTX-Software install, if not in a standard location")

if(KTX_ROOT)
    set(_ktx_hints HINTS "${KTX_ROOT}")
endif()
find_program(KTX_TOOL ktx ${_ktx_hints} PATH_SUFFIXES bin)

if(NOT KTX_TOOL)
    message(FATAL_ERROR
        "KTX-Software ${KTX_MIN_VERSION}+ not found (no `ktx` tool).\n"
        "Install the package for your platform from "
        "https://github.com/KhronosGroup/KTX-Software/releases, e.g. on Ubuntu:\n"
        "  sudo apt install ./KTX-Software-4.4.2-Linux-x86_64.deb\n"
        "or set KTX_ROOT to where it is installed.")
endif()

# The conversion uses `ktx create --assign-tf` and `ktx transcode`, which
# need 4.4.
execute_process(
    COMMAND "${KTX_TOOL}" --version
    OUTPUT_VARIABLE _ktx_version_out
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REGEX MATCH "v([0-9]+\\.[0-9]+(\\.[0-9]+)?)" _ktx_match "${_ktx_version_out}")
set(KTX_VERSION "${CMAKE_MATCH_1}")
if(NOT KTX_VERSION OR KTX_VERSION VERSION_LESS KTX_MIN_VERSION)
    message(FATAL_ERROR
        "${KTX_TOOL} reports \"${_ktx_version_out}\"; KTX-Software ${KTX_MIN_VERSION}+ is needed.")
endif()

if(NOT TARGET KTX::ktx_tool)
    add_executable(KTX::ktx_tool IMPORTED)
    set_target_properties(KTX::ktx_tool PROPERTIES IMPORTED_LOCATION "${KTX_TOOL}")
endif()

message(STATUS "Found ktx ${KTX_VERSION}: ${KTX_TOOL}")
