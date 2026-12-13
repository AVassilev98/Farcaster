# Farcaster

A Vulkan renderer built on the [Photon](https://github.com/AVassilev98/Photon) library. It loads and renders the Intel Sponza scene.

## Requirements

- A GPU and driver with Vulkan support
- CMake 3.24 or newer
- [Ninja](https://ninja-build.org/)
- A C/C++ compiler (GCC or Clang)
- `git` and `curl`
- [KTX-Software](https://github.com/KhronosGroup/KTX-Software/releases) 4.4 or newer, installed from its release package. Only its `ktx` tool is used, at build time, to convert the textures.

On Ubuntu/Debian, install Ninja, the Vulkan loader, headers and tools, and KTX-Software:

```bash
sudo apt install -y ninja-build libvulkan1 libvulkan-dev vulkan-tools
curl -LO https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Linux-x86_64.deb
sudo apt install ./KTX-Software-4.4.2-Linux-x86_64.deb
```

On ARM64, use `KTX-Software-4.4.2-Linux-arm64.deb` instead.

On macOS:

```bash
brew install ninja
curl -LO https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Darwin-arm64.pkg
sudo installer -pkg KTX-Software-4.4.2-Darwin-arm64.pkg -target /
```

On an Intel Mac, use `KTX-Software-4.4.2-Darwin-x86_64.pkg` instead. If KTX-Software is installed somewhere other than `/usr` or `/usr/local`, configure with `-DKTX_ROOT=<its prefix>`.

Run `vulkaninfo --summary` to check that your GPU shows up, and `ktx --version` to check that KTX-Software is installed (it should print v4.4 or newer).

The build downloads everything else automatically: GLFW, assimp, cglm, VMA, SPIRV-Reflect, the Slang shader compiler, and the Sponza assets. The first build also converts the Sponza textures to GPU-ready KTX2 files (BC7, with mipmaps) once. That takes 10–15 minutes and about 3.5 GB of disk, next to the PNGs.

## Getting the source

Photon is a git submodule, so clone with `--recursive`:

```bash
git clone --recursive git@github.com:AVassilev98/Farcaster.git
cd Farcaster
```

If you already cloned without it:

```bash
git submodule update --init --recursive
```

## Building

The project uses CMake presets:

```bash
cmake --preset debug
cmake --build --preset debug
```

For an optimised build, use `release` instead of `debug`. The output goes to `build/debug/` or `build/release/`.

The first build takes a while. It compiles assimp and downloads the Sponza scene, into `assets/sponza/`. The scene takes about 8 GB once unpacked, so check you have the disk space.

## Running

```bash
./build/debug/Farcaster
```

In VS Code, press **F5** to build and launch under gdb, using the configuration in `.vscode/`.
