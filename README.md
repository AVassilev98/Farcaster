# Farcaster

A Vulkan renderer built on the [Photon](https://github.com/AVassilev98/Photon) library. It loads and renders the Intel Sponza scene.

## Requirements

- A GPU and driver with Vulkan support
- CMake 3.24 or newer
- A C/C++ compiler (GCC or Clang)
- `git` and `curl`

On Ubuntu/Debian, install the Vulkan loader, headers and tools:

```bash
sudo apt install -y libvulkan1 libvulkan-dev vulkan-tools
```

Run `vulkaninfo --summary` to check that your GPU shows up.

The build downloads everything else automatically: GLFW, assimp, cglm, VMA, SPIRV-Reflect, the Slang shader compiler, and the Sponza assets.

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
