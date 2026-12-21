# Windows x64 build

Build Basalt-Ada with Visual Studio 2022 Build Tools (17.14 or newer), the **Desktop development with C++** workload, CUDA Toolkit 13 or newer with Visual Studio integration, and CMake 3.30 or newer. The NVIDIA driver must support CUDA 13.

Open **Developer PowerShell for VS 2022**, change to the repository folder, and configure and build. Make sure Ninja is available in that shell and `CUDA_PATH` points to the CUDA Toolkit folder:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build
```

The build includes all model architectures by default, including Muse Glimmer and Dense STQ-Trellis support. To build a subset, add `-DBASALT_MODELS=<model-id>` to the configure command.

Check the executable and CUDA runtime setup with:

```powershell
.\build-win\bin\basalt.exe doctor
```

If configuration cannot find `nvcc.exe`, check that `CUDA_PATH` names the CUDA installation folder containing `bin\nvcc.exe`. If Ninja is missing, install it or use the Visual Studio generator with the CUDA path explicitly set via `-T "cuda=<CUDA folder>"`.
