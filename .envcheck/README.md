# LiteLT 环境自检包 (.envcheck)

本目录与项目源码无关，只用来证明“这台机器 + 这套工具链”满足 LiteLT 的全部
环境要求。项目源码就位后，这个目录可以直接删除或保留作回归自检。

## 快速验证

```bat
:: 1) 打开带 MSVC 的开发者环境（推荐）
.envcheck\devshell.cmd

:: 2) 一条命令跑完：工具链版本 + 两种生成器各自 configure/build/ctest
powershell -NoProfile -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1
```

只测某一种生成器：

```powershell
powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1 -Generator vs
powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1 -Generator ninja
powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1 -Config Debug
```

自检包含 4 个用例，全部通过说明环境达标：

| 用例 | 证明什么 |
|---|---|
| `avx2` | CPU + OS 暴露 YMM 状态；`__AVX2__` 已定义；Eigen 用 4 宽 double 向量化；`__cplusplus >= 202002L` |
| `eigen` | Eigen 3.4.0 头文件可用，矩阵乘法与朴素实现误差 < 1e-8 |
| `omp` | OpenMP 运行时真实多线程，`reduction` 结果正确 |
| `stack` | 32MB 栈上数组可读写，即 64MB `/STACK` 生效 |

## 本机已配置的内容

- VS 2022 Community 17.14（MSVC v143 14.44.35207）+ Windows SDK 10.0.26100.0
- 用户 `PATH` 追加了 VS 自带的 CMake 3.31.6 与 Ninja 1.12.1，新开终端可直接用
  `cmake` / `ninja`
- 用户环境变量 `VCPKG_ROOT` 指向 VS 自带的 vcpkg
- `third_party\eigen\` 内是解压好的 Eigen 3.4.0（`third_party\eigen\Eigen` 存在）
- `vcomp140.dll` 已随 VC 运行库安装

## 三个必须知道的坑

1. **`/STACK` 是链接器选项，不是编译选项。**
   直接写 `cl /STACK:67108864` 会得到 `warning D9002: 忽略未知选项`，最后仍然
   是 1MB 栈（大数组会栈溢出崩溃）。CMake 里必须写成：

   ```cmake
   target_link_options(<target> PRIVATE /STACK:67108864)
   # 或 set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} /STACK:67108864")
   ```

2. **MSVC 默认不把 `__cplusplus` 更新到真实标准。**
   `/std:c++20` 下它仍报 `199711`，任何 `#if __cplusplus >= 202002L` 都会走进
   C++17 分支。需要额外加 `/Zc:__cplusplus`（本包已加，加上后实测为 `202002`）。

3. **中文 Windows 上 Ninja 的头文件依赖跟踪会静默失效。**
   `cl` 用 UTF-8 输出 `/showIncludes` 前缀，CMake 按 GBK 解码，缓存成
   `娉ㄦ剰: 鍖呭惈鏂囦欢:`，与 ninja 的 `msvc_deps_prefix` 永远匹配不上：改头文件
   不重编译（陈旧产物），并且每条 include 都会刷屏。在 `project()` 之后加：

   ```cmake
   if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
     set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")   # 冒号后两个空格
   endif()
   ```
   `Visual Studio 17 2022` 生成器用 MSBuild 自己的依赖跟踪，不受此影响。

## 本机已知短板

| 项 | 实测 | 要求 | 结论 |
|---|---|---|---|
| CPU | Intel i7-7500U，2 核 4 线程，AVX2/BMI2/FMA3 均支持 | 支持 AVX2 | 达标，但核少，Benchmark 数字会偏低 |
| 内存 | 8GB 物理，空闲约 1.9GB | ≥ 2GB 空闲 | 勉强，跑 Benchmark 前先关掉浏览器 |
| 文件系统 | D: 为 NTFS | NTFS | 达标，`CreateFileMapping` 可真实零拷贝 |
| 系统 | Windows 11 22631 x64 | Win10 1709+ | 达标 |
