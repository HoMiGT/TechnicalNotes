# Rust use OpenCV

## 1. 安装OpenCV
### 1.1 Linux 
* 1.1.1 Arch Linux     
`pacman -S clang qt6-base opencv vtk glew fmt openmpi`
* 1.1.2 Ubuntu     
`api install libopencv-dev clang libclang-dev`
* 1.1.3 Opensuse    
`zypper install opencv-devel clang-devel gcc-c++`
* 1.1.4 Other Linux    
从源码库安装开发版本(确保包含头文件、pkg_config、cmake文件)    
构建OpenCV crate之前设置 `PKG_CONFIG_PATH` 指定 *.pc文件的位置，或 `OpenCV_DIR` 用于指定 *.cmake文件的位置。`LD_LIBRARY_PATH` 用于指定在运行时从何处查找已安装的 *.so 文件    
另外确保安装clang二进制及其衍生包    

Gentoo, Fedora: clang    
Debian, Ubuntu: clang 和 libclang-dev    

### 1.2 Windows
* [chocolatey](https://chocolatey.org/)    
`choco install llvm opencv`    
需设置 `OPENCV_LINK_LIBS`、`OPENCV_LINK_PATHS`、`OPENCV_INCLUDE_PATHS` 环境变量

* [vcpkg](https://docs.microsoft.com/en-us/cpp/build/vcpkg)    
`vcpkg install llvm opencv4[contrib,nonfree]`
设置动态链接库形式 `VCPKGS_DYNAMIC=1`，否则为静态构建 

### 1.3 macOS 
`brew install opencv llvm`         
*避免自行设置 OPENCV_LINK_LIBS OPENCV_LINK_PATHS OPENCV_INCLUDE_PATHS*     
需确保有以下环境变量：    
*DYLD_FALLBACK_LIBRARY_PATH LDFLAGS LD_LIBRARY_PATH*    
如无自定义，且系统也没有，需参考如下来设置：    
```
export DYLD_FALLBACK_LIBRARY_PATH="$(xcode-select --print-path)/Toolchains/XcodeDefault.xctoolchain/usr/lib/"
export LDFLAGS=-L/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/local/lib  
```

## 2. 设置环境变量
### 2.1 常用的环境变量
* **OPENCV_LINK_LIBS**: 以逗号分隔的待链接的库名列表。扩展名可选(.lib, .so, .dylib)。对每个库均可指定 `dylib=`、`static=`、或 `framework=` 前缀来指定特定类型。此列表以"+"开头，则指定的项将附加到系统探测返回的任何内容之后，当系统探测产生的设置基本可用，但链接列表不完整或顺序错误(在静态链接时尤为重要)，则此功能非常有用。        
* **OPENCV_LINK_PATHS**: 搜索链接库的路径列表，以逗号分隔。路径列表以 "+" 开头。    
* **OPENCV_INCLUDE_PATHS**: 编译期间用于搜索系统包含文件的路径列表，以逗号分隔。路径列表以 "+" 开头。  
### 2.2 罕见的环境变量，但某些情况下可能需要
* **OPENCV_PACKAGE_NAME**: 某些情况下，可能希望覆盖pkg-config、cmake或vcpkg的包名称，可使用该环境变量来实现。使用此变量，pkg-config将期望在包目录中找到具有该名称和 .pc 扩展名的文件。cmake将查找具有 .cmake 扩展名的文件。而vcpkg将使用该名称尝试在 VCPKG_ROOT 下的packages目录中查找包。
* **OPENCV_DISABLE_PROBES**: 逗号分隔的列表，用于排除在运行中的OpenCV包自动发现系统。
* **OPENCV_MSVC_CRT**: 允许在Windows上使用MSVC进行构建时选择CRT库。允许的值 /MT 对应 static 和 /MD 对应 dynamic
* **OPENCV_CMAKE_TOOLCHAIN_FILE**: 使用cmake工具链文件的路径，在交叉编译时有用。会将 -DCMAKE_TOOLCHAIN_FILE=<value> 传递给cmake的命令
* **OPENCV_CMAKE_ARGS**: 传递给cmake的额外参数

以下变量会影响OpenCV库的构建，属于外部组件：
* **PKG_CONFIG_PATH**: 用于指定在何处加载 *.pc 文件。opencv指定的路径必须包含 opencv.pc(OpenCV 4之前版本) 和 opencv4.pc(OpenCV 4及更高版本)
* **VCPKG_ROOT**: vcpkg的安装的根目录
* **VCPKGRS_DYNAMIC**: 允许使用 *.dll库的标志
* **VCPKGRS_TRIPLET**: 选定vcpkg三元组
* **OpenCV_DIR**: 包含OpenCV库cmake文件的目录。通常包含 OpenCVConfig.cmake、OpenCVConfig-version.cmake、OpenCVModules.cmake
* **LD_LIBRARY_PATH**: 在Linux上，设置运行时查找已安装*.so文件的目录列表。 libopencv_*.so 文件
* **DYLD_LIBRARY_PATH / DYLD_FALLBACK_LIBRARY_PATH**: 在macOS上加载*.dylib
* **OPENCV_CLANG_ARGS**: 允许使用clang生成和解析代码时自定义参数

## 3.  Rust 项目
* cargo add opencv
