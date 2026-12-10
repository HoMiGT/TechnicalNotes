# Python Extension 例子
## 单文件无依赖
> 1. 编写cpp文件
```cpp
#include <vector>
#include <random>
#include <algorithm>
#include <string> // 新增：引入 string 头文件
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

std::vector<std::vector<int>> generate_grid(int width, int height, const std::string& seed_str) {
    const std::vector<int> all_angles = {0, 90, 180, 270};
    std::vector<std::vector<int>> grid(height, std::vector<int>(width, -1));

    std::seed_seq seed(seed_str.begin(), seed_str.end());
    std::mt19937 gen(seed);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::vector<int> available = all_angles;
        
            if (y > 0) {
                int up_angle = grid[y-1][x];
                available.erase(std::remove(available.begin(), available.end(), up_angle), available.end());
            }

            if (x > 0) {
                int left_angle = grid[y][x-1];
                available.erase(std::remove(available.begin(), available.end(), left_angle), available.end());
            }

            std::uniform_int_distribution<> dis(0, available.size() - 1);
            grid[y][x] = available[dis(gen)];
        }
    }

    return grid;
}

// 绑定代码
PYBIND11_MODULE(graph_color, m) {
    m.doc() = "Graph coloring random grid generator"; 
    
    // 绑定时增加 seed_str 参数，并给一个默认值（例如 "default_seed"）
    m.def("generate_grid", &generate_grid, "Generate a 2D grid with no adjacent identical angles",
          py::arg("width") = 10, py::arg("height") = 10, py::arg("seed_str") = "default_seed");
}
```
> 2. 下载python依赖库
```shell
pip install setuptools pybind11 pybind11-stubgen
```
> 3. 构建自动化脚本
```python
# 文件名 setup.py 自定义
from setuptools import setup 
from pybind11.setup_helpers import Pybind11Extension, build_ext

# 定义扩展模块: (模块名，[源文件列表])
ext_modules = [
  Pybind11Extension("graph_color", ["graph_coloring.cpp"])
]

setup(
  name="graph_color",
  ext_modules=ext_modules,
  # 使用pybind11提供build_ext, 它会自动注入最高效的编译参数
  cmdclass={"build_ext": build_ext} 
)
```
> 4. 执行编译命令
```shell
// build_ext: 告诉setuptools去编译c/c++扩展
// --inplace: 原地编译，编译生成.pyd(动态库)
python setup.py build_ext --inplace
```
> 5. 编译生成.pyi文件
```shell
python -m pybind11_stubgen graph_color
```

## 依赖第三方库
> 1. 编译setup.py 
```python
import os 
from setuptools import setup 
from pybind11.setup_helpers import Pybind11Extension, build_ext

# 1. 定义MSYS2 UCRT64下的第三方绝对路径
# 可以使用系统变量动态设置
MSYS2_UCRT64_PREFIX="D:/Msys64/ucrt64"

# OpenCV的头文件目录
opencv_include = os.path.join(MSYS2_UCRT64_PREFIX, "include", "opencv4")
ucrt64_lib = os.path.join(MSYS2_UCRT64_PREFIX, "lib")

ext_modules = [
  Pybind11Extension(
    name="image_processor",  # 生成python的模块名
    sources=["image_processor.cpp"],  # c++源文件
    include_dirs=[opencv_include],  # 头文件路径 -I
    library_dirs=[ucrt64_lib],  # 库文件搜索路径 -L 
    libraries=[
      "opencv_core",
      "opencv_imgproc",
      "opencv_highgui",
    ],
    # 可选 额外的编译参数
    extra_compile_args=["-O3","-Wall"],
  ),
]

setup(
  name="image_processor",
  ext_modules=ext_modules,
  cmdclass={"build_ext":build_ext},
)
```

# Python call Cpp
```
项目根目录/
├── pyext/
│   └── __init__.py
├── src/
│   └── pyext.cpp
├── CMakeLists.txt
└── pyproject.toml
```

## 1. CMakeLists.txt
```CMakeLists.txt
cmake_minimum_required(VERSION 3.21)
set(PROJECT_NAME "pyext")
project(${PROJECT_NAME} LANGUAGES CXX)

# 可通过CMAKE_ARGS来配置指定的python
# 如：
#     export CMAKE_ARGS="-DPython_EXECUTABLE=$PWD/.venv/bin/python"
#     ./venv/bin/python -m build --wheel --no-isolation
# 又如:
#     CMAKE_ARGS="-DPython_EXECUTABLE=$PWD/.venv/bin/python" .venv/bin/python -m build --wheel --no-isolation
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# 第三方 OpenCV库
if(NOT DEFINED OpenCV_DIR AND EXISTS "E:/3rdPackages/opencv-4.14.0/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "E:/3rdPackages/opencv-4.14.0/build" CACHE PATH "OpenCV configuration directory")
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# 设置模块名称，该名称与 __init__.py 导入的模块名，与 pyext.cpp 定义的模块名保持一致 
# 如设置成 "_custom_core"
set(MODULE_NAME "_custom_core")

pybind11_add_module(${MODULE_NAME} src/pyext.cpp)
target_compile_features(${MODULE_NAME} PRIVATE cxx_std_23)
target_include_directories(${MODULE_AME} PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_directories(${MODULE_NAME} PRIVATE ${OpenCV_LIBS})

# 从扩展模块所在目录查找
if(APPLE)
    # macOS 
    set_target_properties(${MODULE_NAME} PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    # Linux 
    set_target_properties(${MODULE_NAME} PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()


# 安装编译的cpp库
install(TARGETS ${MODULE_NAME} LIBRARY DESTINATION ${PROJECT_NAME} RUNTIME DESTINATION ${PROJECT_NAME})

if(WIN32)
    if(NOT TARGET opencv_world)
        message(FATAL_ERROR "Windows requires the shared opencv_world target")
    endif()
    # 安装依赖的第三方库动态链接库
    install(FILES $<TARGET_FILE:opencv_world> DESTINATIO ${PROJECT_NAME})
elseif(APPLE OR UNIX)
    if(TARGET opencv_world)
        set(_opencv_targets opencv_world)
    else()
        set(_opencv_targets opencv_core opencv_imgproc)
    endif()

    foreach(_opencv_target IN LIST _opencv_targets)
        if(NOT TARGET ${_opencv_target})
            message(FATAL_ERROR "OpenCV target not found: ${_opencv_target}")
        endif()
        get_target_property(_opencv_type ${_opencv_target} TYPE)
        if(_opencv_type STREQUAL "SHARED_LIBRARY")
            # 安装依赖的第三方动态链接库
            install(IMPORTED_RUNTIME_ARTIFACTS ${_opencv_target} LIBRARY DESTINATION ${PROJECT_NAME})
        elseif(NOT _opencv_type STREQUAL "STATIC_LIBRARY")
            message(FATAL_ERROR "Unsupported OpenCV target type: ${_opencv_target} (${_opencv_type})")
        endif()
    endforeach()
endif()
```
## 2. src/pyext.cpp
```cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <climits>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;

struct Point {double x; double y;};

class Point2d {
public:
    Point2d(double x, double y): x_(x), y_(y){}
    double x() const{return x_;}
    double y() const{return y_;}

    void move(double x, double y) { x_ += x; y_ += y;}

    Point2d translated(double x, double y) const {return Point2d(x_+x, y_+y);}
    double distance_to(const Point2d& other) const {return distance(other.x_ - x_, other.y_ - y_);}
    double distance_to_origin() const {return distance(x_, y_);}
    static Point2d origin() {return Point2d(0.0, 0.0);}

private:
    double x_;
    double y_;

    static double distance(double x, double y) {return std::hypot(x,y);}
};

// 此处的 _custom_core 与 CMakeLists.txt 中 set(MODULE_NAME "_custom_core") 模块名保持一致
PYBIND11_MODULE(_custom_core, m){
    m.doc() = "Example of Python argument binding and OpenCV interop";
    // result = pyext.add(2)
    // result = pyext.add(2,3)
    m.def("add", [](int a, int b) {return a+b;}, py::arg("a"), py::arg("b")=1);

    // result = pyext.scale_values([1,2,3], 2, offset=0.5)
    m.def("scale_values", [](const std::vector<double>& values, double factor, std::optional<double> offset){
        std::vector<double> out;
        out.reserve(values.size());
        for (double v: values) out.push_back(v*factor + offset.value_or(0.0));
        return out;
    }, py::arg("values"), py::arg("factor")=1.0, py::kw_only(), py::arg("offset")=py::none());

    // result = pyext.describe("demo", metadata={"tag": ["cpp", "python"]})
    m.def("describe", [](const std::string& name, bool enabled, py::object metadata) {
        py::dict result;
        result["name"] = name;
        result["enabled"] = enabled;
        result["metadata"] = metadata;
        return result;
    }, py::arg("name"), py::arg("enabled")=true, py::arg("metadata")=py::none());

    // result = pyext.summarize(1， "two", flag=True)
    m.def("summarize", [](py::args args, py::kwargs kwargs){
        py::dict result;
        result["args"] = args;
        result["kwargs"] = kwargs;
        return result;
    });

    // result = pyext.apply_callback(3, lambda x: x*10)
    m.def("apply_callback", [](double value, const py::function& callback){
        return callback(value);
    }, py::arg("value"), py::arg(callback));

    // point = pyext.Point(1,2)
    // print(point.x, point.y)
    py::class<Point>(m, "Point")
        .def(py::init<double, double>(), py::arg("x"), py::arg("y"))
        .def_readwrite("x", &Point::x)
        .def_readwrite("y", &Point::y);

    // point2d = pyext::Point2d(1,2)
    // print(point2d.origin().x) 
    py::class<Point2d>(m, "Point2d")
        .def(py::init<double,double>(), py::arg("x"), py::arg("y"))
        .def_property("x", &Point2d::x)
        .def_property("y", &Point2d::y)
        .def("move", &Point2d::move, py::arg("x"), py::arg("y"))
        .def("translated", &Point2d::translated, py::arg("x"), py::arg("y"))
        .def("distance_to", &Point2d::distance_to, py::arg("other"))
        .def("distance_to_origin", &Point2d::distance_to_origin)
        .def_static("origin", &Point2d::origin);

    // result = pyext.translate(pyext.Point2d(1,2), x=3, y=4)
    m.def("translate", &Point2d::translated, py::arg("point"), py::arg("x"), py::arg("y"));

    // print("OpenCV Version: ", pyext.opencv_version())
    m.def("opencv_version", [] {return std::string(CV_VERSION);});

    // img = np.array([[[0,0,255],[0,255,0]]], dtype=np.int8)
    // gray = pyext.grayscale(img)
    m.def("grayscale", [](py::array_t<unsigned char, py::array::c_style> input){
        // 以下所有方式均需内存连续，且禁止隐式转换
        // numpy判断是否连续： arr.flags.c_contiguous
        // numpy内存连续转换： np.ascontiguousarray(arr, dtype=np.uint8)
        // 
        // request 返回数组的缓冲区信息，包括数据指针、形状、步长等
        // request(true) // 要求数组可写，只读时抛出异常
        // auto info = input.request(true);
        // auto* data = static_cast<double*>(info.ptr);
        // double* data1 = input.mutable_data(); // 获取可写指针，不可写会抛错
        // const double* data2 = input.data();  // 仅获取只读指针
        auto img = input.request();
        if (img.ndim!=3 || img.shape[2] !=3 || img.shape[0] <= 0 || img.shape[1] <=0)
            throw py::value_error("expected a non-empty uint8 array with shape (height, width, 3) in BGR order");
        if (img.shape[0] > INT_MAX || img.shape[1] > INT_MAX)
            throw py::value_error("image dimensions exceed OpenCV limits");
        cv::Mat src(static_cast<int>(img.shape[0]), static_cast<int>(img.shape[1]), CV_8UC3,img.ptr);
        py::array_t<unsigned char> output({img.shape[0], img.shape[1]})
        cv::Mat dst(src.rows, src.cols, CV_8UC1, output.mutable_data());
        cv::cvtColor(src, dst, cv::COLOR_BGR2GRAY);
        return output;
    }, py::arg("image").noconvert(), "Convert a C-contiguous uint8 BGR image to grayscale.");
}
```

## 3. pyext/\_\_init\_\_.py
```
import os
from pathlib import Path

# 添加这个是 windows平台依赖的第三方库的共享库会与 pyd 文件存放在同一目录下
# Linux 和 macOS 在 CMakeLists.txt 
_dll_directory = os.add_dll_directory(str(Path(__file__).parent)) if os.name == "nt" else None
# 此处的_custom_core 与 CMakeLists.txt 与 src/pyext.cpp 中模型的名称保持一致
# pyext.cpp 会编译成 pyd 文件, 放置在 .venv/Lib/site-packages/pyext/_custom_core.cp313-win_amd64.pyd
from ._custom_core import (
    Point, Point2d, apply_callback, describe, grayscale, opencv_verison, scale_values, summarize, translate
)

__all__ = ["Point", "Point2d", "apply_callback", "describe", "grayscale", "opencv_verison", "scale_values", "summarize", "translate"]
```

## 4. pyproject.toml
```toml
[build-system]
requires = ["scikit-build-core>=0.10", "pybind11>=2.13"]
build-backend = "scikit_build_core.build"

[project]
name = "pyext-example"
version = "1.0.0"
description = "A pybind11 and OpenCV wheel example"
requires-python = ">=3.9"
dependencies = ["numpy>=1.23"]

[tool.scikit-build]
cmake.build-type = "Release"
# pyext 是 __init__.py 文件所在的父目录
wheel.packages = ["pyext"]
```
