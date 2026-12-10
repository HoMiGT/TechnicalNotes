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
├── py11ext/
│   └── __init__.py
├── src/
│   └── pyext.cpp
├── CMakeLists.txt
└── pyproject.toml
```

## 1. CMakeLists.txt
```CMakeLists.txt
cmake_minimum_required(VERSION 3.21)
set(PROJECT_NAME "py11ext")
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

PYBIND11_MODULE(_custom_core, m){
    m.doc() = "Example of Python argument binding and OpenCV interop";
    // pyext.add(2)
    // pyext.add(2,3)
    m.def("add", [](int a, int b) {return a+b;}, py::arg("a"), py::arg("b")=1);

    // pyext.scale_values([1,2,3], 2, offset=0.5)
    m.def("scale_values", [](const std::vector<double>& values, double factor, std::optional<double> offset){
        std::vector<double> out;
        out.reserve(values.size());
        for (double v: values) out.push_back(v*factor + offset.value_or(0.0));
        return out;
    }, py::arg("values"), py::arg("factor")=1.0, py::kw_only(), py::arg("offset")=py::none());

    //
    m.def("describe", [](const std::string& name, bool enabled, py::object metadata) {
        py::dict result;
        result["name"] = name;
        result["enabled"] = enabled;
        result["metadata"] = metadata;
        return result;
    }, py::arg("name"), py::arg("enabled")=true, py::arg("metadata")=py::none());

    // 
    m.def("summarize", [](py::args args, py::kwargs kwargs){
        py::dict result;
        result["args"] = args;
        result["kwargs"] = kwargs;
        return result;
    });

    // 
    m.def("apply_callback", [](double value, const py::function& callback){
        return callback(value);
    }, py::arg("value"), py::arg(callback));

    //
    py::class<Point>(m, "Point")
        .def(py::init<double, double>(), py::arg("x"), py::arg("y"))
        .def_readwrite("x", &Point::x)
        .def_readwrite("y", &Point::y);

    py::class<Point2d>(m, "Point2d")
        .def(py::init<double,double>(), py::arg("x"), py::arg("y"))
        .def_property("x", &Point2d::x)
}
```

