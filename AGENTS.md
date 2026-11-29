# 项目执行环境

在宿主机的当前项目根目录直接开发、构建、测试和运行。构建产物放在项目内的 `build/` 目录。

构建依赖包括支持 C++17 的编译器、CMake、Make 和 JsonCpp 开发包（Ubuntu 包名为 `libjsoncpp-dev`）。

## 构建、测试和运行示例

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/topo topo.jsonc
```
