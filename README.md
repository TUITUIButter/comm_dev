# comm_dev · 分层集合通信性能模型

给定物理拓扑、活跃卡数、一个通信组的 ranklist 和每卡载荷，`comm_dev` 推导铺满这些卡的其他组，预测所有组同时通信时的完成时间。输出包含每层的流量、观察卡的收发量，以及链路竞争随时间的变化。

C++17 库支持 AllGather、ReduceScatter、AllReduce、等长 AllToAll 和全均匀 MoE AllToAllv。Python 标准库实现提供拓扑解析和 AllGather 对照。仓库包含两级 Clos、1,024 卡 Atlas SuperPoD 和 131,072 卡 Atlas 集群的 JSONC 配置。

## 在宿主机构建

在项目根目录运行。依赖为 C++17 编译器、CMake、Make 和 JsonCpp 开发包，Ubuntu 包名为 `libjsoncpp-dev`。运行全部参考测试需 Python 3.10 或更高版本。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/topo topo.jsonc
```

## 预测一次通信

下面的 128P 种子组从每个 SuperPoD 取一张卡，每卡发送 1 MiB，1,024 个组同时执行均匀 MoE 交换。

```sh
./build/collective topo-atlas950-131072.jsonc moe_all_to_allv \
  --world 131072 --ranks 0-130048:1024 --bytes 1048576 --timeline
```

输出 JSON 中的 `round_elapsed_us` 约为 **38.157 µs**，`card_tx_bytes` 的跨 SuperPoD 分量为 **1,040,384 B**。`--repeat N` 可另外测量宿主机建计划和求解的耗时。AG 使用每卡自有输入块的字节数，其他算子使用每卡完整输入的字节数。

```sh
./build/allgather topo-atlas950-1024.jsonc 1048576 --world 512 --ranks 0-14:2
./build/collective topo-atlas950-1024.jsonc allreduce --world 512 --ranks 0-14:2 --bytes 1048576
python3 -B -m comm_model allgather topo-atlas950-1024.jsonc 1048576 --world 512 --ranks 0-14:2
```

## 文档

| 内容 | 入口 |
| --- | --- |
| 模型设计、算子依赖、事件求解和 C++ / Python 接口 | [设计说明](docs/design.md) |
| JSONC 格式、物理接线和每层容量 | [拓扑说明](docs/topology.md) |
| 满网并发、整除分片、均匀 MoE、HBM 与 SUM 参数 | [建模假设](docs/assumptions.md) |
| 对称折叠、路由分流、求解精度与成本 | [设计取舍](docs/tradeoffs.md) |
| 正确性验证、宿主机性能和可复跑基准 | [验证记录](docs/validation.md) |
| 各算子的消息、流量、共享带宽与就绪时刻 | [手算推导](docs/collective-hand-checks.md) · [49 项逐例对照](docs/results/collective-hand-checks.tsv) |
