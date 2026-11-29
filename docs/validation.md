# 验证与性能基准

## 正确性

发布构建在 Intel Core i7-14700 宿主机上运行，使用 GCC 15.2.0、CMake 4.2.3、JsonCpp 1.9.6 和 Python 3.14.4。下列命令从项目根目录执行。

宿主机 Release 构建配合 Python 3.10 或更高版本运行 10 项 CTest。手算回归比较 49 组算子、排布和载荷组合，包含 HBM 瓶颈、归约与广播间的组内屏障、流退出、传播导致的空闲，以及 131,072 卡铺满时的共享上联。手算涉及的链路容量与本地吞吐均写在算例里。[逐项推导](./collective-hand-checks.md) · [49 行手算值与 C++ 输出](./results/collective-hand-checks.tsv)

| 检查对象 | 独立证据 | 测试入口 |
| --- | --- | --- |
| 拓扑 | 校验单元规模、选择器、物理接线数量和 JSONC 读写往返。 | [topology_test.cpp](../tests/topology_test.cpp) |
| AG | 手算关键路径、显式逐消息小组与全网并发参考，核对各层收发量和时间线。 | [AllGather 测试](../tests/allgather_test.cpp) · [小规模有理数参考](../tests/allgather_small_reference.py) |
| 大集群 AG | 验证物理容量、共享 Leaf 瓶颈和规则/离散排布。 | [原生集群测试](../tests/allgather_cluster_test.cpp) · [集群参考](../tests/allgather_cluster_reference.py) |
| RS、AR、两种交换 | 公开 C++ 入口与手算、逐消息有理数求解和显式满网分组对拍。比较每卡输出时刻、世界流量、SUM/HBM 计量和速率区间。 | [手算回归](../tests/collective_test.cpp) · [独立参考](../tests/collective_reference.py) |
| Python AG | 比较 Python 和 C++ 的拓扑、计划、通信量与事件输出。 | [跨语言对照](../tests/python_parity.py) |

从仓库根目录完成 Release 构建后，以下命令复核运算结果。

```sh
ctest --test-dir build --output-on-failure
./build/collective_test tests/collective-4.jsonc
./build/collective_test --atlas topo-atlas950-1024.jsonc topo-atlas950-131072.jsonc
```

## AG 的关键路径和字节守恒

规则通信域内，令每个活跃刀片有 `c` 张参与卡、每个活跃 PoD 有 `b` 个参与刀片、共有 `d` 个活跃 PoD，`P=cbd`。每卡在直连、PoD 分支、全局分支上分别发送 **bd(c−1)、d(b−1)、d−1** 块，接收量相同，合计 P−1 块。每个刀片边界各发、收 P−c 块，每个 PoD 边界各发、收 P−bc 块。边界流量只统计穿过该边界的数据，单位内部的传输在卡级明细中可见。

下表使用连续 rank 和原生 Atlas 配置，S = 1,048,576 字节。流量数字乘以 S 即为单个代表的发送字节数。这些规则放置下的接收字节数与发送相同。

| 域 | 每卡直连 | 每卡经 SWITCH_L2 | 每卡经 5808 | 每刀片边界 | 每 PoD 边界 | AG 时间（µs） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8P | 7 | 0 | 0 | 0 | 0 | 19.725 |
| 32P | 28 | 3 | 0 | 24 | 0 | 75.898 |
| 64P | 56 | 7 | 0 | 56 | 0 | 165.840 |
| 128P | 112 | 14 | 1 | 120 | 64 | 323.999 |
| 1024P | 896 | 112 | 15 | 1016 | 960 | 2530.817 |

以 1024P 为例，起始时每卡同时发送 7 条刀片直连、7 条 PoD P2P 和 15 条全局 P2P。直连各得 56 GB/s。两个交换分支各得每刀片 1792 GB/s，折合每卡每分支 224 GB/s，两者恰好占满卡端 448 GB/s。

对任意正的 S，可以直接复核这个满域的关键路径。令 `x=S/56000`、`u=S/224000`（µs）。代表卡的每条有向直连依次在时刻 `0、7u+1、15u+1、120u+2` 收到 `1、7、15、105` 个待发块。最后一批由跨 PoD 到达后触发的 105 条 PoD P2P 产生。令 `drain=0`，每批用 `drain=max(drain, 就绪时刻)+块数×x` 更新，再加 1 µs 直连到达延迟，即为全域完成时间。

满域在内存中只需 **1 个卡角色、1 个刀片角色、1 种 PoD 和 2 类交换网络路由**。1,047,552 条逻辑 P2P 是按重数核算的流量。对不等大小或离散放置的域，保留接收落点和链路负载有区别的角色，按同一释放时刻合并消息。运行开销取决于角色数、争用关系和不同的到达时刻。CTest 用手算关键路径校验五种规模。有 Python 3 时，还用最多 12 张卡的独立有理数逐消息参考计算，逐卡核对非规则域的结果。

## 测量口径与结果

`ag_us` 和 `round_us` 是给定拓扑参数的通信预测。P50/P95、拓扑加载墙钟和峰值 RSS 是运行模型的宿主机指标。C++ 使用 Release 构建。多算子基准将建计划和事件求解分开计时。AG 的 `solve_p50_us` 口径包含分组、建计划和求解。跨语言结果中的 `solve_ratio` 为 Python 与 C++ 的进程内 P50 之比。实测记录包含每行的样本数和布局，可用同一命令在另一台主机复跑。

| 数据 | 覆盖范围 |
| --- | --- |
| [512 卡 AG](./results/allgather-world-512.csv) | 34 种 8P、16P、32P 满铺形状和对应单组预测。 |
| [131,072 卡 AG](./results/allgather-131072-128p.csv) | 70 种规则 128P 布局分别运行单组和满网模式，另含一个固定种子的随机单组，共 141 行。 |
| [Python 与 C++ AG](./results/allgather-python-vs-cpp.csv) | 217 行，记录相同拓扑、种子和载荷下的预测、求解墙钟和 RSS。 |
| [多算子满网基准](./results/collectives.csv) | 428 行，覆盖 512 卡的 34 种布局、131,072 卡的 70 种布局，以及三个指定本地能力的 128P 案例。 |

在 131,072 卡满铺、组内连续 128 卡的 AG 基准中，每卡持有 1 MiB 时，两种语言都预测 323.998857 µs。相同输入下，C++ 建计划加求解的 P50 为 1.749 µs，Python 为 53.578 µs，约为 C++ 的 30.6 倍。[逐布局语言对照](./results/allgather-python-vs-cpp.csv)

例如 131,072 卡满铺、每组每个 SuperPoD 各一张卡时，均匀 MoE 每卡 1 MiB 的网络预测为 38.156571 µs。单组运行时为 5.644571 µs。每卡传输量同为 1,040,384 B，差异来自跨域共享带宽从每卡 224 GB/s 变为 28 GB/s。两种情形都包含 1 µs 传播。

### 复跑基准

以下命令使用仓库根目录的 `build/`。采集进程峰值内存使用 Linux 的 `/usr/bin/time`。固定 CPU 的命令可将 2 替换为本机可用的 CPU 编号。

在宿主机生成 512 卡上所有 34 种规则 8P、16P、32P 形状的结果，CSV 含完整种子 ranklist、单组独占时间、并发时间和程序求解时间。

```sh
python3 benchmarks/allgather_512.py --bytes 1048576 --repeat 2001 > build/allgather-world-512.csv
```

在规则排布中，求解器保留一个代表卡角色，按同向资源上的实际消息数和物理端口数分配带宽。随机单组使用实际占用的卡、刀片和 Leaf 分组细分角色。基准为每种形状选一个具体 ranklist，比较单组独占与整网铺满，并单独测一个固定种子的随机 128P。CSV 给出预测通信时间、每卡有效接收带宽、进程内求解 P50/P95、完整命令行耗时及 Linux 进程峰值 RSS。`topology_load_p50_us` 统计独立进程读取、解析和校验拓扑的耗时中位数。

```sh
python3 -B benchmarks/allgather_131072.py --bytes 1048576 --repeat 2001 > build/allgather-131072-128p.csv
```

对照基准将 C++ 构建为 Release，两个版本使用相同的拓扑、种子组、观察卡和输入字节数。每次进程内计时都包含物理带宽投影、建计划和求解，拓扑与种子 ranklist 已加载。另选连续、跨域和随机排布，交替启动两个版本的新进程，记录完整 CLI 墙钟耗时、原生文件加载耗时，以及每个样本中加载和首次求解两段用时之和。Python 的字节码缓存放在 `build/python-cache/`。CSV 含两版预测、求解 P50/P95、耗时比与进程峰值 RSS。[基准脚本](../benchmarks/compare_python.py)

```sh
taskset -c 2 python3 -B benchmarks/compare_python.py --bytes 1048576 --repeat 501 --random-repeat 51 --cold-samples 31 > build/allgather-python-vs-cpp.csv
```

基准覆盖 512 卡的 34 种 8P/16P/32P 排布，以及 131,072 卡的 70 种 128P 排布。拓扑载入、建计划、事件求解分别计时，`plan_and_solve_us_p50` 是同次建计划加求解的 P50。CSV 同时记录进程峰值 RSS。三个额外 128P 排布用示例 HBM 1,000 GB/s 和 SUM 65,536 FP32 元素/µs 来量化本地竞争及求解成本。[基准脚本](../benchmarks/collectives.py)

```sh
taskset -c 2 python3 -B benchmarks/collectives.py --repeat 201 --local-repeat 31 > build/collectives.csv
```
