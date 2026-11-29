# 从物理拓扑到集合通信时间

一次查询给出拓扑、活跃世界大小 W、一个种子 ranklist 和每卡输入字节数。C++ 先确定并发组和每个分片的传输依赖，再把发送、接收、局部归约及复制投影到相应资源。求解器返回各输出就绪时刻、全轮完成时刻，以及经过每层的字节数。下文命令均从仓库根目录运行。

| 处理步骤 | 输入与输出 | 实现 |
| --- | --- | --- |
| 加载拓扑 | JSONC 的单元模板、设备和接线转换为物理层级、端点范围、链路数量及容量。 | [拓扑与接线](./topology.md) |
| 铺组与建树 | 有序种子给出每个分片的 owner 和中继。并发组共享物理端口，等价的组或子树保留各自的消息重数。 | [集合通信计划](../src/collective.cpp) · [AG 分组](../src/allgather_world.cpp) |
| 物理资源投影 | 为逻辑消息登记源 TX、目的 RX、沿途共享上联和可选的本地能力。 | [Atlas 物理分支](../src/allgather_fabric.cpp) · [集合通信资源](../src/collective_fabric.cpp) |
| 推进时间 | 处理动作就绪、数据服务结束和消息到达。事件之间的速率由当前活动集合决定。 | [公平带宽分配](../src/fair_rates.hpp) · [集合通信事件求解](../src/collective_graph.cpp) |

对共享资源 r，所有活动流的总负载满足 `Σ aᵢᵣ × nᵢ × vᵢ ≤ Cᵣ`。其中 vᵢ 是一条逻辑消息的载荷速率，nᵢ 是同时活动的等价消息数，aᵢᵣ 是每字节对资源 r 的用量，Cᵣ 是其有效容量。max-min 分配先冻结达到瓶颈的流，再把其他资源的剩余容量分给仍可提速的流。一个区间内已传字节为速率乘区间长度。服务结束时释放带宽，传播结束时释放下一跳或本地 SUM。

## 分层 AllGather

在 Atlas 950 的 1024 卡拓扑上，每个参与 rank 初始持有一块 `S` 字节的数据。以下命令以每卡 1 MiB 计算指定通信域，最后一条查看非连续放置下 rank 8 的收发和时间线。

```sh
./build/allgather topo-atlas950-1024.jsonc 1048576 --size 1024 --timeline
for p in 8 32 64 128 1024; do
  ./build/allgather topo-atlas950-1024.jsonc 1048576 --size "$p"
done
./build/allgather topo-atlas950-1024.jsonc 1048576 --ranks 0-1,8,64 --rank 8 --timeline
```

`--size P` 取物理 rank 0 到 P−1，P 的上限为载入拓扑的卡数，省略通信域时使用全部活跃卡。`--ranks` 接受逗号分隔的 rank、闭区间和带步长的闭区间，成员按物理位置组织。物理 rank 为 `1024 × SuperPoD编号 + 64 × SuperPoD内PoD编号 + 8 × PoD内刀片编号 + 刀片内卡号`。默认观察域内最小 rank，`--rank` 选择观察位置。整次 AG 取全组最后到达时刻。启动开销取原生配置里的 `allgather`，单卡或零字节调用只计这项开销。

### 多组同时通信

`--world W --ranks R` 把物理 rank 0 到 W−1 铺成等大的组，各组同一时刻启动，每张卡为所在组贡献一个输入块。W 的范围是 1 到载入拓扑的卡数，组大小必须整除 W。`--rank` 可观察世界内任意一张卡及其所在组，默认取种子组的最小 rank。以下命令分别模拟奇偶分组和跨八个 PoD 的分组。

```sh
./build/allgather topo-atlas950-1024.jsonc 65536 --world 512 --ranks 0,2,4,6,8,10,12,14 --timeline
./build/allgather topo-atlas950-1024.jsonc 1048576 --world 512 --ranks 0,64,128,192,256,320,384,448 --repeat 2001
```

程序优先识别种子组内取遍所有组合的 rank 位，并检查这些位生成的组恰好覆盖 W 张卡。`member_mask` 是这些位的掩码，`rank & ~member_mask` 给出任意卡的组首 rank。规则布局用一个卡角色模拟所有组，每卡按本组的扇出发消息，每个物理刀片贡献一次同向出口带宽。卡接入、PoD 内出口、跨 PoD 出口和反方向资源分别计量。上面的跨 PoD 例子生成 64 个 8P 组，每个刀片的八张卡共享 1792 GB/s 全局出口，每卡得到 224 GB/s。当每卡输入 1 MiB 时，每组和整轮都是 33.768 µs。

对于其他种子形状，程序尝试按物理 rank 整组平移，每次从最小未占用 rank 放置下一组，要求没有回绕、没有重叠、覆盖全部卡且包含原种子组。其他排布用 `--groups` 指定完整划分，例如 `--world 16 --groups '0-3|4-5,8-9|6-7,10-11|12-15'`。求解器依据各卡的组内发送和接收目标、所在刀片的端口负载合并等价角色，在同一条时间线上给并发消息分配带宽。

`group_elapsed_us` 是观察卡所在组的完成时间，`round_elapsed_us` 是全部组中最晚的完成时间。`logical_p2ps` 统计观察组，`world_logical_p2ps` 统计整轮。卡流量属于观察卡，刀片及 PoD 边界流量合计经过该物理单元的所有组。`--repeat N` 用单调时钟测量 N 次 C++ 调用的中位数和 P95，含布局推导、建计划及求解。输入 rank 集合和 topo 在计时前加载，结果在计时后打印。N 大于 1 时先预热一次。C++ 入口是 `atlas_allgather_world(topo, world_size, seed, bytes, view_rank)`，第三个参数也接受显式的组列表。[接口定义](../src/allgather.hpp)

同一布局需要评估多个通信量时，C++ 可以复用不可变的通信计划。每次 `solve` 单独计算消息的就绪时刻和端口占用。

```cpp
const comm::WorldAllGatherPlan plan(topo, 512, comm::RankDomain::parse("0,64,128,192,256,320,384,448"), 0);
auto small = plan.solve(65536);
auto large = plan.solve(1048576);
```

### 一个输入块怎么传

每个原始块独立广播。在一个 SuperPoD 内，持有者可以同时给本刀片的其他卡、同 PoD 的每个其他刀片、每个其他 PoD 各自的落点发送。跨 PoD 到达的块在落点 PoD 内分发到其余刀片，也在落点刀片内分发。跨刀片到达的块只需在落点刀片内分发。通信域跨 SuperPoD 时，持有者还同时给每个其他 SuperPoD 各发一份，再由相应落点做上述分发。转发在**整块到达**时就绪，各块共用一条时间线。

落点随发送者轮换。每个 PoD 的参与刀片按活跃卡数降序排列，同数按物理编号排列，刀片内的参与卡按物理编号排列。跨 PoD 时用发送刀片序号对目标 PoD 的参与刀片数取模。跨刀片时用发送卡序号对目标刀片的参与卡数取模。规则域内即相同槽位对接。非规则域可能使个别卡承担更多转发，输出分别列出 TX 和 RX。

### 带宽与时间

- 刀片内每对卡使用独立的全双工直连。一个代表发送者向每个同刀片对端使用一条链路，同批传同样多的数据。这是终端传输，其最后完成时间由一条有向链路的积压工作量决定。
- PoD 内跨刀片走两端刀片的 SWITCH_L1 ↔ SWITCH_L2，跨 PoD 走 SWITCH_L1 ↔ 5808。两种 P2P 共用发送卡的接入 TX 和接收卡的接入 RX，分别占用各自分支上的源刀片上行和目标刀片下行。每个活跃 P2P 在可用的同平面路径、并行口上均匀分流。模型对同向资源执行逐消息 max-min 公平分配，消息完成、或到达释放新转发时重新分配。
- 每条逻辑 P2P 传完释放带宽，再经历其覆盖层的一次固定延迟。网口容量取单向十进制 GB/s，并计入配置的利用率。模型使用 Atlas 全双工接线，假设交换机内部无额外限速，输入输出已在设备上。HBM 拷贝、主机传输和包级排队属于本模型之外的开销。
- `--timeline` 列出代表卡最初可以同时发送的目标 rank、各交换分支的并发 P2P 数和实际收发速率、达到容量的物理端口，以及刀片直连的就绪批次。`link_drain_us_if_no_new_blocks` 是该次入队后每条直连清空的预计时刻。`useful_rx_GB/s_per_card` 为每卡收到的有效数据 `(P−1)S` 除以整个 AG 时间。

C++ 入口是 `comm::atlas_allgather(topology, domain, input_bytes, view_rank, timeline)`。[AllGather 接口](../src/allgather.hpp)

以下两个命令使用同一个 128P 种子组，每个 SuperPoD 各取一张卡，每卡输入 1 MiB。第一条只启动这一个组，第二条让 1,024 个组同时通信。带步长的 `first-last:step` 按闭区间取 rank。

```sh
./build/allgather topo-atlas950-131072.jsonc 1048576 --ranks 0-130048:1024 --repeat 2001
./build/allgather topo-atlas950-131072.jsonc 1048576 --ranks 0-130048:1024 --world 131072 --repeat 2001
```

## 分层 ReduceScatter、AllReduce、AllToAll 与均匀 MoE AllToAllv

CMake 目标 `collectives` 提供 C++17 库。构造 `comm::CollectivePlan(topo, world, ordered_ranks, request)` 建立计划，`plan.solve()` 返回预测时间、观察卡的收发量、逐层流量和组内各输出的就绪时间。支持两份原生 Atlas 配置，以及每机一台交换机、共用一台 Spine 的两级 Clos。库和 CLI 都在宿主机运行。[库接口](../src/collective.hpp)

### 每卡输入与执行规则

`B` 为**每卡完整输入字节数**，`P` 为组大小。各组执行同一操作，共同占用物理资源。CLI 默认铺满加载的拓扑，`--world W` 选择前 W 卡，`--isolated` 仅运行种子组。位轴组合自动铺组，其他排布尝试无回绕的平移。也可用 `--groups 'G1|G2|...'` 明确给出完整分组。列表内保留调用者给定的顺序。

| 操作 | 分片与依赖 |
| --- | --- |
| `reduce_scatter` | 每卡输入含 P 个等长完整元素分片。每个分片沿自己的旋转树向 owner 归约。中继按组内顺序做二元 SUM，收齐并归约完子树后向上发送。浮点 PREMUL_SUM 用 `--premul-elements-per-us` 启用，每卡先处理一次完整输入。 |
| `allreduce` | 同样要求每卡**元素数**能整除 P。所有根归约完成后释放**本组**屏障，同一棵树反向广播。整次只付一次启动开销。 |
| `all_to_all` | 每个源发给每个目的 `B/P` 个整字节。每对源目的的数据独立，沿目的树向根逐跳转发，中继收齐这一份才发下一跳。 |
| `moe_all_to_allv` | 以每卡已计入路由副本的总字节 B 建模，所有源、目的相同。每对期望字节为 `B/P`，允许小数，无需给 token 补齐。本卡自留 `B/P`，每卡初始远端有效载荷为 `B(P−1)/P`。中继转发额外计费。正载荷时所有非本地对均有报文，启动取 topo 的 `all_to_all`。 |

例如 MoE dispatch 每卡有 T 个输入 token、top-k 路由、每份 token 搬 H 字节，若每份都实际发送，可取 `B = T × k × H`。若上游已经给出复制后的总字节，直接使用该值。这里预测一次均匀交换。实际专家分布、丢弃、打包、解包或两次独立交换的开销需根据调用者的工作量另计。交换的本地份额默认执行 copy，输入输出对应区域重合可传 `--same-buffer`。

```sh
./build/collective topo-atlas950-1024.jsonc reduce_scatter --world 512 --ranks 0-14:2 --bytes 1048576
./build/collective topo-atlas950-131072.jsonc allreduce --world 131072 --size 128 --bytes 1048576 --repeat 201
./build/collective topo-atlas950-131072.jsonc moe_all_to_allv --world 131072 --ranks 0-130048:1024 --bytes 1048576 --timeline
./build/collective tests/collective-4.jsonc all_to_all --size 4 --bytes 384 --hbm-gbps 0.256 --timeline
```

### 对称折叠与带宽竞争

旋转树按块号 k 在每个物理组的有序参与成员中选择 `k mod 成员数` 号代表，再以分片归属卡为根定向。规则位轴铺组中，共用某个刀片上联或 Leaf 的所有等价组同时活动。代表组得到与这些组数相应的容量份额。卡私有的 HBM 和直连卡对按自身容量计。物理分支、端点、卡的前四个外联平面和 Leaf–Spine 双向容量与 Atlas AG 共用同一物理配置。

- 对升序规则排布，等长交换按源、目的在哪些物理层的坐标不同来归类。类内保留独立报文的数量和每报文字节数。同一类各跳之间保留到达依赖。
- 归约只计网络时，同一层的等价归约消息可以合并。启用有限 SUM 或 HBM 后，最内活跃层各槽位的等价子树仍可合并。外层孩子按组序归约，先到的孩子可能等待，组内各卡可以有不同完成时刻。非规则组保留逐棵树的组内依赖，独立且重复的平移区块可整体折叠。显式完整分组支持逐组展开对照。
- 所有活跃逻辑报文和本地动作按各资源做 max-min 分配。传输结束即可释放带宽，经过该层的一次传播尾延迟才释放后继。若某流中途退出，剩余数据按新速率继续传输。时间线里的纯传播等待区间可以没有在传的报文。

### 输出与时间线

`round_elapsed_us` 为整轮通信预测，`group_elapsed_us`、`group_barrier_us`、`output_ready_us` 对应种子组或 `--observed-group` 选中的显式组。四层数组依次为刀片内、PoD 内跨刀片、SuperPoD 内跨 PoD、跨 SuperPoD。`group_work` 和 `world_work` 分别给出组和全体的逐跳逻辑发送量、消息数、SUM 元素加法数及 HBM 读写量。`card_tx_bytes`、`card_rx_bytes` 默认观察组内首卡，`--rank ID` 可选该组内其他卡。端点收发统计含转发，MoE 的字节统计为期望值。

`--timeline` 给出每段内各层正在传数据的全网逻辑消息数、合计 GB/s，以及每类物理资源中最忙实例的利用率。利用率 1 表示该区间有实例达到单向容量。各段合计速率乘时长并换回字节，等于逐层网络发送量。

## Python AllGather 接口

在项目根目录使用 Python 3.10 或更高版本，依赖均为标准库。Python 直接读取原生 JSONC，完成拓扑校验、分组推导、路由压缩和事件求解。`allgather` 支持与 C++ 相同的 `--size`、`--ranks`、`--world`、`--groups`、`--rank`、`--timeline`、`--repeat` 参数。`topo` 支持拓扑检查和 JSONC 原文保存。

```sh
python3 -B -m comm_model topo topo-atlas950-131072.jsonc
python3 -B -m comm_model allgather topo-atlas950-131072.jsonc 1048576 --ranks 0-130048:1024 --world 131072
python3 -B -m comm_model allgather topo-atlas950-131072.jsonc 448000 --size 128 --world 131072 --rank 0 --timeline
```

在同一进程内可重复使用已加载的拓扑。固定并发分组、改变数据量时，可进一步复用通信计划。结果中的时间单位为 µs，`card.tx` 和 `card.rx` 按刀片内直连、PoD 内、SuperPoD 内、跨 SuperPoD 四条分支给出块数。

```python
from comm_model import RankDomain, Topology, WorldAllGatherPlan, atlas_allgather

topo = Topology.load("topo-atlas950-131072.jsonc")
seed = RankDomain(range(0, 131072, 1024))
single = atlas_allgather(topo, seed, 1 << 20, view_rank=0)
plan = WorldAllGatherPlan(topo, 131072, seed, view_rank=0)
print(single.elapsed_us, plan.solve(1 << 20).round_elapsed_us)
```
