# 拓扑格式与 Atlas 物理接线

项目直接读取原生 JSON 或 JSONC。输入是命名的组织单元，每个单元用 `components` 声明设备和下级单元，用 `connections` 描述接线。C++ 按单元模板、重复次数和接线规则存储拓扑。发送算法、多路径分流和并发带宽分配属于通信模型。

`topo INPUT.jsonc [OUTPUT.jsonc]` 显示各单元的实例数、卡数，以及每条规则的端点、平面数、并行口和单元内链路数。传入输出路径可原样另存，包括注释和排版。八卡示例由两个四卡组组成，每卡以 50 GB/s 接入本地交换机，每组的四根 50 GB/s 上联由组内四卡共享。[八卡配置](../topo.jsonc)

## 接线语义

- `"NPU": 8` 表示每个本单元有八张 NPU。`"{node}": 8` 表示重复八个名为 `node` 的下级单元。单元名可以自定义，层次由引用确定。规则分层结构有唯一根，每层可重复一种下级单元类型。
- `src` 和 `tar` 可以写本单元设备名，或写成 `{pod}SWITCH_L1`，引用直接子单元 `pod` 内唯一声明该设备名的位置，包括它的下级单元。同名设备出现在多个声明位置时使用显式路径。路径支持 `pod[*].node[0].SWITCH_L1[0:4]`，也支持用 `{"component":"NPU","indices":[1,0]}` 保留有序子集。
- `FULLMESH` 让同组 NPU 两两直连，每对只计一次。两组转发设备也可全连接。`CLOS` 的 `tar` 是上游转发设备。`plane_num` 将原声明处的交换机按本地编号连续均分到各平面。默认接线把 NPU 接到选中的交换机，交换机之间只接同号平面。可用 `one_to_one` 或 `pairs` 指定配对。`GROUPED` 用 `group_size` 将两端切成相同数量的组，在对应组内全连。
- `port_num` 是**每对相连设备**的并行链路数。`port_bandwith_gbytesps` 沿用原生字段拼写，单位是单口每方向的十进制 GB/s。`duplex` 默认为 `full`，`half` 表示两方向共用容量。连接的 `utilization` 可覆盖全局 `$communication.bandwidth_utilization`，默认利用率为 1。
- `latency_us` 表示所在组织层的固定 P2P 延迟（µs），同一单元的值一致。无接线的单元用 `p2p_latency_us` 指定该值。可选的 `$communication.communication_overheads_us` 另行记录集合通信启动开销。`$host_transfers` 保存 H2D、D2H 带宽、利用率和启动延迟。
- `$bindings` 可声明组件种类、自定义共享容量池和来源信息。共享池保留作用单元及端口、转发器或有向链路的引用，供通信模型使用。

## A5 Atlas 950 SuperPoD · 1,024 卡

每刀片（`node`）有 8 张 NPU 和 8 台 `SWITCH_L1`，每 PoD 有 8 个刀片，整网有 16 个 PoD。下表中的链路数按每个指定单元计算，带宽为单向值。[Atlas 原生配置](../topo-atlas950-1024.jsonc)

| 规则所在单元 | 接线 | 单元内链路数 | 代表设备的带宽 |
| --- | --- | ---: | --- |
| 刀片 | NPU ↔ NPU | 28 | 每对卡 56 GB/s |
| 刀片 | NPU ↔ SWITCH_L1 | 64 | 每卡 8 × 56 = 448 GB/s |
| PoD | 刀片 SWITCH_L1 ↔ 同平面 SWITCH_L2 | 256 | 每刀片 8 × 2 台 × 2 口 × 56 = 1792 GB/s |
| 整网 | 刀片 SWITCH_L1 ↔ 同平面 5808 | 2048 | 每刀片 8 × 2 台 × 1 口 × 112 = 1792 GB/s |

PoD 内和跨 PoD 的流量共用 NPU 到刀片交换机的接入链路，再分别走 SWITCH_L2 和 5808。两条接线的源端点都解析到同一个 `node.SWITCH_L1` 声明。全局侧按 SFU 折叠后的逻辑链路描述，每条每方向 112 GB/s。

## 131,072 卡集群

集群有 128 个 SuperPoD，每个 SuperPoD 有 16 个 PoD、128 个刀片和 1,024 张卡。全机共 512 台 Leaf、128 台共享 Spine。跨 SuperPoD 的路径从源卡经本刀片前四个 L1 平面、1825、指定 Leaf、共享 Spine，到达目的 Leaf，再沿目的侧链路抵达卡。刀片编号为 `rank / 8`（整数除法）。每连续 64 个刀片共用一对 Leaf，第二台 1825 接 `Leaf[刀片编号 / 64]`，第一台 1825 接 `Leaf[256 + 刀片编号 / 64]`。[原生集群配置](../topo-atlas950-131072.jsonc)

| 同向物理资源 | 配置容量 | 共享范围 |
| --- | ---: | --- |
| 卡的前四个 L1 平面 | 4 × 56 = 224 GB/s | 承载全部跨 SuperPoD 字节，以及 PoD 和 5808 流量各一半 |
| 四个 L1 到两台 1825 | 8 × 56 = 448 GB/s | 本刀片的跨 SuperPoD 流量 |
| 两台 1825 到各自的 Leaf | 2 × 112 = 224 GB/s | 本刀片的跨 SuperPoD 流量 |
| 同一台 Leaf 到 128 台 Spine | 128 × 56 = 7,168 GB/s | 接到该 Leaf 的 64 个刀片，同一方向独立计量 |

各 P2P 在其路径的可用平面上均匀分流，跨 SuperPoD 时再均分到两个 1825 和 128 台 Spine，交换机内部采用无阻塞假设。PoD 内和同一 SuperPoD 内的流量分别走 SWITCH_L2、5808。每个原始块只进入每个远端 SuperPoD 一次。整块到达后，在目的 SuperPoD、PoD 和刀片内释放各自的转发。跨 SuperPoD 的一次逻辑 P2P 取 `cluster.connections` 接线声明的 `latency_us`，本配置为 1 µs。链路参数沿用输入的建模假设。

## C++ 接口

链接 CMake 目标 `topology` 并包含 `topology.hpp`。以下示例读取跨 PoD 链路的原始声明和解析结果。

```cpp
const auto topo = comm::Topology::load("topo-atlas950-1024.jsonc");
const auto& rule = topo.config().units.at("network").connections.at(0);
const auto& wiring = topo.hierarchy().back().connections.at(0);
// rule.src.path 为 "{pod}SWITCH_L1"。
// wiring.src.declaring_unit 为 "node"，wiring.src.component 为 "SWITCH_L1"。
// wiring.src.child_ranges 记录本单元下的 PoD、刀片索引范围。
```

`config()` 返回类型化的 `TopologyConfig`，`hierarchy()` 按叶到根返回各单元的实例数、每单元卡数和已解析接线。`resolve(scope, selector)` 可单独解析端点。修改时复制 `config()`，编辑后构造新的 `comm::Topology` 并调用 `save(path)` 写出原生 JSON。

物理拓扑由 `topo` 单独校验和显示。可运行通信预测的接线形状以及资源约束列在模型假设中。[模型假设](./assumptions.md)
