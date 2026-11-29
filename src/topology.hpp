#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace comm {

using Count = std::uint64_t;
enum class Wiring { fullmesh, clos, grouped };
enum class Pairing { all, one_to_one, pairs };
enum class DeviceKind { npu, forwarder };

std::string_view name(Wiring wiring);

struct Selector {
    std::string path;                  // e.g. "{pod}SWITCH_L1" or "node[*].NPU[0]"
    std::vector<Count> indices;        // optional ordered subset of the selected devices
};

struct Connection {
    Selector src;
    Selector tar;
    Wiring type = Wiring::clos;
    Count plane_num = 1;
    Count port_num = 1;                // parallel links for each connected pair
    double port_gigabytes_per_second = 0;
    double latency_us = 0;
    bool full_duplex = true;
    std::optional<double> utilization;
    Pairing pairing = Pairing::all;
    std::vector<std::pair<Count, Count>> pairs;
    std::optional<std::pair<Count, Count>> group_size;
};

struct ChildUnit {
    std::string name;
    Count count = 0;
};

struct Unit {
    std::map<std::string, Count> devices;
    std::optional<ChildUnit> child;
    std::vector<Connection> connections;
    std::optional<double> p2p_latency_us;
};

struct Transfer {
    double gigabytes_per_second = 0;
    double utilization = 1;
    double startup_latency_us = 0;
};

struct HostTransfers {
    Transfer h2d, d2h;
};

struct Communication {
    std::map<std::string, double> overheads_us;
    double bandwidth_utilization = 1;
    std::optional<std::map<std::string, double>> sum_elements_per_us;
};

struct PortIncidence {
    Selector device;
    bool transmit = true;
    std::vector<std::string> ports;
};

struct TransitIncidence { Selector device; };

struct EdgeIncidence {
    std::string unit;
    Count connection_index = 0;
    bool src_to_tar = true;
};

struct PoolIncidence {
    std::variant<PortIncidence, TransitIncidence, EdgeIncidence> target;
    double amount_per_payload_byte = 1;
};

struct ResourcePool {
    std::string id, scope_unit;
    double capacity_gigabytes_per_second = 0;
    double utilization = 1;
    std::vector<PoolIncidence> incidences;
};

struct Provenance {
    std::string kind, source;
    bool calibrated = false;
};

struct TopologyConfig {
    std::map<std::string, Unit> units;
    std::string description;
    std::optional<HostTransfers> host_transfers;
    Communication communication;
    std::map<std::string, DeviceKind> component_kinds;
    std::vector<ResourcePool> resource_pools;
    std::optional<Provenance> provenance;
};

struct IndexRange {
    Count first;
    Count count;
};

// Ranges describe the Cartesian product of child instances, then local devices.
// An ordinal in a Selector's optional indices refers to this product in that order.
struct EndpointSet {
    std::string declaring_unit;
    std::string component;
    std::vector<IndexRange> child_ranges;  // relative to the connection's unit, outermost first
    IndexRange devices;
    Count count;                           // after applying selector.indices
    DeviceKind kind;
};

struct ConnectionLayout {
    EndpointSet src, tar;
    Count links;                       // physical (or explicitly folded) links in one unit
};

struct UnitPopulation {
    std::string name;
    Count instances;                   // number of these units in the whole topology
    Count xpus_per_unit;
    double p2p_latency_us;
    std::vector<ConnectionLayout> connections; // same order as the unit's declarations
};

class Topology {
public:
    explicit Topology(TopologyConfig config);
    static Topology load(const std::filesystem::path& file);
    void save(const std::filesystem::path& file) const;

    const TopologyConfig& config() const noexcept { return config_; }
    const std::vector<UnitPopulation>& hierarchy() const noexcept { return hierarchy_; } // leaf first
    Count xpu_count() const noexcept { return hierarchy_.back().xpus_per_unit; }
    EndpointSet resolve(const std::string& scope, const Selector& selector) const;

private:
    TopologyConfig config_;
    std::vector<UnitPopulation> hierarchy_;
    std::string source_jsonc_;
};

} // namespace comm
