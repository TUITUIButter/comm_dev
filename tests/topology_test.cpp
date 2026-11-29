#include "topology.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace comm;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::string contents(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::badbit);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void put(const fs::path& file, const std::string& text) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(file, std::ios::binary);
    out << text;
    out.close();
}

template <typename F>
void expect_error(F action, const std::string& diagnostic) {
    try {
        action();
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(diagnostic) != std::string::npos) return;
        throw std::runtime_error("expected '" + diagnostic + "', got '" + e.what() + "'");
    }
    throw std::runtime_error("expected rejection for " + diagnostic);
}

void test_atlas(const fs::path& atlas_file, const fs::path& scratch) {
    const auto topology = Topology::load(atlas_file);
    const auto& config = topology.config();
    const auto& groups = topology.hierarchy();
    require(groups.size() == 3 && topology.xpu_count() == 1024, "wrong Atlas population");
    const auto& node = groups[0];
    const auto& pod = groups[1];
    const auto& network = groups[2];
    require(node.name == "node" && node.instances == 128 && node.xpus_per_unit == 8, "wrong blade count");
    require(pod.name == "pod" && pod.instances == 16 && pod.xpus_per_unit == 64, "wrong PoD count");
    require(network.name == "network" && network.instances == 1 && network.p2p_latency_us == 1, "wrong root unit");
    require(node.connections.size() == 2 && pod.connections.size() == 1 && network.connections.size() == 1,
            "expected four distinct wiring declarations");
    const auto& access = node.connections.at(1);
    const auto& within = pod.connections.at(0);
    const auto& global = network.connections.at(0);
    require(node.connections[0].links == 28 && access.links == 64 && within.links == 256 && global.links == 2048,
            "wrong FULLMESH or same-plane CLOS link count");
    for (const EndpointSet* sw : {&access.tar, &within.src, &global.src})
        require(sw->declaring_unit == "node" && sw->component == "SWITCH_L1", "lost blade switch identity");
    require(within.tar.component == "SWITCH_L2" && global.tar.component == "5808", "lost separate uplinks");
    require(global.src.child_ranges.size() == 2 && global.src.child_ranges[0].count == 16 &&
            global.src.child_ranges[1].count == 8 && global.src.devices.count == 8 && global.src.count == 1024,
            "wrong cross-level endpoint selection");
    const auto& access_rule = config.units.at("node").connections[1];
    const auto& within_rule = config.units.at("pod").connections[0];
    const auto& global_rule = config.units.at("network").connections[0];
    require(access.links / node.xpus_per_unit * access_rule.port_gigabytes_per_second == 448,
            "wrong per-card fabric access rate");
    require(within.links / config.units.at("pod").child->count * within_rule.port_gigabytes_per_second == 1792 &&
            global.links / node.instances * global_rule.port_gigabytes_per_second == 1792,
            "wrong per-blade fabric branch rates");
    require(within_rule.plane_num == 8 && within_rule.port_num == 2 && global_rule.port_num == 1 &&
            global_rule.latency_us == 1 && global_rule.full_duplex, "lost physical attributes");
    require(!config.description.empty() && config.host_transfers && config.host_transfers->h2d.gigabytes_per_second == 32 &&
            config.host_transfers->d2h.utilization == 1 && config.communication.overheads_us.size() == 8 &&
            config.communication.overheads_us.at("allgather") == 0, "lost topology metadata");

    topology.save(scratch);
    Topology::load(scratch).save(scratch);
    require(contents(scratch) == contents(atlas_file), "native JSONC changed in save/overwrite");
    auto changed = config;
    auto& uplink = changed.units.at("network").connections[0];
    uplink.port_gigabytes_per_second = 91.125;
    uplink.full_duplex = false;
    uplink.utilization = 0.9;
    changed.communication.bandwidth_utilization = 0.8;
    changed.communication.overheads_us["allgather"] = 2.5;
    changed.communication.sum_elements_per_us.emplace();
    changed.host_transfers->d2h.startup_latency_us = 0.25;
    changed.resource_pools.push_back({"uplinks", "network", 2000, 0.75,
        {{EdgeIncidence{"network", 0, true}, 1}, {TransitIncidence{{"{pod}SWITCH_L1", {}}}, 0.5}}});
    Topology(changed).save(scratch);
    const auto edited = Topology::load(scratch);
    const auto& parsed = edited.config();
    const auto& link = parsed.units.at("network").connections.at(0);
    require(link.port_gigabytes_per_second == 91.125 && !link.full_duplex && link.utilization == 0.9 &&
            link.src.path == "{pod}SWITCH_L1", "edited physical link failed to round-trip");
    require(parsed.description == config.description && parsed.communication.overheads_us.at("allgather") == 2.5 &&
            parsed.communication.sum_elements_per_us && parsed.communication.sum_elements_per_us->empty() &&
            parsed.communication.bandwidth_utilization == 0.8 && parsed.host_transfers->d2h.startup_latency_us == 0.25,
            "edited metadata failed to round-trip");
    const auto& pool = parsed.resource_pools.at(0);
    require(pool.scope_unit == "network" && pool.utilization == 0.75 && pool.incidences.size() == 2 &&
            std::get<EdgeIncidence>(pool.incidences[0].target).src_to_tar &&
            pool.incidences[1].amount_per_payload_byte == 0.5, "lost symbolic shared-capacity incidence");

    auto invalid = config;
    invalid.units.at("pod").devices["SWITCH_L1"] = 8;
    expect_error([&] { Topology t(invalid); }, "ambiguous");
    invalid = config;
    invalid.units.at("network").connections[0].plane_num = 4;
    expect_error([&] { Topology t(invalid); }, "conflicting plane_num");
    invalid = config;
    invalid.units.at("node").devices["SWITCH_L1"] = 7;
    expect_error([&] { Topology t(invalid); }, "divisible");
    invalid = config;
    invalid.units.at("network").connections[0].src.path = "{pod}MISSING";
    expect_error([&] { Topology t(invalid); }, "unknown descendant");
    invalid = config;
    auto& rules = invalid.units.at("network").connections;
    rules.push_back(rules.front());
    rules.back().src.path = "pod[*].node[*].SWITCH_L1";
    expect_error([&] { Topology t(invalid); }, "repeated wiring");
    invalid = config;
    invalid.units.at("node").child = ChildUnit{"network", 2};
    expect_error([&] { Topology t(invalid); }, "cyclic");
    invalid = config;
    invalid.units.at("network").child->count = std::numeric_limits<Count>::max();
    expect_error([&] { Topology t(invalid); }, "exceeds uint64_t");

    // Enlarging only the repeat count must not allocate a device, switch, or pair per instance.
    auto large = config;
    const Count pods = Count{1} << 32;
    large.units.at("network").child->count = pods;
    Topology symbolic(std::move(large));
    require(symbolic.xpu_count() == 64 * pods && symbolic.hierarchy()[2].connections[0].links == 128 * pods,
            "large symbolic topology count is wrong");
}

void test_selectors(const fs::path& scratch) {
    put(scratch, R"({
      // Unit names can be arbitrary. Index slices are local to each selected instance.
      "$bindings":{"component_kinds":{"GPU":"NPU"}},
      "rack":{"components":{"{tray}":2,"SWITCH_L2":8},"connections":[
        {"src":"tray[*].SWITCH_L1[1:3]","tar":"SWITCH_L2[3:6]","type":"CLOS","plane_num":2,
         "port_num":1,"port_bandwith_gbytesps":2.5,"latency_us":1,}
      ]},
      "tray":{"components":{"GPU":2,"SWITCH_L1":4},"connections":[
        {"src":"GPU","tar":{"component":"GPU","indices":[0,1]},"type":"FULLMESH",
         "port_num":1,"port_bandwith_gbytesps":8,"latency_us":0.1},
        {"src":"GPU","tar":"SWITCH_L1","type":"CLOS","plane_num":2,
         "port_num":1,"port_bandwith_gbytesps":9,"latency_us":0.1}
      ]}
    })");
    const auto t = Topology::load(scratch);
    require(t.xpu_count() == 4 && t.hierarchy().back().connections[0].links == 6, "wrong slice-plane intersection");
    require(t.hierarchy().front().connections[0].links == 1, "equivalent FULLMESH selections misidentified");
    auto subset = t.resolve("rack", {"tray[1].GPU", {1}});
    require(subset.declaring_unit == "tray" && subset.child_ranges.at(0).first == 1 && subset.count == 1,
            "wrong indexed child or custom XPU kind");
    expect_error([&] { t.resolve("rack", {"tray[2].GPU", {}}); }, "outside");
    expect_error([&] { t.resolve("rack", {"{tray}GPU", {0, 0}}); }, "duplicate");
    expect_error([&] { t.resolve("rack", {"SWITCH_L2[5:9]", {}}); }, "slice");
    auto config = t.config();
    auto& c = config.units.at("rack").connections[0];
    c.src = {"tray[0].SWITCH_L1", {}};
    c.tar = {"SWITCH_L2", {1, 2, 5, 7}};
    c.pairing = Pairing::one_to_one;
    require(Topology(config).hierarchy().back().connections[0].links == 4, "wrong one-to-one link count");
    c.pairing = Pairing::pairs;
    c.pairs = {{0, 1}, {3, 2}};
    Topology(config).save(scratch);
    require(Topology::load(scratch).hierarchy().back().connections[0].links == 2, "explicit pairs failed to round-trip");
    c.pairs = {{1, 3}};
    expect_error([&] { Topology invalid(config); }, "crosses planes");
    c.src = {"tray[*].SWITCH_L1", {}};
    c.tar = {"SWITCH_L2", {}};
    c.type = Wiring::grouped;
    c.plane_num = 1;
    c.pairing = Pairing::all;
    c.pairs.clear();
    c.group_size = {2, 2};
    Topology(config).save(scratch);
    require(Topology::load(scratch).hierarchy().back().connections[0].links == 16, "wrong GROUPED link count");
}

void test_input_errors(const fs::path& file) {
    auto invalid = [&](const char* text, const char* diagnostic) {
        put(file, text);
        expect_error([&] { Topology::load(file); }, diagnostic);
    };
    invalid("[]", "expected named units");
    invalid(R"({"node":{"components":{"NPU":1,"NPU":2},"connections":[]}})", "Invalid JSONC");
    invalid(R"({"u":{"components":{"NPU":1.5},"connections":[]}})", "unsigned integer");
    invalid(R"({"u":{"components":{"NPU":2},"connections":[],"p2p_latency_us":-1}})", "invalid p2p_latency_us");
    invalid(R"({"u":{"components":{"{wrong}":3},"connections":[]}})", "child unit");
    invalid(R"({"u":{"components":{"NPU":1},"connections":[{"src":"NPU","tar":"SWITCH","type":"CLOS"}]}})", "plane_num");
    invalid(R"({"u":{"components":{"NPU":1},"connections":[],"p2p_latency_us":0,"extra":true}})", "unknown field");
    invalid(R"({"$host_transfers":{"h2d_bandwidth_gb_per_second":32}})", "d2h_bandwidth");
    put(file, R"({"solo":{"components":{"NPU":1},"connections":[],"p2p_latency_us":0}})");
    require(Topology::load(file).xpu_count() == 1, "single-card topology rejected");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected path to native Atlas fixture");
        std::random_device random;
        fs::path directory;
        do {
            directory = fs::temp_directory_path() / ("topo-test-" + std::to_string(random()));
        } while (!fs::create_directory(directory));
        const auto file = directory / fs::path(u"\u62d3\u6251.jsonc");
        struct Cleanup {
            fs::path file, directory;
            ~Cleanup() {
                std::error_code ignored;
                fs::remove(file, ignored);
                fs::remove(directory, ignored);
            }
        } cleanup{file, directory};
        test_atlas(argv[1], file);
        test_selectors(file);
        test_input_errors(file);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
