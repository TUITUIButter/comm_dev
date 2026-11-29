#include "topology.hpp"

#include <json/json.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>

namespace comm {
namespace fs = std::filesystem;
namespace {

void object(const Json::Value& v, const std::string& where) {
    if (!v.isObject()) throw std::invalid_argument(where + " must be an object");
}

void fields(const Json::Value& v, const std::string& where, std::initializer_list<std::string_view> keys) {
    object(v, where);
    for (const auto& key : v.getMemberNames())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument(where + ": unknown field '" + key + "'");
}

void check_array(const Json::Value& v, const std::string& where) {
    if (!v.isArray()) throw std::invalid_argument(where + " must be an array");
}

std::string string(const Json::Value& v, const std::string& where) {
    if (!v.isString() || v.asString().empty()) throw std::invalid_argument(where + " must be a nonempty string");
    return v.asString();
}

Count integer(const Json::Value& v, const std::string& where) {
    if ((v.type() != Json::intValue && v.type() != Json::uintValue) || !v.isUInt64())
        throw std::invalid_argument(where + " must be an unsigned integer");
    return v.asUInt64();
}

double number(const Json::Value& v, const std::string& where) {
    if (!v.isNumeric()) throw std::invalid_argument(where + " must be numeric");
    return v.asDouble();
}

std::map<std::string, double> number_map(const Json::Value& v, const std::string& where) {
    object(v, where);
    std::map<std::string, double> result;
    for (const auto& key : v.getMemberNames()) result.emplace(key, number(v[key], where + "." + key));
    return result;
}

Transfer read_transfer(const Json::Value& v, const std::string& dir) {
    const auto bandwidth = dir + "_bandwidth_gb_per_second", util = dir + "_utilization", latency = dir + "_startup_latency_us";
    return {number(v[bandwidth], "$host_transfers." + bandwidth),
            number(v.get(util, 1), "$host_transfers." + util),
            number(v.get(latency, 0), "$host_transfers." + latency)};
}

Selector read_selector(const Json::Value& v, const std::string& where) {
    if (!v.isObject()) return {string(v, where), {}};
    fields(v, where, {"component", "indices"});
    Selector s{string(v["component"], where + ".component"), {}};
    const auto& indices = v["indices"];
    check_array(indices, where + ".indices");
    for (const auto& index : indices) s.indices.push_back(integer(index, where));
    if (s.indices.empty()) throw std::invalid_argument(where + ": empty endpoint selection");
    return s;
}

Connection read_connection(const Json::Value& v, const std::string& where) {
    fields(v, where, {"src", "tar", "type", "port_num", "plane_num", "port_bandwith_gbytesps", "latency_us",
                      "duplex", "utilization", "pattern", "group_size", "pairs"});
    Connection c;
    c.src = read_selector(v["src"], where + ".src");
    c.tar = read_selector(v["tar"], where + ".tar");
    const auto type = string(v["type"], where + ".type");
    if (type == "FULLMESH") c.type = Wiring::fullmesh;
    else if (type == "CLOS") c.type = Wiring::clos;
    else if (type == "GROUPED") c.type = Wiring::grouped;
    else throw std::invalid_argument(where + ": unknown connection type '" + type + "'");
    if (v.isMember("plane_num") || c.type == Wiring::clos)
        c.plane_num = integer(v["plane_num"], where + ".plane_num");
    c.port_num = integer(v["port_num"], where + ".port_num");
    c.port_gigabytes_per_second = number(v["port_bandwith_gbytesps"], where + ".port_bandwith_gbytesps");
    c.latency_us = number(v["latency_us"], where + ".latency_us");
    if (v.isMember("utilization")) c.utilization = number(v["utilization"], where + ".utilization");
    const auto duplex = string(v.get("duplex", "full"), where + ".duplex");
    if (duplex == "half") c.full_duplex = false;
    else if (duplex != "full") throw std::invalid_argument(where + ": duplex must be full or half");

    if (v.isMember("pattern")) {
        const auto p = string(v["pattern"], where + ".pattern");
        if (c.type == Wiring::clos && p == "one_to_one") c.pairing = Pairing::one_to_one;
        else if (c.type == Wiring::clos && p == "pairs") c.pairing = Pairing::pairs;
        else if (!(c.type == Wiring::clos && p == "full_bipartite") &&
                 !(c.type == Wiring::fullmesh && p == "full_mesh"))
            throw std::invalid_argument(where + ": unsupported pattern for " + type);
    }
    if (v.isMember("pairs")) {
        const auto& pairs = v["pairs"];
        check_array(pairs, where + ".pairs");
        for (const auto& p : pairs) {
            if (!p.isArray() || p.size() != 2) throw std::invalid_argument(where + ": expected pair of indices");
            c.pairs.emplace_back(integer(p[0], where), integer(p[1], where));
        }
    }
    if (v.isMember("group_size")) {
        const auto& size = v["group_size"];
        fields(size, where + ".group_size", {"src", "tar"});
        c.group_size = {integer(size["src"], where + ".group_size.src"), integer(size["tar"], where + ".group_size.tar")};
    }
    return c;
}

Unit read_unit(const Json::Value& v, const std::string& name) {
    fields(v, name, {"components", "connections", "p2p_latency_us"});
    const auto& components = v["components"];
    object(components, name + ".components");
    Unit unit;
    for (const auto& key : components.getMemberNames()) {
        const auto count = integer(components[key], name + ".components." + key);
        if (key.size() >= 3 && key.front() == '{' && key.back() == '}') {
            if (unit.child) throw std::invalid_argument(name + ": expected a single child unit type");
            unit.child = {key.substr(1, key.size() - 2), count};
        } else {
            unit.devices.emplace(key, count);
        }
    }
    const auto& connections = v["connections"];
    check_array(connections, name + ".connections");
    for (const auto& vconn : connections) {
        auto where = name + ".connections[" + std::to_string(unit.connections.size()) + "]";
        unit.connections.push_back(read_connection(vconn, where));
    }
    if (v.isMember("p2p_latency_us")) unit.p2p_latency_us = number(v["p2p_latency_us"], name + ".p2p_latency_us");
    return unit;
}

PoolIncidence read_incidence(const Json::Value& v, const std::string& where) {
    object(v, where);
    const auto kind = string(v["kind"], where + ".kind");
    const double amount = number(v["amount_per_payload_byte"], where + ".amount_per_payload_byte");
    if (kind == "port_tx" || kind == "port_rx") {
        fields(v, where, {"kind", "amount_per_payload_byte", "component", "ports"});
        PortIncidence p{read_selector(v["component"], where + ".component"), kind == "port_tx", {}};
        const auto& ports = v["ports"];
        check_array(ports, where + ".ports");
        for (const auto& port : ports) p.ports.push_back(string(port, where));
        return {std::move(p), amount};
    }
    if (kind == "forwarder_transit") {
        fields(v, where, {"kind", "amount_per_payload_byte", "component"});
        return {TransitIncidence{read_selector(v["component"], where + ".component")}, amount};
    }
    if (kind != "edge") throw std::invalid_argument(where + ": unknown incidence kind " + kind);
    fields(v, where, {"kind", "amount_per_payload_byte", "connection", "direction"});
    const auto direction = string(v["direction"], where + ".direction");
    if (direction != "src_to_tar" && direction != "tar_to_src")
        throw std::invalid_argument(where + ": invalid edge direction");
    const auto ref = string(v["connection"], where + ".connection");
    constexpr std::string_view separator = ".connections[";
    const auto pos = ref.find(separator);
    if (pos == ref.npos || ref.back() != ']') throw std::invalid_argument(where + ": expected unit.connections[index]");
    const char* end = ref.data() + ref.size() - 1;
    Count index = 0;
    const auto parsed = std::from_chars(ref.data() + pos + separator.size(), end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument(where + ": invalid connection index");
    return {EdgeIncidence{ref.substr(0, pos), index, direction == "src_to_tar"}, amount};
}

void read_bindings(const Json::Value& v, TopologyConfig& config) {
    fields(v, "$bindings", {"component_kinds", "schema_version", "provenance", "resource_pools"});
    if (v.isMember("schema_version") && integer(v["schema_version"], "$bindings.schema_version") != 1)
        throw std::invalid_argument("$bindings.schema_version must be 1");
    if (v.isMember("component_kinds")) {
        const auto& kinds = v["component_kinds"];
        object(kinds, "$bindings.component_kinds");
        for (const auto& device : kinds.getMemberNames()) {
            const auto kind = string(kinds[device], "$bindings.component_kinds." + device);
            if (kind == "NPU") config.component_kinds.emplace(device, DeviceKind::npu);
            else if (kind == "FORWARDER") config.component_kinds.emplace(device, DeviceKind::forwarder);
            else throw std::invalid_argument("$bindings: unknown component kind " + kind);
        }
    }
    if (v.isMember("provenance")) {
        const auto& p = v["provenance"];
        fields(p, "$bindings.provenance", {"kind", "source", "calibrated"});
        if (!p["calibrated"].isBool()) throw std::invalid_argument("provenance.calibrated must be boolean");
        config.provenance = {string(p["kind"], "provenance.kind"), string(p["source"], "provenance.source"),
                             p["calibrated"].asBool()};
    }
    if (v.isMember("resource_pools")) {
        const auto& pools = v["resource_pools"];
        check_array(pools, "$bindings.resource_pools");
        for (const auto& p : pools) {
            fields(p, "resource_pool", {"id", "scope_unit", "capacity_gbytesps", "utilization", "incidences"});
            ResourcePool pool{string(p["id"], "pool.id"), string(p["scope_unit"], "pool.scope_unit"),
                              number(p["capacity_gbytesps"], "pool.capacity_gbytesps"),
                              number(p["utilization"], "pool.utilization"), {}};
            const auto& incidences = p["incidences"];
            check_array(incidences, "pool.incidences");
            for (const auto& item : incidences)
                pool.incidences.push_back(read_incidence(item, pool.id + ".incidences"));
            config.resource_pools.push_back(std::move(pool));
        }
    }
}

TopologyConfig read_config(const Json::Value& root) {
    object(root, "topology (expected named units with components and connections)");
    TopologyConfig config;
    for (const auto& key : root.getMemberNames()) {
        const auto& v = root[key];
        if (key == "$description") {
            config.description = string(v, key);
        } else if (key == "$host_transfers") {
            fields(v, key, {"h2d_bandwidth_gb_per_second", "d2h_bandwidth_gb_per_second", "h2d_utilization",
                            "d2h_utilization", "h2d_startup_latency_us", "d2h_startup_latency_us"});
            config.host_transfers = {read_transfer(v, "h2d"), read_transfer(v, "d2h")};
        } else if (key == "$communication") {
            fields(v, key, {"communication_overheads_us", "bandwidth_utilization", "sum_elements_per_us"});
            auto& comm = config.communication;
            if (v.isMember("communication_overheads_us"))
                comm.overheads_us = number_map(v["communication_overheads_us"], key + ".communication_overheads_us");
            if (v.isMember("sum_elements_per_us"))
                comm.sum_elements_per_us = number_map(v["sum_elements_per_us"], key + ".sum_elements_per_us");
            if (v.isMember("bandwidth_utilization"))
                comm.bandwidth_utilization = number(v["bandwidth_utilization"], key + ".bandwidth_utilization");
        } else if (key == "$bindings") {
            read_bindings(v, config);
        } else {
            if (key.empty() || key.front() == '$') throw std::invalid_argument("unknown topology field '" + key + "'");
            config.units.emplace(key, read_unit(v, key));
        }
    }
    return config;
}

Json::Value write_selector(const Selector& s) {
    if (s.indices.empty()) return s.path;
    Json::Value v;
    v["component"] = s.path;
    for (Count i : s.indices) v["indices"].append(Json::UInt64(i));
    return v;
}

Json::Value write_connection(const Connection& c) {
    Json::Value v;
    v["src"] = write_selector(c.src);
    v["tar"] = write_selector(c.tar);
    v["type"] = std::string(name(c.type));
    v["plane_num"] = Json::UInt64(c.plane_num);
    v["port_num"] = Json::UInt64(c.port_num);
    v["port_bandwith_gbytesps"] = c.port_gigabytes_per_second;
    v["latency_us"] = c.latency_us;
    if (!c.full_duplex) v["duplex"] = "half";
    if (c.utilization) v["utilization"] = *c.utilization;
    if (c.pairing == Pairing::one_to_one) v["pattern"] = "one_to_one";
    if (c.pairing == Pairing::pairs) {
        v["pattern"] = "pairs";
        for (auto [i, j] : c.pairs) {
            Json::Value pair(Json::arrayValue);
            pair.append(Json::UInt64(i));
            pair.append(Json::UInt64(j));
            v["pairs"].append(pair);
        }
    }
    if (c.group_size) {
        v["group_size"]["src"] = Json::UInt64(c.group_size->first);
        v["group_size"]["tar"] = Json::UInt64(c.group_size->second);
    }
    return v;
}

Json::Value write_map(const std::map<std::string, double>& values) {
    Json::Value v(Json::objectValue);
    for (const auto& [key, value] : values) v[key] = value;
    return v;
}

void write_transfer(Json::Value& v, const std::string& dir, const Transfer& t) {
    v[dir + "_bandwidth_gb_per_second"] = t.gigabytes_per_second;
    v[dir + "_utilization"] = t.utilization;
    v[dir + "_startup_latency_us"] = t.startup_latency_us;
}

Json::Value write_pool(const ResourcePool& pool) {
    Json::Value v;
    v["id"] = pool.id;
    v["scope_unit"] = pool.scope_unit;
    v["capacity_gbytesps"] = pool.capacity_gigabytes_per_second;
    v["utilization"] = pool.utilization;
    for (const auto& incidence : pool.incidences) {
        Json::Value item;
        item["amount_per_payload_byte"] = incidence.amount_per_payload_byte;
        if (const auto* p = std::get_if<PortIncidence>(&incidence.target)) {
            item["kind"] = p->transmit ? "port_tx" : "port_rx";
            item["component"] = write_selector(p->device);
            for (const auto& port : p->ports) item["ports"].append(port);
        } else if (const auto* transit = std::get_if<TransitIncidence>(&incidence.target)) {
            item["kind"] = "forwarder_transit";
            item["component"] = write_selector(transit->device);
        } else {
            const auto& edge = std::get<EdgeIncidence>(incidence.target);
            item["kind"] = "edge";
            item["connection"] = edge.unit + ".connections[" + std::to_string(edge.connection_index) + "]";
            item["direction"] = edge.src_to_tar ? "src_to_tar" : "tar_to_src";
        }
        v["incidences"].append(item);
    }
    return v;
}

Json::Value write_config(const TopologyConfig& config) {
    Json::Value root(Json::objectValue);
    if (!config.description.empty()) root["$description"] = config.description;
    if (config.host_transfers) {
        write_transfer(root["$host_transfers"], "h2d", config.host_transfers->h2d);
        write_transfer(root["$host_transfers"], "d2h", config.host_transfers->d2h);
    }
    const auto& comm = config.communication;
    if (!comm.overheads_us.empty()) root["$communication"]["communication_overheads_us"] = write_map(comm.overheads_us);
    if (comm.sum_elements_per_us) root["$communication"]["sum_elements_per_us"] = write_map(*comm.sum_elements_per_us);
    if (comm.bandwidth_utilization != 1) root["$communication"]["bandwidth_utilization"] = comm.bandwidth_utilization;
    for (const auto& [key, kind] : config.component_kinds)
        root["$bindings"]["component_kinds"][key] = kind == DeviceKind::npu ? "NPU" : "FORWARDER";
    if (config.provenance) {
        auto& p = root["$bindings"]["provenance"];
        p["kind"] = config.provenance->kind;
        p["source"] = config.provenance->source;
        p["calibrated"] = config.provenance->calibrated;
    }
    for (const auto& pool : config.resource_pools) root["$bindings"]["resource_pools"].append(write_pool(pool));
    for (const auto& [key, unit] : config.units) {
        auto& v = root[key];
        for (const auto& [device, count] : unit.devices) v["components"][device] = Json::UInt64(count);
        if (unit.child) v["components"]["{" + unit.child->name + "}"] = Json::UInt64(unit.child->count);
        v["connections"] = Json::Value(Json::arrayValue);
        for (const auto& c : unit.connections) v["connections"].append(write_connection(c));
        if (unit.p2p_latency_us) v["p2p_latency_us"] = *unit.p2p_latency_us;
    }
    return root;
}

// Reserve a private directory next to the destination so concurrent saves stage
// independently and the final rename stays on the same filesystem.
struct StagedFile {
    fs::path directory, file;
    explicit StagedFile(const fs::path& parent) {
        std::random_device random;
        do {
            directory = parent / (".topo-save-" + std::to_string(random()));
            file = directory / "data";
        } while (!fs::create_directory(directory));
    }
    ~StagedFile() {
        std::error_code ignored;
        fs::remove(file, ignored);
        fs::remove(directory, ignored);
    }
};

} // namespace

Topology Topology::load(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw fs::filesystem_error("open topology", file, std::error_code(errno, std::generic_category()));
    std::ostringstream bytes;
    bytes.exceptions(std::ios::badbit);
    bytes << input.rdbuf();
    auto source = bytes.str();

    Json::CharReaderBuilder builder;
    builder["allowComments"] = true;
    builder["collectComments"] = false;
    builder["allowTrailingCommas"] = true;
    builder["failIfExtra"] = true;
    builder["rejectDupKeys"] = true;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value root;
    std::string errors;
    if (!reader->parse(source.data(), source.data() + source.size(), &root, &errors))
        throw std::invalid_argument("Invalid JSONC\n" + errors);
    Topology topology(read_config(root));
    topology.source_jsonc_ = std::move(source);
    return topology;
}

void Topology::save(const fs::path& file) const {
    const StagedFile staging(file.parent_path());
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(staging.file, std::ios::binary);
    if (source_jsonc_.empty()) {
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "  ";
        writer["emitUTF8"] = true;
        out << Json::writeString(writer, write_config(config_)) << '\n';
    } else {
        out << source_jsonc_;
    }
    out.close();
    fs::rename(staging.file, file);
}

} // namespace comm
