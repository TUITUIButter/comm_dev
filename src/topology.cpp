#include "topology.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace comm {
namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument(message);
}

Count multiply(Count a, Count b) {
    if (a && b > std::numeric_limits<Count>::max() / a)
        throw std::overflow_error("topology count exceeds uint64_t");
    return a * b;
}

Count add(Count a, Count b) {
    if (b > std::numeric_limits<Count>::max() - a)
        throw std::overflow_error("topology count exceeds uint64_t");
    return a + b;
}

void identifier(const std::string& s) {
    require(!s.empty() && s.find_first_of(".[]{}:/") == std::string::npos,
            "invalid topology identifier '" + s + "'");
}

bool nonnegative(double x) { return std::isfinite(x) && x >= 0; }
bool positive(double x) { return std::isfinite(x) && x > 0; }
bool ratio(double x) { return x > 0 && x <= 1; }

DeviceKind device_kind(const TopologyConfig& config, const std::string& component) {
    const auto it = config.component_kinds.find(component);
    if (it != config.component_kinds.end()) return it->second;
    if (component == "NPU") return DeviceKind::npu;
    static const std::set<std::string> switches{
        "SWITCH", "SWITCH_L1", "SWITCH_L2", "5808", "1825", "Leaf", "Spine"};
    require(switches.count(component), "unknown component '" + component + "'; declare its kind in $bindings");
    return DeviceKind::forwarder;
}

void validate_metadata(const TopologyConfig& config) {
    for (const auto& [device, kind] : config.component_kinds) {
        identifier(device);
        require(kind == DeviceKind::npu || kind == DeviceKind::forwarder, "invalid component kind");
    }
    if (config.host_transfers) {
        for (const auto& transfer : {config.host_transfers->h2d, config.host_transfers->d2h}) {
            require(positive(transfer.gigabytes_per_second) && ratio(transfer.utilization) &&
                    nonnegative(transfer.startup_latency_us), "invalid $host_transfers rate or latency");
        }
    }
    const auto& comm = config.communication;
    require(ratio(comm.bandwidth_utilization), "$communication.bandwidth_utilization must be in (0,1]");
    static const std::set<std::string> primitives{"allreduce", "allgather", "reduce_scatter", "all_to_all",
                                                  "dispatch", "combine", "quantized_reduce_scatter", "p2p"};
    for (const auto& [op, latency] : comm.overheads_us) {
        require(primitives.count(op) && nonnegative(latency), "invalid communication overhead for '" + op + "'");
    }
    if (comm.sum_elements_per_us) {
        static const std::set<std::string> dtypes{"float32", "float16", "bfloat16", "int32"};
        for (const auto& [dtype, rate] : *comm.sum_elements_per_us)
            require(dtypes.count(dtype) && positive(rate), "invalid SUM rate for '" + dtype + "'");
    }
    if (config.provenance) {
        static const std::set<std::string> kinds{"illustrative", "vendor_documented", "measured", "assumed"};
        require(kinds.count(config.provenance->kind) && !config.provenance->source.empty(), "invalid provenance");
    }
}

void validate_pools(const Topology& topology) {
    const auto& config = topology.config();
    std::set<std::pair<std::string, std::string>> seen;
    for (const auto& pool : config.resource_pools) {
        require(!pool.id.empty() && config.units.count(pool.scope_unit) && seen.emplace(pool.scope_unit, pool.id).second,
                "invalid or duplicate resource pool '" + pool.id + "'");
        require(positive(pool.capacity_gigabytes_per_second) && ratio(pool.utilization) && !pool.incidences.empty(),
                pool.id + ": invalid shared capacity or empty incidences");
        const bool endpoint_pool = std::holds_alternative<PortIncidence>(pool.incidences.front().target);
        for (const auto& incidence : pool.incidences) {
            require(positive(incidence.amount_per_payload_byte), pool.id + ": incidence coefficient must be positive");
            const auto* port = std::get_if<PortIncidence>(&incidence.target);
            require(endpoint_pool == (port != nullptr), pool.id + ": mixed endpoint and network incidences");
            if (port) {
                auto device = topology.resolve(pool.scope_unit, port->device);
                require(device.kind == DeviceKind::npu && !port->ports.empty(),
                        pool.id + ": endpoint incidence requires NPU ports");
                const std::set<std::string> distinct(port->ports.begin(), port->ports.end());
                require(!distinct.count("") && distinct.size() == port->ports.size(), pool.id + ": invalid port names");
            } else if (const auto* transit = std::get_if<TransitIncidence>(&incidence.target)) {
                auto device = topology.resolve(pool.scope_unit, transit->device);
                require(device.kind == DeviceKind::forwarder,
                        pool.id + ": transit incidence requires forwarders");
            } else {
                const auto& edge = std::get<EdgeIncidence>(incidence.target);
                auto unit = config.units.find(edge.unit);
                require(unit != config.units.end() && edge.connection_index < unit->second.connections.size(),
                        pool.id + ": unknown connection in edge incidence");
            }
        }
    }
}

Count parse_index(std::string_view text, const std::string& where) {
    Count value = 0;
    auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    require(result.ec == std::errc{} && result.ptr == text.data() + text.size(), where + ": invalid index");
    return value;
}

// Parse a component or child selector relative to its declaring unit.
IndexRange index_range(std::string_view suffix, Count size, bool allow_slice, const std::string& where) {
    if (suffix.empty() || suffix == "[*]") return {0, size};
    require(suffix.size() >= 3 && suffix.front() == '[' && suffix.back() == ']', where + ": invalid selector");
    const auto inside = suffix.substr(1, suffix.size() - 2);
    const auto colon = inside.find(':');
    const auto first = parse_index(inside.substr(0, colon), where);
    require(first < size, where + ": index outside component count");
    if (colon == std::string_view::npos) return {first, 1};
    require(allow_slice, where + ": child selector requires a single index or *");
    const auto end = parse_index(inside.substr(colon + 1), where);
    require(end > first && end <= size, where + ": invalid component slice");
    return {first, end - first};
}

Count local_index(const EndpointSet& end, const Selector& selector, Count ordinal) {
    if (!selector.indices.empty()) ordinal = selector.indices.at(ordinal);
    return end.devices.first + ordinal % end.devices.count;
}

using DeviceRef = std::pair<std::string, std::string>;

DeviceRef declaration(const EndpointSet& end) {
    return {end.declaring_unit, end.component};
}

// Number of endpoints in each plane, represented by runs of equal multiplicity.
// Selecting every device of a regular template produces one run, even for very large counts.
struct PlaneRun { Count first, end, multiplicity; };

std::vector<PlaneRun> plane_runs(const EndpointSet& end, const Selector& selector, Count plane_width) {
    std::vector<PlaneRun> runs;
    auto append = [&](Count first, Count stop, Count count) {
        if (first == stop) return;
        if (!runs.empty() && runs.back().end == first && runs.back().multiplicity == count)
            runs.back().end = stop;
        else
            runs.push_back({first, stop, count});
    };
    if (!selector.indices.empty()) {
        std::map<Count, Count> counts;
        for (auto index : selector.indices)
            ++counts[(end.devices.first + index % end.devices.count) / plane_width];
        for (auto [plane, count] : counts) append(plane, plane + 1, count);
        return runs;
    }
    const Count replicas = end.count / end.devices.count;
    const Count begin = end.devices.first, stop = begin + end.devices.count;
    const Count first = begin / plane_width, last = (stop - 1) / plane_width;
    if (first == last) {
        append(first, first + 1, end.count);
    } else {
        append(first, first + 1, multiply(plane_width - begin % plane_width, replicas));
        if (last > first + 1)
            append(first + 1, last, multiply(plane_width, replicas));
        append(last, last + 1, multiply((stop - 1) % plane_width + 1, replicas));
    }
    return runs;
}

Count same_plane_pairs(const std::vector<PlaneRun>& src, const std::vector<PlaneRun>& tar) {
    Count result = 0;
    std::size_t i = 0, j = 0;
    while (i < src.size() && j < tar.size()) {
        const auto& a = src[i];
        const auto& b = tar[j];
        const auto begin = std::max(a.first, b.first), end = std::min(a.end, b.end);
        if (begin < end)
            result = add(result, multiply(end - begin, multiply(a.multiplicity, b.multiplicity)));
        if (a.end <= b.end) ++i;
        if (b.end <= a.end) ++j;
    }
    return result;
}

bool same_selection(const EndpointSet& a, const Selector& sa, const EndpointSet& b, const Selector& sb) {
    if (declaration(a) != declaration(b) || a.count != b.count) return false;
    auto equal = [](IndexRange x, IndexRange y) { return x.first == y.first && x.count == y.count; };
    if (sa.indices == sb.indices && equal(a.devices, b.devices) &&
        std::equal(a.child_ranges.begin(), a.child_ranges.end(), b.child_ranges.begin(), b.child_ranges.end(), equal))
        return true;
    if (sa.indices.empty() && sb.indices.empty()) return false;
    // At least one side is an explicit list. Compare only as many entries as authored in the input.
    for (Count i = 0; i < a.count; ++i) {
        if (local_index(a, sa, i) != local_index(b, sb, i)) return false;
        auto ai = (sa.indices.empty() ? i : sa.indices[i]) / a.devices.count;
        auto bi = (sb.indices.empty() ? i : sb.indices[i]) / b.devices.count;
        for (auto j = a.child_ranges.size(); j > 0; --j) {
            auto ar = a.child_ranges[j - 1], br = b.child_ranges[j - 1];
            if (ar.first + ai % ar.count != br.first + bi % br.count) return false;
            ai /= ar.count;
            bi /= br.count;
        }
    }
    return true;
}

Count connection_pairs(const TopologyConfig& config, const Connection& c, const EndpointSet& src,
                       const EndpointSet& tar, std::map<DeviceRef, Count>& plane_counts) {
    const bool same = same_selection(src, c.src, tar, c.tar);
    require(c.port_num && c.plane_num && positive(c.port_gigabytes_per_second) && nonnegative(c.latency_us) &&
            (!c.utilization || ratio(*c.utilization)), "invalid ports, planes, bandwidth, utilization or latency");
    require((c.type == Wiring::grouped) == c.group_size.has_value(), "GROUPED requires group_size");
    require((c.pairing == Pairing::pairs) == !c.pairs.empty(), "explicit pairs require a nonempty pairs list");
    if (c.type != Wiring::clos) {
        require(c.plane_num == 1 && c.pairing == Pairing::all, "plane selection and pairing require CLOS");
        if (c.type == Wiring::fullmesh && same) {
            require(src.kind == DeviceKind::npu, "same-set FULLMESH requires NPUs");
            const Count n = src.count;
            return n % 2 ? multiply(n, (n - 1) / 2) : multiply(n / 2, n - 1);
        }
        require(!same && src.kind == DeviceKind::forwarder && tar.kind == DeviceKind::forwarder,
                "cross-set FULLMESH and GROUPED require distinct forwarder sets");
        if (c.type == Wiring::fullmesh) return multiply(src.count, tar.count);
        require(c.type == Wiring::grouped, "unknown wiring type");
        auto [ns, nt] = *c.group_size;
        require(ns && nt && src.count % ns == 0 && tar.count % nt == 0 && src.count / ns == tar.count / nt,
                "GROUPED requires equally many complete source and target groups");
        return multiply(src.count, nt);
    }
    require(!same && tar.kind == DeviceKind::forwarder, "CLOS requires an upstream forwarder");
    auto plane_width = [&](const EndpointSet& end) {
        const auto count = config.units.at(end.declaring_unit).devices.at(end.component);
        require(count % c.plane_num == 0, end.component + " count must be divisible by plane_num in its declaring unit");
        auto it = plane_counts.emplace(declaration(end), c.plane_num).first;
        require(it->second == c.plane_num, end.component + " has conflicting plane_num declarations");
        return count / c.plane_num;
    };
    const auto tar_width = plane_width(tar);
    const bool src_is_switch = src.kind == DeviceKind::forwarder;
    const auto src_width = src_is_switch ? plane_width(src) : 0;
    auto check_pair = [&](Count i, Count j) {
        require(i < src.count && j < tar.count, "pair index outside selection");
        if (src_is_switch)
            require(local_index(src, c.src, i) / src_width == local_index(tar, c.tar, j) / tar_width,
                    "explicit pair crosses planes");
    };
    if (c.pairing == Pairing::pairs) {
        std::set<std::pair<Count, Count>> seen;
        for (const auto& pair : c.pairs) {
            check_pair(pair.first, pair.second);
            require(seen.insert(pair).second, "duplicate explicit pair");
        }
        return c.pairs.size();
    }
    if (c.pairing == Pairing::one_to_one) {
        require(src.count == tar.count, "one_to_one requires equal selection sizes");
        if (src_is_switch && c.plane_num > 1) {
            if (!c.src.indices.empty() || !c.tar.indices.empty()) {
                for (Count i = 0; i < src.count; ++i) check_pair(i, i);
            } else {
                // In each child the local indices are ordered, repeating the same plane sequence.
                auto a = plane_runs(src, c.src, src_width), b = plane_runs(tar, c.tar, tar_width);
                const bool constant = a.size() == 1 && a.front().end - a.front().first == 1;
                require((constant || src.devices.count == tar.devices.count) &&
                        std::equal(a.begin(), a.end(), b.begin(), b.end(), [](PlaneRun x, PlaneRun y) {
                            return x.first == y.first && x.end == y.end && x.multiplicity == y.multiplicity;
                        }), "one_to_one crosses planes");
            }
        }
        return src.count;
    }
    require(c.pairing == Pairing::all, "unknown connection pairing");
    if (!src_is_switch || c.plane_num == 1) return multiply(src.count, tar.count);
    return same_plane_pairs(plane_runs(src, c.src, src_width), plane_runs(tar, c.tar, tar_width));
}

void reject_repeated_rule(const Unit& unit, const UnitPopulation& group,
                          const Connection& current, const ConnectionLayout& layout) {
    if (!layout.links) return;
    for (std::size_t i = 0; i < group.connections.size(); ++i) {
        const auto& previous = unit.connections[i];
        if (current.type != previous.type || current.pairing != previous.pairing ||
            current.pairs != previous.pairs || current.group_size != previous.group_size) continue;
        const auto& other = group.connections[i];
        if (same_selection(layout.src, current.src, other.src, previous.src) &&
            same_selection(layout.tar, current.tar, other.tar, previous.tar))
            throw std::invalid_argument("repeated wiring declaration; use port_num for parallel links");
    }
}

} // namespace

std::string_view name(Wiring wiring) {
    switch (wiring) {
    case Wiring::fullmesh: return "FULLMESH";
    case Wiring::clos: return "CLOS";
    case Wiring::grouped: return "GROUPED";
    }
    throw std::invalid_argument("unknown wiring type");
}

EndpointSet Topology::resolve(const std::string& scope, const Selector& selector) const {
    const auto& text = selector.path;
    const auto where = scope + ": '" + text + "'";
    require(config_.units.count(scope) && !text.empty(), where + ": missing scope or selector");
    EndpointSet result{};
    result.declaring_unit = scope;
    std::string_view path(text);
    auto descend = [&](const std::string& child_name, std::string_view indices) {
        const auto& child = config_.units.at(result.declaring_unit).child;
        require(child && child->name == child_name, where + ": unknown child '" + child_name + "'");
        result.child_ranges.push_back(index_range(indices, child->count, false, where));
        result.declaring_unit = child->name;
    };
    if (path.front() == '{') {
        const auto brace = path.find('}');
        require(brace != path.npos && brace + 1 < path.size(), where + ": invalid child reference");
        descend(std::string(path.substr(1, brace - 1)), {});
        path.remove_prefix(brace + 1);
        const std::string component(path);
        identifier(component);
        // Concise references search the entire named child's subtree, including its local devices.
        std::string owner;
        for (auto unit = result.declaring_unit; ; ) {
            const auto& definition = config_.units.at(unit);
            if (definition.devices.count(component)) {
                require(owner.empty(), where + ": ambiguous component; use an explicit path");
                owner = unit;
            }
            if (!definition.child) break;
            unit = definition.child->name;
        }
        require(!owner.empty(), where + ": unknown descendant device");
        while (result.declaring_unit != owner)
            descend(config_.units.at(result.declaring_unit).child->name, {});
    } else {
        auto dot = path.find('.');
        while (dot != path.npos) {
            const auto segment = path.substr(0, dot);
            const auto bracket = segment.find('[');
            require(bracket != segment.npos, where + ": qualify child name with [*] or [index]");
            descend(std::string(segment.substr(0, bracket)), segment.substr(bracket));
            path.remove_prefix(dot + 1);
            dot = path.find('.');
        }
    }
    const auto bracket = path.find('[');
    result.component = path.substr(0, bracket);
    const auto& devices = config_.units.at(result.declaring_unit).devices;
    auto device = devices.find(result.component);
    require(device != devices.end(), where + ": unknown device '" + result.component + "'");
    result.kind = device_kind(config_, result.component);
    result.devices = index_range(bracket == path.npos ? std::string_view{} : path.substr(bracket),
                                 device->second, true, where);
    result.count = result.devices.count;
    for (const auto& group : result.child_ranges) result.count = multiply(result.count, group.count);
    if (!selector.indices.empty()) {
        std::set<Count> unique;
        for (Count i : selector.indices)
            require(i < result.count && unique.insert(i).second, where + ": duplicate or out-of-range index");
        result.count = selector.indices.size();
    }
    return result;
}

Topology::Topology(TopologyConfig config) : config_(std::move(config)) {
    validate_metadata(config_);
    const auto& units = config_.units;
    std::set<std::string> children;
    for (const auto& [key, unit] : units) {
        identifier(key);
        require(key.front() != '$', "unit name uses reserved $ prefix");
        if (unit.child) {
            require(unit.child->count && units.count(unit.child->name), key + ": missing or empty child unit");
            children.insert(unit.child->name);
        }
    }
    std::string root;
    for (const auto& [key, unit] : units) {
        if (!children.count(key)) {
            require(root.empty(), "multiple root units");
            root = key;
        }
    }
    require(!root.empty(), "missing root unit or cyclic hierarchy");
    Count instances = 1;
    for (std::string key = root; ; ) {
        hierarchy_.push_back({key, instances, 0, 0, {}});
        const auto& child = units.at(key).child;
        if (!child) break;
        require(hierarchy_.size() < units.size(), "cyclic hierarchy");
        instances = multiply(instances, child->count);
        key = child->name;
    }
    require(hierarchy_.size() == units.size(), "unreachable unit or cyclic hierarchy");
    std::reverse(hierarchy_.begin(), hierarchy_.end());
    std::map<DeviceRef, Count> plane_counts;
    Count xpus = 0;
    for (auto& population : hierarchy_) {
        const auto& unit = units.at(population.name);
        if (unit.child) xpus = multiply(xpus, unit.child->count);
        for (const auto& [component, count] : unit.devices) {
            identifier(component);
            require(count > 0, population.name + "." + component + ": device count must be positive");
            if (device_kind(config_, component) == DeviceKind::npu) {
                require(!unit.child, "NPUs must be declared in leaf units");
                xpus = add(xpus, count);
            }
        }
        require(xpus > 0, population.name + ": leaf unit must contain NPUs");
        population.xpus_per_unit = xpus;

        auto latency = unit.p2p_latency_us;
        require(!latency || nonnegative(*latency), population.name + ": invalid p2p_latency_us");
        for (std::size_t i = 0; i < unit.connections.size(); ++i) {
            const auto& c = unit.connections[i];
            try {
                require(!latency || *latency == c.latency_us, "inconsistent unit latency_us");
                latency = c.latency_us;
                auto src = resolve(population.name, c.src), tar = resolve(population.name, c.tar);
                auto count = multiply(connection_pairs(config_, c, src, tar, plane_counts), c.port_num);
                ConnectionLayout layout{std::move(src), std::move(tar), count};
                reject_repeated_rule(unit, population, c, layout);
                population.connections.push_back(std::move(layout));
            } catch (const std::invalid_argument& error) {
                throw std::invalid_argument(population.name + ".connections[" + std::to_string(i) + "]: " + error.what());
            }
        }
        require(latency.has_value(), population.name + ": empty connections requires p2p_latency_us");
        population.p2p_latency_us = *latency;
    }
    validate_pools(*this);
}

} // namespace comm
