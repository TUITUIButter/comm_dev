#include "collective.hpp"

#include <json/json.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace comm;
using Clock = std::chrono::steady_clock;

void usage(std::ostream& out) {
    out << "collective TOPO.jsonc reduce_scatter|allreduce|all_to_all|moe_all_to_allv --bytes B\n"
           "  [--world W | --isolated] [--ranks R | --size P | --groups 'G1|G2|...'] [--observed-group INDEX] [--rank ID] [--timeline]\n"
           "  [--dtype float32|float16|bfloat16|int32] [--hbm-gbps G] [--sum-elements-per-us E]\n"
           "  [--premul-elements-per-us E] [--same-buffer] [--repeat N]\n"
           "The default world is the whole topology. --bytes is the entire input per rank.\n";
}

template<class T> T integer(std::string_view s) {
    T value{};
    auto end = s.data()+s.size();
    auto result = std::from_chars(s.data(),end,value);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("expected an unsigned integer");
    return value;
}

long double rate(const std::string& s) {
    std::size_t pos;
    auto v = std::stold(s,&pos);
    if (pos != s.size()) throw std::invalid_argument("invalid rate");
    return v;
}

template<class V> Json::Value counts(const V& v) {
    Json::Value a(Json::arrayValue);
    for (auto x : v) a.append(Json::UInt64(x));
    return a;
}

Json::Value byte_count(long double bytes) {
    if (bytes < std::ldexp(1.0L,64) && std::floor(bytes) == bytes)
        return Json::UInt64(bytes);
    return static_cast<double>(bytes);
}

Json::Value work(const CollectiveWork& w) {
    Json::Value v;
    v["messages"] = counts(w.messages);
    for (auto bytes : w.network_bytes) v["network_bytes"].append(byte_count(bytes));
    v["sum_additions"] = Json::UInt64(w.sum_additions);
    v["copy_bytes"] = byte_count(w.copy_bytes);
    v["premul_elements"] = Json::UInt64(w.premul_elements);
    v["hbm_bytes"] = byte_count(w.hbm_bytes);
    return v;
}
Json::Value optional_time(std::optional<long double> x) {
    return x ? Json::Value(static_cast<double>(*x)) : Json::Value{};
}
double us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double,std::micro>(end-start).count();
}
double median(std::vector<double>& v) {
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2] + v[v.size()/2])/2;
}

} // namespace

int main(int argc, char** argv) {
    using namespace comm;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") { usage(std::cout); return 0; }
        if (argc < 3) { usage(std::cerr); return 2; }
        CollectiveRequest req;
        std::string op = argv[2];
        if (op == "all_to_all") req.op = Collective::all_to_all;
        else if (op == "moe_all_to_allv" || op == "all_to_allv") req.op = Collective::moe_all_to_allv;
        else if (op == "allreduce") req.op = Collective::allreduce;
        else if (op != "reduce_scatter") throw std::invalid_argument("unknown operation " + op);
        std::optional<unsigned> world, size, observed;
        std::optional<Count> bytes;
        std::vector<unsigned> seed;
        std::vector<std::vector<unsigned>> groups;
        unsigned repeat = 1;
        bool isolated = false;
        for (int i = 3; i < argc; ++i) {
            std::string_view arg = argv[i];
            if (arg == "--timeline") { req.timeline = true; continue; }
            if (arg == "--isolated") { isolated = true; continue; }
            if (arg == "--same-buffer") { req.same_buffer = true; continue; }
            if (++i == argc) throw std::invalid_argument("missing value after " + std::string(arg));
            std::string val = argv[i];
            if (arg == "--world") world = integer<unsigned>(val);
            else if (arg == "--size") size = integer<unsigned>(val);
            else if (arg == "--ranks") seed = ordered_ranks(val);
            else if (arg == "--groups") {
                std::string_view spec = val;
                for (;;) {
                    auto p = spec.find('|');
                    groups.push_back(ordered_ranks(spec.substr(0,p)));
                    if (p == spec.npos) break;
                    spec.remove_prefix(p+1);
                }
            }
            else if (arg == "--observed-group") observed = integer<unsigned>(val);
            else if (arg == "--rank") req.view_rank = integer<unsigned>(val);
            else if (arg == "--repeat") repeat = integer<unsigned>(val);
            else if (arg == "--bytes") bytes = integer<Count>(val);
            else if (arg == "--dtype") req.dtype = val;
            else if (arg == "--sum-elements-per-us") req.sum_elements_per_us = rate(val);
            else if (arg == "--premul-elements-per-us") req.premul_elements_per_us = rate(val);
            else if (arg == "--hbm-gbps") req.hbm_GBps = rate(val);
            else throw std::invalid_argument("unknown option " + std::string(arg));
        }
        if (!bytes) throw std::invalid_argument("provide --bytes with the entire input per rank");
        if (!repeat || (isolated && (world || !groups.empty())) || (world && !*world) ||
            (observed && groups.empty()) || (size.has_value() + !seed.empty() + !groups.empty() > 1))
            throw std::invalid_argument("incompatible world, seed, partition or repetition options");
        req.input_bytes = *bytes;
        auto start = Clock::now();
        auto topo = Topology::load(argv[1]);
        auto load_us = us(start,Clock::now());
        if (topo.xpu_count() > 131072) throw std::invalid_argument("deployment outside supported rank range");
        const unsigned w = isolated ? 0 : world.value_or(topo.xpu_count());
        if (groups.empty() && seed.empty()) {
            unsigned p = size.value_or(w ? w : topo.xpu_count());
            if (!p || p > topo.xpu_count()) throw std::invalid_argument("invalid group size");
            seed = ordered_ranks("0-" + std::to_string(p-1));
        }
        std::vector<double> plans, solves, totals;
        CollectiveResult result;
        auto sample = [&](bool record) {
            auto begin = Clock::now();
            auto plan = groups.empty() ? CollectivePlan(topo,w,seed,req)
                                       : CollectivePlan(topo,w,groups,observed.value_or(0),req);
            auto planned = Clock::now();
            result = plan.solve();
            auto end = Clock::now();
            if (record) {
                plans.push_back(us(begin,planned));
                solves.push_back(us(planned,end));
                totals.push_back(us(begin,end));
            }
        };
        if (repeat > 1) sample(false);
        for (unsigned i = 0; i < repeat; ++i) sample(true);
        Json::Value out;
        out["op"] = op;
        out["world_size"] = w ? w : result.group_size;
        out["groups"] = result.groups;
        out["group_size"] = result.group_size;
        out["compression"] = result.compression;
        out["planned_actions"] = Json::UInt64(result.planned_actions);
        out["route_classes"] = Json::UInt64(result.route_classes);
        out["event_intervals"] = Json::UInt64(result.event_intervals);
        out["startup_us"] = double(result.startup_us);
        out["group_elapsed_us"] = double(result.group_elapsed_us);
        out["round_elapsed_us"] = double(result.round_elapsed_us);
        out["group_barrier_us"] = optional_time(result.group_barrier_us);
        out["hbm_GBps"] = optional_time(result.hbm_GBps);
        out["sum_elements_per_us"] = optional_time(result.sum_elements_per_us);
        for (auto t : result.output_ready_us) out["output_ready_us"].append(double(t));
        out["view_rank"] = result.view_rank;
        for (auto b : result.card_tx_bytes) out["card_tx_bytes"].append(byte_count(b));
        for (auto b : result.card_rx_bytes) out["card_rx_bytes"].append(byte_count(b));
        if (req.timeline) {
            auto& timeline = out["timeline"] = Json::Value(Json::arrayValue);
            for (const auto& interval : result.timeline) {
                Json::Value v;
                v["begin_us"] = double(interval.begin_us);
                v["end_us"] = double(interval.end_us);
                v["world_messages_in_service"] = counts(interval.world_messages_in_service);
                for (auto rate : interval.world_network_GBps) v["world_network_GBps"].append(double(rate));
                v["peak_utilization"] = Json::Value(Json::objectValue);
                for (const auto& entry : interval.peak_utilization) v["peak_utilization"][entry.first] = double(entry.second);
                timeline.append(v);
            }
        }
        out["group_work"] = work(result.group);
        out["world_work"] = work(result.world);
        out["topology_load_us"] = load_us;
        out["samples"] = repeat;
        out["plan_us_p50"] = median(plans);
        out["solve_us_p50"] = median(solves);
        out["plan_and_solve_us_p50"] = median(totals);
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        std::cout << Json::writeString(writer,out) << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
