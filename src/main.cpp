#include "topology.hpp"

#include <exception>
#include <iostream>

#ifdef _WIN32
int wmain(int argc, wchar_t* argv[]) {
#else
int main(int argc, char* argv[]) {
#endif
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: topo INPUT.jsonc [OUTPUT.jsonc]\n";
        return 2;
    }
    try {
        const auto topology = comm::Topology::load(argv[1]);
        if (argc == 3) {
            topology.save(argv[2]);
        }
        std::cout << topology.xpu_count() << " XPUs, " << topology.hierarchy().size() << " levels\n";
        for (const auto& group : topology.hierarchy()) {
            std::cout << group.name << "  instances=" << group.instances
                      << "  XPUs/unit=" << group.xpus_per_unit << '\n';
            const auto& rules = topology.config().units.at(group.name).connections;
            for (std::size_t i = 0; i < rules.size(); ++i) {
                const auto& rule = rules[i];
                const auto& layout = group.connections[i];
                std::cout << "  " << layout.src.declaring_unit << '.' << layout.src.component
                          << " -> " << layout.tar.declaring_unit << '.' << layout.tar.component
                          << "  " << comm::name(rule.type) << "  planes=" << rule.plane_num
                          << "  ports/pair=" << rule.port_num << "  " << rule.port_gigabytes_per_second
                          << " GB/s/port  links/unit=" << layout.links
                          << "  latency=" << rule.latency_us << " us\n";
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
