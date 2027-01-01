#pragma once
#include <cstdint>
#include <string>

namespace ugpu::sched {

struct HardwareInfo {
    std::string cpu_model;
    uint32_t cpu_threads = 0;
    uint64_t ram_total_bytes = 0;
    uint64_t ram_available_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;

    std::string storage_path;
    std::string storage_device;
    bool storage_is_ssd = false;
    bool storage_is_tmpfs = false;
    uint64_t disk_free_bytes = 0;
    double measured_ssd_read_gbps = 0.0;
    double measured_ssd_write_gbps = 0.0;

    std::string gpu_name;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    int pcie_gen_max = 0;
    int pcie_width_max = 0;
    bool cuda_available = false;
    bool cuda_managed_mem = false;
    bool opencl_available = false;
};

HardwareInfo detect_hardware(const std::string& spill_dir = ".ugpu_spill",
                             bool probe_storage_bw = false);

void print_hardware_info(const HardwareInfo& info);

} // namespace ugpu::sched
