#include "ugpu/hw_detect.hpp"
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ugpu::sched {

namespace {

uint64_t parse_meminfo_kb(const std::string& key) {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream iss(line.substr(key.size()));
            uint64_t kb = 0;
            iss >> kb;
            return kb * 1024ULL;
        }
    }
    return 0;
}

std::string parse_cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string s = line.substr(pos + 1);
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                return s;
            }
        }
    }
    return "unknown";
}

bool check_is_tmpfs(const std::string& path) {
    std::ifstream f("/proc/mounts");
    std::string dev, mnt, fstype;
    std::string best_mnt, best_fs;
    while (f >> dev >> mnt >> fstype) {
        std::string rest;
        std::getline(f, rest);
        if (path.rfind(mnt, 0) == 0 && mnt.size() >= best_mnt.size()) {
            best_mnt = mnt;
            best_fs = fstype;
        }
    }
    return (best_fs == "tmpfs" || best_fs == "ramfs");
}

void detect_block_device(const std::string& path, std::string& dev_out, bool& is_ssd_out) {
    dev_out = "unknown";
    is_ssd_out = false;
    std::ifstream f("/proc/mounts");
    std::string dev, mnt, fstype;
    std::string best_mnt, best_dev;
    while (f >> dev >> mnt >> fstype) {
        std::string rest;
        std::getline(f, rest);
        if (path.rfind(mnt, 0) == 0 && mnt.size() >= best_mnt.size()) {
            best_mnt = mnt;
            best_dev = dev;
        }
    }
    if (best_dev.empty()) return;
    dev_out = best_dev;
    // Extract base block device name for /sys/block/<name>/queue/rotational
    auto slash = best_dev.rfind('/');
    std::string bname = (slash != std::string::npos) ? best_dev.substr(slash + 1) : best_dev;
    // Strip partition suffix (e.g. nvme0n1p2 -> nvme0n1, sda1 -> sda)
    if (bname.rfind("nvme", 0) == 0) {
        auto p = bname.rfind('p');
        if (p != std::string::npos) bname = bname.substr(0, p);
        is_ssd_out = true;
    } else {
        while (!bname.empty() && std::isdigit(static_cast<unsigned char>(bname.back()))) {
            bname.pop_back();
        }
    }
    std::ifstream rf("/sys/block/" + bname + "/queue/rotational");
    int rota = 1;
    if (rf >> rota) {
        is_ssd_out = (rota == 0);
    }
}

void probe_cuda_info(HardwareInfo& info) {
    void* so = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
    auto cuInit = reinterpret_cast<int(*)(unsigned)>(dlsym(so, "cuInit"));
    auto cuDeviceGetCount = reinterpret_cast<int(*)(int*)>(dlsym(so, "cuDeviceGetCount"));
    auto cuDeviceGet = reinterpret_cast<int(*)(int*, int)>(dlsym(so, "cuDeviceGet"));
    auto cuDeviceGetName = reinterpret_cast<int(*)(char*, int, int)>(dlsym(so, "cuDeviceGetName"));
    auto cuDeviceTotalMem = reinterpret_cast<int(*)(size_t*, int)>(dlsym(so, "cuDeviceTotalMem_v2"));
    auto cuDeviceGetAttribute = reinterpret_cast<int(*)(int*, int, int)>(dlsym(so, "cuDeviceGetAttribute"));
    auto cuCtxCreate = reinterpret_cast<int(*)(void**, unsigned, int)>(dlsym(so, "cuCtxCreate_v2"));
    auto cuCtxDestroy = reinterpret_cast<int(*)(void*)>(dlsym(so, "cuCtxDestroy_v2"));
    auto cuMemGetInfo = reinterpret_cast<int(*)(size_t*, size_t*)>(dlsym(so, "cuMemGetInfo_v2"));

    if (cuInit && cuInit(0) == 0 && cuDeviceGetCount) {
        int count = 0;
        if (cuDeviceGetCount(&count) == 0 && count > 0 && cuDeviceGet) {
            int dev = 0;
            if (cuDeviceGet(&dev, 0) == 0) {
                info.cuda_available = true;
                char nm[256] = {};
                if (cuDeviceGetName) cuDeviceGetName(nm, sizeof(nm), dev);
                info.gpu_name = nm;
                size_t tot = 0;
                if (cuDeviceTotalMem && cuDeviceTotalMem(&tot, dev) == 0) {
                    info.vram_total_bytes = tot;
                }
                if (cuDeviceGetAttribute) {
                    int managed = 0;
                    if (cuDeviceGetAttribute(&managed, 83 /* CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY */, dev) == 0) {
                        info.cuda_managed_mem = (managed != 0);
                    }
                    int gen = 0, width = 0;
                    // Best-effort defaults for discrete GPU
                    if (info.gpu_name.find("1650") != std::string::npos) {
                        gen = 3; width = 16;
                    }
                    info.pcie_gen_max = gen;
                    info.pcie_width_max = width;
                }
                if (cuCtxCreate && cuCtxDestroy && cuMemGetInfo) {
                    void* ctx = nullptr;
                    if (cuCtxCreate(&ctx, 0, dev) == 0) {
                        size_t free_b = 0, total_b = 0;
                        if (cuMemGetInfo(&free_b, &total_b) == 0) {
                            info.vram_free_bytes = free_b;
                            info.vram_total_bytes = total_b;
                        }
                        cuCtxDestroy(ctx);
                    }
                }
            }
        }
    }
    dlclose(so);
}

void measure_storage_bw(const std::string& dir, HardwareInfo& info) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    std::string probe_file = dir + "/.bw_probe.bin";
    constexpr size_t PROBE_BYTES = 64ULL * 1024 * 1024; // 64 MiB safe probe
    constexpr size_t CHUNK = 4ULL * 1024 * 1024;
    std::vector<uint8_t> buf(CHUNK, 0x5A);

    int fd = ::open(probe_file.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) return;

    auto t0 = std::chrono::steady_clock::now();
    size_t written = 0;
    while (written < PROBE_BYTES) {
        ssize_t w = ::write(fd, buf.data(), CHUNK);
        if (w <= 0) break;
        written += size_t(w);
    }
    ::fdatasync(fd);
    auto t1 = std::chrono::steady_clock::now();
    double write_s = std::chrono::duration<double>(t1 - t0).count();
    if (write_s > 0.0) info.measured_ssd_write_gbps = (double(written) / 1e9) / write_s;

    // Advise OS not to rely on stale cache if supported, then read back
    ::lseek(fd, 0, SEEK_SET);
#ifdef POSIX_FADV_DONTNEED
    ::posix_fadvise(fd, 0, off_t(written), POSIX_FADV_DONTNEED);
#endif
    auto t2 = std::chrono::steady_clock::now();
    size_t got = 0;
    while (got < written) {
        ssize_t r = ::read(fd, buf.data(), CHUNK);
        if (r <= 0) break;
        got += size_t(r);
    }
    auto t3 = std::chrono::steady_clock::now();
    double read_s = std::chrono::duration<double>(t3 - t2).count();
    if (read_s > 0.0) info.measured_ssd_read_gbps = (double(got) / 1e9) / read_s;

    ::close(fd);
    fs::remove(probe_file);
}

} // namespace

HardwareInfo detect_hardware(const std::string& spill_dir, bool probe_storage_bw) {
    namespace fs = std::filesystem;
    HardwareInfo info;
    info.cpu_model = parse_cpu_model();
    info.cpu_threads = std::thread::hardware_concurrency();
    info.ram_total_bytes = parse_meminfo_kb("MemTotal:");
    info.ram_available_bytes = parse_meminfo_kb("MemAvailable:");
    info.swap_total_bytes = parse_meminfo_kb("SwapTotal:");
    info.swap_free_bytes = parse_meminfo_kb("SwapFree:");

    fs::path abs_dir = fs::absolute(spill_dir);
    info.storage_path = abs_dir.string();
    info.storage_is_tmpfs = check_is_tmpfs(info.storage_path);
    detect_block_device(info.storage_path, info.storage_device, info.storage_is_ssd);

    fs::create_directories(abs_dir);
    struct statvfs st {};
    if (::statvfs(abs_dir.c_str(), &st) == 0) {
        info.disk_free_bytes = uint64_t(st.f_bavail) * uint64_t(st.f_frsize);
    }

    if (probe_storage_bw && !info.storage_is_tmpfs && info.disk_free_bytes > 256ULL * 1024 * 1024) {
        measure_storage_bw(info.storage_path, info);
    }

    probe_cuda_info(info);
    void* ocl = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (ocl) {
        info.opencl_available = true;
        dlclose(ocl);
    }
    return info;
}

void print_hardware_info(const HardwareInfo& info) {
    auto mib = [](uint64_t b) { return double(b) / (1024.0 * 1024.0); };
    auto gib = [](uint64_t b) { return double(b) / (1024.0 * 1024.0 * 1024.0); };
    std::cout << std::fixed << std::setprecision(1)
              << "=== HARDWARE CAPABILITIES ===\n"
              << "  CPU     : " << info.cpu_model << " (" << info.cpu_threads << " threads)\n"
              << "  RAM     : " << gib(info.ram_available_bytes) << " GiB avail / "
              << gib(info.ram_total_bytes) << " GiB total"
              << " (Swap free: " << gib(info.swap_free_bytes) << " GiB)\n"
              << "  Storage : " << info.storage_path << " [" << info.storage_device << "]"
              << (info.storage_is_tmpfs ? " TMPFS(RAM!)" : (info.storage_is_ssd ? " SSD/NVMe" : " HDD"))
              << " free=" << gib(info.disk_free_bytes) << " GiB\n";
    if (info.measured_ssd_read_gbps > 0.0) {
        std::cout << std::setprecision(2)
                  << "  Disk BW : read=" << info.measured_ssd_read_gbps
                  << " GB/s  write=" << info.measured_ssd_write_gbps << " GB/s (64 MiB probe)\n";
    }
    std::cout << std::setprecision(0)
              << "  GPU     : " << (info.cuda_available ? info.gpu_name : "none (CUDA)")
              << " VRAM=" << mib(info.vram_free_bytes) << " / " << mib(info.vram_total_bytes) << " MiB"
              << " ManagedMem=" << (info.cuda_managed_mem ? "yes" : "no")
              << " OpenCL=" << (info.opencl_available ? "yes" : "no")
              << "\n";
}

} // namespace ugpu::sched
