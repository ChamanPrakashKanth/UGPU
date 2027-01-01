#include "ugpu/runtime.hpp"
#include "spirv_emit.hpp"
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <vector>

namespace ugpu {
namespace vk {

using VkResult = int32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkCommandBuffer = void*;
using VkFence = uint64_t;

struct VkApplicationInfo {
    int32_t sType = 0; const void* pNext = nullptr;
    const char* pApplicationName = "ugpu"; uint32_t applicationVersion = 1;
    const char* pEngineName = "ugpu"; uint32_t engineVersion = 1;
    uint32_t apiVersion = (1u << 22) | (1u << 12); // 1.1
};
struct VkInstanceCreateInfo {
    int32_t sType = 1; const void* pNext = nullptr; VkFlags flags = 0;
    const VkApplicationInfo* pApplicationInfo = nullptr;
    uint32_t enabledLayerCount = 0; const char* const* ppEnabledLayerNames = nullptr;
    uint32_t enabledExtensionCount = 0; const char* const* ppEnabledExtensionNames = nullptr;
};
struct VkDeviceQueueCreateInfo {
    int32_t sType = 2; const void* pNext = nullptr; VkFlags flags = 0;
    uint32_t queueFamilyIndex = 0; uint32_t queueCount = 1; const float* pQueuePriorities = nullptr;
};
struct VkDeviceCreateInfo {
    int32_t sType = 3; const void* pNext = nullptr; VkFlags flags = 0;
    uint32_t queueCreateInfoCount = 1; const VkDeviceQueueCreateInfo* pQueueCreateInfos = nullptr;
    uint32_t enabledLayerCount = 0; const char* const* ppEnabledLayerNames = nullptr;
    uint32_t enabledExtensionCount = 0; const char* const* ppEnabledExtensionNames = nullptr;
    const void* pEnabledFeatures = nullptr;
};
struct VkBufferCreateInfo {
    int32_t sType = 12; const void* pNext = nullptr; VkFlags flags = 0;
    VkDeviceSize size = 0; VkFlags usage = 0x80 /* STORAGE_BUFFER */;
    int32_t sharingMode = 0; uint32_t queueFamilyIndexCount = 0; const uint32_t* pQueueFamilyIndices = nullptr;
};
struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; };
struct VkMemoryAllocateInfo {
    int32_t sType = 5; const void* pNext = nullptr;
    VkDeviceSize allocationSize = 0; uint32_t memoryTypeIndex = 0;
};
struct VkMemoryType { uint32_t propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; uint32_t flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkShaderModuleCreateInfo {
    int32_t sType = 16; const void* pNext = nullptr; VkFlags flags = 0;
    size_t codeSize = 0; const uint32_t* pCode = nullptr;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding; int32_t descriptorType; uint32_t descriptorCount;
    VkFlags stageFlags; const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    int32_t sType = 32; const void* pNext = nullptr; VkFlags flags = 0;
    uint32_t bindingCount = 0; const VkDescriptorSetLayoutBinding* pBindings = nullptr;
};
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset; uint32_t size; };
struct VkPipelineLayoutCreateInfo {
    int32_t sType = 30; const void* pNext = nullptr; VkFlags flags = 0;
    uint32_t setLayoutCount = 0; const VkDescriptorSetLayout* pSetLayouts = nullptr;
    uint32_t pushConstantRangeCount = 0; const VkPushConstantRange* pPushConstantRanges = nullptr;
};
struct VkPipelineShaderStageCreateInfo {
    int32_t sType = 18; const void* pNext = nullptr; VkFlags flags = 0;
    VkFlags stage = 0x20 /* COMPUTE */; VkShaderModule module = 0;
    const char* pName = "main"; const void* pSpecializationInfo = nullptr;
};
struct VkComputePipelineCreateInfo {
    int32_t sType = 29; const void* pNext = nullptr; VkFlags flags = 0;
    VkPipelineShaderStageCreateInfo stage{};
    VkPipelineLayout layout = 0; VkPipeline basePipelineHandle = 0; int32_t basePipelineIndex = -1;
};
struct VkDescriptorPoolSize { int32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    int32_t sType = 33; const void* pNext = nullptr; VkFlags flags = 0;
    uint32_t maxSets = 1; uint32_t poolSizeCount = 1; const VkDescriptorPoolSize* pPoolSizes = nullptr;
};
struct VkDescriptorSetAllocateInfo {
    int32_t sType = 34; const void* pNext = nullptr;
    VkDescriptorPool descriptorPool = 0; uint32_t descriptorSetCount = 1;
    const VkDescriptorSetLayout* pSetLayouts = nullptr;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range; };
struct VkWriteDescriptorSet {
    int32_t sType = 35; const void* pNext = nullptr;
    VkDescriptorSet dstSet = 0; uint32_t dstBinding = 0; uint32_t dstArrayElement = 0;
    uint32_t descriptorCount = 1; int32_t descriptorType = 7 /* STORAGE_BUFFER */;
    const void* pImageInfo = nullptr; const VkDescriptorBufferInfo* pBufferInfo = nullptr;
    const void* pTexelBufferView = nullptr;
};
struct VkCommandPoolCreateInfo {
    int32_t sType = 39; const void* pNext = nullptr; VkFlags flags = 2 /* RESET_CB */;
    uint32_t queueFamilyIndex = 0;
};
struct VkCommandBufferAllocateInfo {
    int32_t sType = 40; const void* pNext = nullptr;
    VkCommandPool commandPool = 0; int32_t level = 0; uint32_t commandBufferCount = 1;
};
struct VkCommandBufferBeginInfo {
    int32_t sType = 42; const void* pNext = nullptr; VkFlags flags = 1 /* ONE_TIME */;
    const void* pInheritanceInfo = nullptr;
};
struct VkSubmitInfo {
    int32_t sType = 4; const void* pNext = nullptr;
    uint32_t waitSemaphoreCount = 0; const void* pWaitSemaphores = nullptr; const void* pWaitDstStageMask = nullptr;
    uint32_t commandBufferCount = 1; const VkCommandBuffer* pCommandBuffers = nullptr;
    uint32_t signalSemaphoreCount = 0; const void* pSignalSemaphores = nullptr;
};
struct VkFenceCreateInfo { int32_t sType = 8; const void* pNext = nullptr; VkFlags flags = 0; };

struct API {
    void* so = nullptr;
#define FN(ret, name, ...) ret (*name)(__VA_ARGS__) = nullptr;
    FN(VkResult, vkCreateInstance, const VkInstanceCreateInfo*, const void*, VkInstance*)
    FN(void, vkDestroyInstance, VkInstance, const void*)
    FN(VkResult, vkEnumeratePhysicalDevices, VkInstance, uint32_t*, VkPhysicalDevice*)
    FN(void, vkGetPhysicalDeviceProperties, VkPhysicalDevice, void*)
    FN(void, vkGetPhysicalDeviceQueueFamilyProperties, VkPhysicalDevice, uint32_t*, uint32_t*)
    FN(void, vkGetPhysicalDeviceMemoryProperties, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)
    FN(VkResult, vkCreateDevice, VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)
    FN(void, vkDestroyDevice, VkDevice, const void*)
    FN(void, vkGetDeviceQueue, VkDevice, uint32_t, uint32_t, VkQueue*)
    FN(VkResult, vkCreateBuffer, VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)
    FN(void, vkDestroyBuffer, VkDevice, VkBuffer, const void*)
    FN(void, vkGetBufferMemoryRequirements, VkDevice, VkBuffer, VkMemoryRequirements*)
    FN(VkResult, vkAllocateMemory, VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)
    FN(void, vkFreeMemory, VkDevice, VkDeviceMemory, const void*)
    FN(VkResult, vkBindBufferMemory, VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)
    FN(VkResult, vkMapMemory, VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)
    FN(void, vkUnmapMemory, VkDevice, VkDeviceMemory)
    FN(VkResult, vkCreateShaderModule, VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)
    FN(void, vkDestroyShaderModule, VkDevice, VkShaderModule, const void*)
    FN(VkResult, vkCreateDescriptorSetLayout, VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*)
    FN(void, vkDestroyDescriptorSetLayout, VkDevice, VkDescriptorSetLayout, const void*)
    FN(VkResult, vkCreatePipelineLayout, VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)
    FN(void, vkDestroyPipelineLayout, VkDevice, VkPipelineLayout, const void*)
    FN(VkResult, vkCreateComputePipelines, VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*)
    FN(void, vkDestroyPipeline, VkDevice, VkPipeline, const void*)
    FN(VkResult, vkCreateDescriptorPool, VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)
    FN(void, vkDestroyDescriptorPool, VkDevice, VkDescriptorPool, const void*)
    FN(VkResult, vkAllocateDescriptorSets, VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)
    FN(void, vkUpdateDescriptorSets, VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)
    FN(VkResult, vkCreateCommandPool, VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)
    FN(void, vkDestroyCommandPool, VkDevice, VkCommandPool, const void*)
    FN(VkResult, vkAllocateCommandBuffers, VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)
    FN(VkResult, vkResetCommandBuffer, VkCommandBuffer, VkFlags)
    FN(VkResult, vkBeginCommandBuffer, VkCommandBuffer, const VkCommandBufferBeginInfo*)
    FN(VkResult, vkEndCommandBuffer, VkCommandBuffer)
    FN(void, vkCmdBindPipeline, VkCommandBuffer, int32_t, VkPipeline)
    FN(void, vkCmdBindDescriptorSets, VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*)
    FN(void, vkCmdPushConstants, VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*)
    FN(void, vkCmdDispatch, VkCommandBuffer, uint32_t, uint32_t, uint32_t)
    FN(VkResult, vkCreateFence, VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)
    FN(void, vkDestroyFence, VkDevice, VkFence, const void*)
    FN(VkResult, vkResetFences, VkDevice, uint32_t, const VkFence*)
    FN(VkResult, vkWaitForFences, VkDevice, uint32_t, const VkFence*, uint32_t, uint64_t)
    FN(VkResult, vkQueueSubmit, VkQueue, uint32_t, const VkSubmitInfo*, VkFence)
    FN(VkResult, vkQueueWaitIdle, VkQueue)
#undef FN
    API() {
        so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!so) throw std::runtime_error("libvulkan.so.1 not found");
#define LOAD(x) x = reinterpret_cast<decltype(x)>(dlsym(so, #x)); if (!x) throw std::runtime_error("Missing Vulkan symbol: " #x);
        LOAD(vkCreateInstance) LOAD(vkDestroyInstance) LOAD(vkEnumeratePhysicalDevices)
        LOAD(vkGetPhysicalDeviceProperties) LOAD(vkGetPhysicalDeviceQueueFamilyProperties)
        LOAD(vkGetPhysicalDeviceMemoryProperties) LOAD(vkCreateDevice) LOAD(vkDestroyDevice)
        LOAD(vkGetDeviceQueue) LOAD(vkCreateBuffer) LOAD(vkDestroyBuffer)
        LOAD(vkGetBufferMemoryRequirements) LOAD(vkAllocateMemory) LOAD(vkFreeMemory)
        LOAD(vkBindBufferMemory) LOAD(vkMapMemory) LOAD(vkUnmapMemory)
        LOAD(vkCreateShaderModule) LOAD(vkDestroyShaderModule) LOAD(vkCreateDescriptorSetLayout)
        LOAD(vkDestroyDescriptorSetLayout) LOAD(vkCreatePipelineLayout) LOAD(vkDestroyPipelineLayout)
        LOAD(vkCreateComputePipelines) LOAD(vkDestroyPipeline) LOAD(vkCreateDescriptorPool)
        LOAD(vkDestroyDescriptorPool) LOAD(vkAllocateDescriptorSets) LOAD(vkUpdateDescriptorSets)
        LOAD(vkCreateCommandPool) LOAD(vkDestroyCommandPool) LOAD(vkAllocateCommandBuffers)
        LOAD(vkResetCommandBuffer) LOAD(vkBeginCommandBuffer) LOAD(vkEndCommandBuffer)
        LOAD(vkCmdBindPipeline) LOAD(vkCmdBindDescriptorSets) LOAD(vkCmdPushConstants)
        LOAD(vkCmdDispatch) LOAD(vkCreateFence) LOAD(vkDestroyFence) LOAD(vkResetFences)
        LOAD(vkWaitForFences) LOAD(vkQueueSubmit) LOAD(vkQueueWaitIdle)
#undef LOAD
    }
    ~API() { if (so) dlclose(so); }
    API(const API&) = delete;
};

inline void ok(VkResult r, const char* w) {
    if (r != 0) throw std::runtime_error(std::string(w) + ": Vulkan error " + std::to_string(r));
}

struct Buf final : Buffer {
    std::shared_ptr<API> api;
    VkDevice dev;
    VkBuffer buf = 0;
    VkDeviceMemory mem = 0;
    void* mapped = nullptr;
    Buf(const void* o, size n, size bytes, std::shared_ptr<API> a, VkDevice d,
        VkBuffer b, VkDeviceMemory m, void* mp)
        : Buffer(o, n, bytes), api(std::move(a)), dev(d), buf(b), mem(m), mapped(mp) {}
    ~Buf() override {
        if (mapped) api->vkUnmapMemory(dev, mem);
        if (buf) api->vkDestroyBuffer(dev, buf, nullptr);
        if (mem) api->vkFreeMemory(dev, mem, nullptr);
    }
};

} // namespace vk

class VulkanDevice final : public Device {
    std::shared_ptr<vk::API> api_ = std::make_shared<vk::API>();
    vk::VkInstance inst_ = nullptr;
    vk::VkPhysicalDevice pdev_ = nullptr;
    vk::VkDevice dev_ = nullptr;
    vk::VkQueue queue_ = nullptr;
    uint32_t qfam_ = 0;
    vk::VkPhysicalDeviceMemoryProperties mem_props_{};
    vk::VkDescriptorSetLayout dsl_ = 0;
    vk::VkPipelineLayout pl_add_ = 0, pl_mm_ = 0;
    vk::VkShaderModule sm_add_ = 0, sm_mm_ = 0;
    vk::VkPipeline pipe_add_ = 0, pipe_mm_ = 0;
    vk::VkDescriptorPool dpool_ = 0;
    vk::VkDescriptorSet dset_ = 0;
    vk::VkCommandPool cpool_ = 0;
    vk::VkCommandBuffer cb_ = nullptr;
    vk::VkFence fence_ = 0;
    DeviceCaps caps_{};
    double last_compile_ms_ = 0.0;
    mutable double last_kernel_ms_ = 0.0;
    mutable double last_h2d_ms_ = 0.0;
    mutable double last_d2h_ms_ = 0.0;
    bool zero_copy_unified_ = false;

    uint32_t find_mem_type(uint32_t bits, uint32_t req_flags, uint32_t pref_flags, bool& got_pref) const {
        got_pref = false;
        // First try preferred (e.g. DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT for iGPU zero-copy!)
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                (mem_props_.memoryTypes[i].propertyFlags & (req_flags | pref_flags)) == (req_flags | pref_flags)) {
                got_pref = true;
                return i;
            }
        }
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                (mem_props_.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
                return i;
            }
        }
        throw std::runtime_error("No suitable Vulkan HOST_VISIBLE memory type found");
    }

    void dispatch_3buf(vk::VkPipeline pipe, vk::VkPipelineLayout layout,
                       const Buffer& a, const Buffer& b, Buffer& c,
                       const void* pc, uint32_t pc_size,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
        const auto& ba = static_cast<const vk::Buf&>(a);
        const auto& bb = static_cast<const vk::Buf&>(b);
        const auto& bc = static_cast<const vk::Buf&>(c);
        vk::VkDescriptorBufferInfo bi[3] = {
            {ba.buf, 0, ba.bytes}, {bb.buf, 0, bb.bytes}, {bc.buf, 0, bc.bytes}
        };
        vk::VkWriteDescriptorSet ws[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            ws[i].sType = 35; ws[i].dstSet = dset_; ws[i].dstBinding = i;
            ws[i].descriptorCount = 1; ws[i].descriptorType = 7; ws[i].pBufferInfo = &bi[i];
        }
        api_->vkUpdateDescriptorSets(dev_, 3, ws, 0, nullptr);
        vk::ok(api_->vkResetCommandBuffer(cb_, 0), "vkResetCommandBuffer");
        vk::VkCommandBufferBeginInfo begin{};
        vk::ok(api_->vkBeginCommandBuffer(cb_, &begin), "vkBeginCommandBuffer");
        api_->vkCmdBindPipeline(cb_, 1 /* COMPUTE */, pipe);
        api_->vkCmdBindDescriptorSets(cb_, 1, layout, 0, 1, &dset_, 0, nullptr);
        api_->vkCmdPushConstants(cb_, layout, 0x20 /* COMPUTE */, 0, pc_size, pc);
        api_->vkCmdDispatch(cb_, gx, gy, gz);
        vk::ok(api_->vkEndCommandBuffer(cb_), "vkEndCommandBuffer");

        auto t0 = std::chrono::steady_clock::now();
        vk::ok(api_->vkResetFences(dev_, 1, &fence_), "vkResetFences");
        vk::VkSubmitInfo si{};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb_;
        vk::ok(api_->vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
        vk::ok(api_->vkWaitForFences(dev_, 1, &fence_, 1, UINT64_MAX), "vkWaitForFences");
        last_kernel_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    void cleanup() {
        if (dev_) api_->vkQueueWaitIdle(queue_);
        if (fence_) api_->vkDestroyFence(dev_, fence_, nullptr);
        if (cpool_) api_->vkDestroyCommandPool(dev_, cpool_, nullptr);
        if (dpool_) api_->vkDestroyDescriptorPool(dev_, dpool_, nullptr);
        if (pipe_mm_) api_->vkDestroyPipeline(dev_, pipe_mm_, nullptr);
        if (pipe_add_) api_->vkDestroyPipeline(dev_, pipe_add_, nullptr);
        if (sm_mm_) api_->vkDestroyShaderModule(dev_, sm_mm_, nullptr);
        if (sm_add_) api_->vkDestroyShaderModule(dev_, sm_add_, nullptr);
        if (pl_mm_) api_->vkDestroyPipelineLayout(dev_, pl_mm_, nullptr);
        if (pl_add_) api_->vkDestroyPipelineLayout(dev_, pl_add_, nullptr);
        if (dsl_) api_->vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
        if (dev_) api_->vkDestroyDevice(dev_, nullptr);
        if (inst_) api_->vkDestroyInstance(inst_, nullptr);
    }

public:
    explicit VulkanDevice(unsigned index) {
        try {
            auto t0 = std::chrono::steady_clock::now();
            vk::VkApplicationInfo app{};
            vk::VkInstanceCreateInfo ici{};
            ici.pApplicationInfo = &app;
            vk::ok(api_->vkCreateInstance(&ici, nullptr, &inst_), "vkCreateInstance");

            uint32_t cnt = 0;
            vk::ok(api_->vkEnumeratePhysicalDevices(inst_, &cnt, nullptr), "vkEnumeratePhysicalDevices");
            if (!cnt || index >= cnt) throw std::runtime_error("Requested Vulkan device index not found");
            std::vector<vk::VkPhysicalDevice> pdevs(cnt);
            vk::ok(api_->vkEnumeratePhysicalDevices(inst_, &cnt, pdevs.data()), "vkEnumeratePhysicalDevices");
            pdev_ = pdevs[index];

            uint8_t props_raw[1024] = {};
            api_->vkGetPhysicalDeviceProperties(pdev_, props_raw);
            uint32_t vendor_id = 0, dev_type = 0;
            std::memcpy(&vendor_id, props_raw + 8, 4);
            std::memcpy(&dev_type, props_raw + 16, 4);
            char nm[256] = {};
            std::memcpy(nm, props_raw + 20, 255);

            caps_.name = nm;
            caps_.backend = "vulkan-spirv";
            caps_.vendor = (vendor_id == 0x1002) ? "AMD" : (vendor_id == 0x10de) ? "NVIDIA" : "Other";
            caps_.driver_info = (dev_type == 1) ? "Integrated GPU (Vulkan)" :
                                (dev_type == 2) ? "Discrete GPU (Vulkan)" : "CPU/Other (Vulkan)";
            caps_.is_gpu = (dev_type == 1 || dev_type == 2);
            caps_.max_workgroup = 256;
            caps_.warp_size = (vendor_id == 0x1002) ? 64 : 32;

            api_->vkGetPhysicalDeviceMemoryProperties(pdev_, &mem_props_);
            uint64_t best_local = 0;
            for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h) {
                if (mem_props_.memoryHeaps[h].flags & 1u) {
                    if (mem_props_.memoryHeaps[h].size > best_local) best_local = mem_props_.memoryHeaps[h].size;
                }
            }
            caps_.global_mem_bytes = best_local;

            // Find compute queue family
            uint32_t qc = 0;
            api_->vkGetPhysicalDeviceQueueFamilyProperties(pdev_, &qc, nullptr);
            std::vector<uint32_t> qprops(qc * 6, 0);
            api_->vkGetPhysicalDeviceQueueFamilyProperties(pdev_, &qc, qprops.data());
            bool found_q = false;
            for (uint32_t i = 0; i < qc; ++i) {
                if (qprops[i * 6] & 0x2u /* VK_QUEUE_COMPUTE_BIT */) {
                    qfam_ = i; found_q = true;
                    // Prefer dedicated compute queue if non-graphics
                    if (!(qprops[i * 6] & 0x1u)) break;
                }
            }
            if (!found_q) throw std::runtime_error("No Vulkan compute queue family found");

            float prio = 1.0f;
            vk::VkDeviceQueueCreateInfo qci{};
            qci.queueFamilyIndex = qfam_; qci.queueCount = 1; qci.pQueuePriorities = &prio;
            vk::VkDeviceCreateInfo dci{};
            dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
            vk::ok(api_->vkCreateDevice(pdev_, &dci, nullptr, &dev_), "vkCreateDevice");
            api_->vkGetDeviceQueue(dev_, qfam_, 0, &queue_);

            // Descriptor set layout (3 SSBO bindings)
            vk::VkDescriptorSetLayoutBinding bindings[3]{};
            for (uint32_t i = 0; i < 3; ++i) {
                bindings[i] = {i, 7 /* STORAGE_BUFFER */, 1, 0x20 /* COMPUTE */, nullptr};
            }
            vk::VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.bindingCount = 3; dslci.pBindings = bindings;
            vk::ok(api_->vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &dsl_), "vkCreateDescriptorSetLayout");

            // Pipeline layouts (push constant 4B for vadd, 12B for matmul)
            vk::VkPushConstantRange pcr_add{0x20, 0, 4};
            vk::VkPipelineLayoutCreateInfo plci{};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl_;
            plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr_add;
            vk::ok(api_->vkCreatePipelineLayout(dev_, &plci, nullptr, &pl_add_), "pl_add");

            vk::VkPushConstantRange pcr_mm{0x20, 0, 12};
            plci.pPushConstantRanges = &pcr_mm;
            vk::ok(api_->vkCreatePipelineLayout(dev_, &plci, nullptr, &pl_mm_), "pl_mm");

            // Compile our pure C++ SPIR-V 1.0 modules
            auto spv_add = spirv::emit_vadd();
            vk::VkShaderModuleCreateInfo smci{};
            smci.codeSize = spv_add.size() * 4; smci.pCode = spv_add.data();
            vk::ok(api_->vkCreateShaderModule(dev_, &smci, nullptr, &sm_add_), "sm_add");

            auto spv_mm = spirv::emit_matmul();
            smci.codeSize = spv_mm.size() * 4; smci.pCode = spv_mm.data();
            vk::ok(api_->vkCreateShaderModule(dev_, &smci, nullptr, &sm_mm_), "sm_mm");

            vk::VkComputePipelineCreateInfo cpci{};
            cpci.stage.module = sm_add_; cpci.layout = pl_add_;
            vk::ok(api_->vkCreateComputePipelines(dev_, 0, 1, &cpci, nullptr, &pipe_add_), "pipe_add");
            cpci.stage.module = sm_mm_; cpci.layout = pl_mm_;
            vk::ok(api_->vkCreateComputePipelines(dev_, 0, 1, &cpci, nullptr, &pipe_mm_), "pipe_mm");

            vk::VkDescriptorPoolSize dps{7, 3};
            vk::VkDescriptorPoolCreateInfo dpci{};
            dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
            vk::ok(api_->vkCreateDescriptorPool(dev_, &dpci, nullptr, &dpool_), "dpool");

            vk::VkDescriptorSetAllocateInfo dsai{};
            dsai.descriptorPool = dpool_; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl_;
            vk::ok(api_->vkAllocateDescriptorSets(dev_, &dsai, &dset_), "dset");

            vk::VkCommandPoolCreateInfo cplci{};
            cplci.queueFamilyIndex = qfam_;
            vk::ok(api_->vkCreateCommandPool(dev_, &cplci, nullptr, &cpool_), "cpool");

            vk::VkCommandBufferAllocateInfo cbai{};
            cbai.commandPool = cpool_; cbai.commandBufferCount = 1;
            vk::ok(api_->vkAllocateCommandBuffers(dev_, &cbai, &cb_), "cb");

            vk::VkFenceCreateInfo fci{};
            vk::ok(api_->vkCreateFence(dev_, &fci, nullptr, &fence_), "fence");

            last_compile_ms_ = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~VulkanDevice() override { cleanup(); }

    std::string name() const override {
        return "Vulkan-SPIRV: " + caps_.name + (zero_copy_unified_ ? " [unified]" : "");
    }
    DeviceCaps caps() const override { return caps_; }
    double last_compile_ms() const override { return last_compile_ms_; }
    double last_kernel_ms() const override { return last_kernel_ms_; }
    double last_h2d_ms() const override { return last_h2d_ms_; }
    double last_d2h_ms() const override { return last_d2h_ms_; }
    void sync() override { vk::ok(api_->vkQueueWaitIdle(queue_), "vkQueueWaitIdle"); }

protected:
    BufferPtr allocate_bytes(size n, size bytes) override {
        vk::VkBufferCreateInfo bci{};
        bci.size = bytes;
        vk::VkBuffer buf = 0;
        vk::ok(api_->vkCreateBuffer(dev_, &bci, nullptr, &buf), "vkCreateBuffer");
        vk::VkMemoryRequirements req{};
        api_->vkGetBufferMemoryRequirements(dev_, buf, &req);
        bool got_pref = false;
        // Prefer DEVICE_LOCAL (0x1) + HOST_VISIBLE (0x2) + HOST_COHERENT (0x4)
        uint32_t mtype = find_mem_type(req.memoryTypeBits, 0x6u, 0x1u, got_pref);
        if (got_pref) zero_copy_unified_ = true;
        vk::VkMemoryAllocateInfo mai{};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mtype;
        vk::VkDeviceMemory mem = 0;
        vk::ok(api_->vkAllocateMemory(dev_, &mai, nullptr, &mem), "vkAllocateMemory");
        vk::ok(api_->vkBindBufferMemory(dev_, buf, mem, 0), "vkBindBufferMemory");
        void* mapped = nullptr;
        vk::ok(api_->vkMapMemory(dev_, mem, 0, bytes, 0, &mapped), "vkMapMemory");
        return std::make_unique<vk::Buf>(this, n, bytes, api_, dev_, buf, mem, mapped);
    }

    void write_bytes(Buffer& b, const void* p, size bytes) override {
        auto t0 = std::chrono::steady_clock::now();
        std::memcpy(static_cast<vk::Buf&>(b).mapped, p, bytes);
        last_h2d_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    void read_bytes(const Buffer& b, void* p, size bytes) override {
        auto t0 = std::chrono::steady_clock::now();
        std::memcpy(p, static_cast<const vk::Buf&>(b).mapped, bytes);
        last_d2h_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    void add_impl(const Buffer& a, const Buffer& b, Buffer& c, size n) override {
        uint32_t pc = uint32_t(n);
        uint32_t gx = uint32_t((n + 255) / 256);
        dispatch_3buf(pipe_add_, pl_add_, a, b, c, &pc, 4, gx, 1, 1);
    }
    void gemm_impl(const Buffer& a, const Buffer& b, Buffer& c,
                   size m, size n, size k) override {
        uint32_t pc[3] = {uint32_t(m), uint32_t(n), uint32_t(k)};
        uint32_t gx = uint32_t((n + 15) / 16);
        uint32_t gy = uint32_t((m + 15) / 16);
        dispatch_3buf(pipe_mm_, pl_mm_, a, b, c, pc, 12, gx, gy, 1);
    }
};

std::unique_ptr<Device> make_vulkan_device(unsigned index) {
    return std::make_unique<VulkanDevice>(index);
}

} // namespace ugpu
