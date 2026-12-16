// SPDX-FileCopyrightText: 2026 BB-VR contributors
// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 BB-VR contributors. Part of Bldbrne-VR (https://github.com/bldbrne-vr/bldbrne-vr).
// Licensed under the GNU Affero General Public License v3.0 or later (LICENSES/AGPL-3.0-or-later.txt).
// You may copy, modify and redistribute this file, in source or compiled form, ONLY under that licence:
// keep every copyright notice, credit Bldbrne-VR, and publish your complete source under the same
// licence. Any other use is copyright infringement and terminates your rights under it (AGPL-3.0 s. 8).

#include "video_core/renderer_vulkan/vr_black_probe.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#include <fmt/format.h>
#include <vk_mem_alloc.h>

#include "common/path_util.h"
#include "core/vr/vr_session.h"

namespace Vulkan::VrBlackProbe {
namespace {

constexpr u32 Points = 16;             // 8 top, 8 bottom
constexpr u32 TexelStride = 8;         // bytes per texel slot (formats of 4 or 8 bytes)
constexpr u32 SlotBytes = Points * TexelStride;
constexpr u32 Slots = 1024;
constexpr u8 Sentinel = 0xA5;          // what the CPU leaves; the GPU's copy replaces it
constexpr s64 CheckAfterNs = 300'000'000;
constexpr u32 MaxEventLines = 2000;

struct Slot {
    bool pending{};
    Stage stage{};
    u32 layer{};
    vk::Format format{};
    vk::Extent2D extent{};
    u32 drop{};
    u64 tag{};
    s64 recorded_ns{};
};

struct Counts {
    u64 checked{}, bottom_black{}, all_black{}, unfinished{}, unknown_format{};
};

std::mutex mutex;
vk::Device dev{};
VmaAllocator vma{};
VkBuffer buffer{};
VmaAllocation allocation{};
u8* mapped{};
std::array<Slot, Slots> slots{};
u32 next{};
std::array<Counts, 4> counts{};
s64 last_summary_ns{};
u32 event_lines{};
bool failed{};

s64 Now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void WriteLine(const std::string& text) {
    try {
        const auto dir = Common::FS::GetUserPath(Common::FS::PathType::LogDir);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        static bool fresh = true;
        const auto path = dir / "black-probe.txt";
        FILE* file = std::fopen(path.c_str(), fresh ? "wb" : "ab");
        fresh = false;
        if (file) {
            const std::string line = fmt::format("{:.3f} {}\n", double(Now()) * 1e-9, text);
            std::fwrite(line.data(), 1, line.size(), file);
            std::fclose(file);
        }
    } catch (...) {
    }
}

// Bytes per texel, 0 when the black test does not know the format.
u32 TexelBytes(vk::Format f) {
    switch (f) {
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eA2B10G10R10UnormPack32:
    case vk::Format::eA2R10G10B10UnormPack32:
    case vk::Format::eB10G11R11UfloatPack32:
        return 4;
    case vk::Format::eR16G16B16A16Sfloat:
    case vk::Format::eR16G16B16A16Unorm:
        return 8;
    default:
        return 0;
    }
}

// Very dark, not only exact zero (the DLSS-off black half measured 2-3 of 255 at the headset):
// each colour channel at most 8 of 255 (or 0.03).
bool IsBlack(vk::Format f, const u8* t) {
    switch (f) {
    case vk::Format::eA2B10G10R10UnormPack32:
    case vk::Format::eA2R10G10B10UnormPack32: {
        u32 v;
        std::memcpy(&v, t, 4);
        return (v & 0x3FFu) <= 32 && ((v >> 10) & 0x3FFu) <= 32 && ((v >> 20) & 0x3FFu) <= 32;
    }
    case vk::Format::eB10G11R11UfloatPack32: {
        u32 v;
        std::memcpy(&v, t, 4);
        return ((v >> 6) & 0x1Fu) <= 10 && ((v >> 17) & 0x1Fu) <= 10 && ((v >> 27) & 0x1Fu) <= 10;
    }
    case vk::Format::eR16G16B16A16Sfloat: {
        for (u32 c = 0; c < 3; ++c) {
            u16 h;
            std::memcpy(&h, t + 2 * c, 2);
            if ((h & 0x7FFFu) > 0x27AEu) // 0.03 in half precision
                return false;
        }
        return true;
    }
    case vk::Format::eR16G16B16A16Unorm: {
        for (u32 c = 0; c < 3; ++c) {
            u16 v;
            std::memcpy(&v, t + 2 * c, 2);
            if (v > 2048)
                return false;
        }
        return true;
    }
    default: // four 8-bit channels, colour in the first three bytes (RGBA or BGRA)
        return t[0] <= 8 && t[1] <= 8 && t[2] <= 8;
    }
}

const char* StageName(Stage s) {
    switch (s) {
    case Stage::CaptureSource:
        return "1-capture-source";
    case Stage::SceneCopy:
        return "2-scene-copy";
    default:
        return "3-headset-eye";
    }
}

bool Init(vk::Device device, VmaAllocator allocator) {
    if (mapped)
        return true;
    if (failed)
        return false;
    const VkBufferCreateInfo ci{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                .size = VkDeviceSize(Slots) * SlotBytes,
                                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    const VmaAllocationCreateInfo ai{
        .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(allocator, &ci, &ai, &buffer, &allocation, &info) != VK_SUCCESS ||
        !info.pMappedData) {
        failed = true;
        WriteLine("probe: could not allocate its buffer; off");
        return false;
    }
    dev = device;
    vma = allocator;
    mapped = static_cast<u8*>(info.pMappedData);
    std::memset(mapped, Sentinel, size_t(Slots) * SlotBytes);
    WriteLine("probe: on (16 texels per image: 8 in the top half, 8 in the bottom half)");
    // Self-test: one planted entry, its top half grey and its bottom half black, which the first
    // Collect must report (tag 4242, "self-test") - the file then shows the check itself works.
    {
        const u32 index = Slots - 1;
        u8* base = mapped + size_t(index) * SlotBytes;
        for (u32 p = 0; p < Points; ++p) {
            const u8 v = p < Points / 2 ? 0x80 : 0x00;
            const u8 texel[TexelStride] = {v, v, v, 0xFF, 0, 0, 0, 0};
            std::memcpy(base + p * TexelStride, texel, TexelStride);
        }
        slots[index] = {true, Stage::HeadsetEye, 0, vk::Format::eR8G8B8A8Unorm, {64, 64}, 0, 4242, 0};
        next = 0;
    }
    return true;
}

} // namespace

bool Enabled() {
    static const bool env = [] {
        const char* v = std::getenv("VR_BLACK_PROBE");
        return v && v[0] == '1';
    }();
    return env || VR::GetSettings().black_probe;
}

void Sample(vk::Device device, VmaAllocator allocator, vk::CommandBuffer cmd, vk::Image image,
            vk::ImageLayout layout, vk::Format format, vk::Extent2D extent, u32 layers, Stage stage,
            u32 drop, u64 tag) {
    if (!Enabled() || !cmd || !image || extent.width < 8 || extent.height < 8)
        return;
    std::scoped_lock lock{mutex};
    if (!Init(device, allocator))
        return;
    const u32 bytes = TexelBytes(format);
    if (bytes == 0) {
        ++counts[u32(stage)].unknown_format;
        return;
    }
    for (u32 layer = 0; layer < std::max(layers, 1u); ++layer) {
        const u32 index = next++ % Slots;
        Slot& slot = slots[index];
        if (slot.pending)
            ++counts[u32(slot.stage)].unfinished; // never checked: the ring went round first
        u8* base = mapped + size_t(index) * SlotBytes;
        std::memset(base, Sentinel, SlotBytes);
        std::array<vk::BufferImageCopy, Points> regions{};
        for (u32 p = 0; p < Points; ++p) {
            const bool bottom = p >= Points / 2;
            const u32 q = p % (Points / 2);
            const float fx = (float(q % 4) * 2.0f + 1.0f) / 8.0f;               // 1/8 .. 7/8
            const float fy = (bottom ? 0.65f : 0.15f) + (q / 4 ? 0.2f : 0.0f); // two rows each
            regions[p] = vk::BufferImageCopy{
                .bufferOffset = vk::DeviceSize(index) * SlotBytes + vk::DeviceSize(p) * TexelStride,
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, layer, 1},
                .imageOffset = {s32(fx * float(extent.width)), s32(fy * float(extent.height)), 0},
                .imageExtent = {1, 1, 1},
            };
        }
        cmd.copyImageToBuffer(image, layout, vk::Buffer{buffer}, regions);
        slot = {true, stage, layer, format, extent, drop, tag, Now()};
    }
    const vk::MemoryBarrier2 to_host{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                     .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                     .dstAccessMask = vk::AccessFlagBits2::eHostRead};
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &to_host});
}

void Collect() {
    if (!Enabled())
        return;
    std::scoped_lock lock{mutex};
    if (!mapped)
        return;
    const s64 now = Now();
    for (u32 i = 0; i < Slots; ++i) {
        Slot& slot = slots[i];
        if (!slot.pending || now - slot.recorded_ns < CheckAfterNs)
            continue;
        slot.pending = false;
        const u8* base = mapped + size_t(i) * SlotBytes;
        const u32 bytes = TexelBytes(slot.format);
        auto& c = counts[u32(slot.stage)];
        bool written = true;
        u32 black_top = 0, black_bottom = 0;
        for (u32 p = 0; p < Points; ++p) {
            const u8* t = base + p * TexelStride;
            bool sentinel = true;
            for (u32 b = 0; b < bytes; ++b)
                sentinel &= t[b] == Sentinel;
            if (sentinel) {
                written = false;
                break;
            }
            (p < Points / 2 ? black_top : black_bottom) += IsBlack(slot.format, t) ? 1 : 0;
        }
        if (!written) {
            ++c.unfinished;
            continue;
        }
        ++c.checked;
        if (black_bottom == Points / 2 && black_top == Points / 2) {
            ++c.all_black;
        } else if (black_bottom == Points / 2) {
            ++c.bottom_black;
            if (event_lines++ < MaxEventLines)
                WriteLine(fmt::format(
                    "BOTTOM BLACK stage {} layer/eye {} {}x{} {} drop {}% tag {} (top black {}/8){}",
                    StageName(slot.stage), slot.layer, slot.extent.width, slot.extent.height,
                    vk::to_string(slot.format), slot.drop, slot.tag, black_top,
                    slot.tag == 4242 && slot.recorded_ns == 0 ? " - self-test: detection works" : ""));
            if (slot.tag == 4242 && slot.recorded_ns == 0) {
                --c.bottom_black; // not a real image
                --c.checked;
            }
        }
    }
    if (last_summary_ns == 0)
        last_summary_ns = now;
    if (now - last_summary_ns >= 10'000'000'000) {
        last_summary_ns = now;
        std::string text = "summary (since start):";
        for (Stage s : {Stage::CaptureSource, Stage::SceneCopy, Stage::HeadsetEye}) {
            const auto& c = counts[u32(s)];
            text += fmt::format(" | {}: checked {} bottom-black {} all-black {} unfinished {} "
                                "unknown-format {}",
                                StageName(s), c.checked, c.bottom_black, c.all_black, c.unfinished,
                                c.unknown_format);
        }
        WriteLine(text);
    }
}

} // namespace Vulkan::VrBlackProbe
