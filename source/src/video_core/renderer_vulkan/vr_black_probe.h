// SPDX-FileCopyrightText: 2026 BB-VR contributors
// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 BB-VR contributors. Part of Bldbrne-VR (https://github.com/bldbrne-vr/bldbrne-vr).
// Licensed under the GNU Affero General Public License v3.0 or later (LICENSES/AGPL-3.0-or-later.txt).
// You may copy, modify and redistribute this file, in source or compiled form, ONLY under that licence:
// keep every copyright notice, credit Bldbrne-VR, and publish your complete source under the same
// licence. Any other use is copyright infringement and terminates your rights under it (AGPL-3.0 s. 8).

#pragma once

#include "video_core/renderer_vulkan/vk_common.h"

#include "common/types.h"

VK_DEFINE_HANDLE(VmaAllocator)

// A diagnostic (vr.ini black_probe=1 or VR_BLACK_PROBE=1; off by default, nothing recorded then):
// where a headset image's bottom half first turns black. Each probed image gives 16 single texels,
// 8 spread over its top half and 8 over its bottom half, copied into a small host-visible ring and
// checked about 300 ms later on the CPU. log/black-probe.txt (written with or without logs) gets one
// line per image whose bottom half is very dark (each channel at most 8 of 255) while its top half is not, and every 10 s how
// many images each stage checked. Stages, in the order a frame passes them:
//   1 CaptureSource: the game's composite target X when the UI layer copies it (VrUiLayer::CaptureScene)
//   2 SceneCopy:     that copy (the scene the eyes are made from)
//   3 HeadsetEye:    each eye's finished image, just before it is copied into the headset's image
namespace Vulkan::VrBlackProbe {

enum class Stage : u8 { CaptureSource = 1, SceneCopy = 2, HeadsetEye = 3 };

bool Enabled();

// `image` in `layout` (eTransferSrcOptimal or eGeneral), its writes already made visible to
// transfer reads. One probe per array layer in [0, layers).
void Sample(vk::Device device, VmaAllocator allocator, vk::CommandBuffer cmd, vk::Image image,
            vk::ImageLayout layout, vk::Format format, vk::Extent2D extent, u32 layers, Stage stage,
            u32 drop, u64 tag);

// Any thread, once a frame: checks the probes old enough to be done and writes the file.
void Collect();

} // namespace Vulkan::VrBlackProbe
