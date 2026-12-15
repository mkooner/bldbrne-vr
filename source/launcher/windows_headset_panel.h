// SPDX-FileCopyrightText: 2026 BB-VR contributors
// SPDX-License-Identifier: LicenseRef-GPTL-1.0
// Optional (BBVR_HEADSET_PANEL): the Windows launcher on a panel in the headset, as on Linux.
// linux/headset_panel.cpp does the headset side with Vulkan and OpenXR only; this file hands it the
// launcher's D3D11 picture and turns its pointer into ImGui mouse input. main.cpp calls it from a
// handful of places, each marked BBVR_HEADSET_PANEL.
#pragma once
#if BBVR_HEADSET_PANEL
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <utility>
#include <vector>
#include <d3d11.h>
#include <imgui.h>
#include <wrl/client.h>
#include "linux/headset_panel.h"

namespace WindowsHeadsetPanel {

inline Launcher::HeadsetPanel panel;
inline bool wanted{};  // the player's "Show in headset" box
inline bool trigger{}; // the panel's trigger, as last given to ImGui
inline Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
inline std::vector<uint8_t> pixels;

// The box is kept beside launcher.json, so the shared profile stays as it is.
inline std::filesystem::path Setting(const std::filesystem::path& data_root) {
    return data_root / "headset_panel.on";
}
inline void Load(const std::filesystem::path& data_root) {
    std::error_code ignored;
    wanted = std::filesystem::exists(Setting(data_root), ignored);
}
inline void Save(const std::filesystem::path& data_root) {
    std::error_code ignored;
    if (wanted) std::ofstream(Setting(data_root)) << "1\n";
    else std::filesystem::remove(Setting(data_root), ignored);
}

inline bool Active() { return !panel.Idle(); }

// Each frame: on while wanted and the headset is free (no game, headset check or Perf Scan).
inline void Follow(bool headset_free) {
    if (wanted && headset_free) {
        if (panel.Idle()) panel.Start(); // false while the last session closes: next frame
    } else if (!panel.Idle()) {
        panel.RequestStop();
    }
}

// Before anything else opens the headset: the panel's session is closed first. OpenXR runtimes
// give one session at a time; the game must not find the launcher holding it.
inline void Release() {
    if (panel.Idle()) return;
    panel.RequestStop();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!panel.Idle() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

// Before ImGui::NewFrame: the controller on the panel is the mouse; the desktop mouse still works.
inline void Pointer(ImGuiIO& io) {
    if (panel.Idle()) {
        io.MouseDrawCursor = false;
        if (std::exchange(trigger, false)) io.AddMouseButtonEvent(0, false);
        return;
    }
    const auto in = panel.Take();
    io.MouseDrawCursor = in.over; // drawn into the picture: the headset has no pointer of its own
    if (in.over) io.AddMousePosEvent(in.u * io.DisplaySize.x, in.v * io.DisplaySize.y);
    if (in.down != trigger && (in.over || !in.down)) {
        io.AddMouseButtonEvent(0, in.down);
        trigger = in.down;
    }
    if (in.scroll != 0 && in.over) io.AddMouseWheelEvent(0, in.scroll);
    if (in.back) { // B: as Escape, which closes the open popup
        io.AddKeyEvent(ImGuiKey_Escape, true);
        io.AddKeyEvent(ImGuiKey_Escape, false);
    }
}

// After ImGui_ImplDX11_RenderDrawData, before Present: the back buffer (R8G8B8A8, top row first,
// the format CreateGraphics picks) goes to the panel.
inline void Publish(ID3D11Device* device, ID3D11DeviceContext* context, IDXGISwapChain* swapchain) {
    if (panel.Idle()) return;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> buffer;
    if (FAILED(swapchain->GetBuffer(0, IID_PPV_ARGS(&buffer)))) return;
    D3D11_TEXTURE2D_DESC d{};
    buffer->GetDesc(&d);
    if (d.Format != DXGI_FORMAT_R8G8B8A8_UNORM) return;
    D3D11_TEXTURE2D_DESC have{};
    if (staging) staging->GetDesc(&have);
    if (!staging || have.Width != d.Width || have.Height != d.Height) {
        staging.Reset();
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = 0;
        if (FAILED(device->CreateTexture2D(&d, nullptr, &staging))) return;
    }
    context->CopyResource(staging.Get(), buffer.Get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) return;
    const size_t row = size_t(d.Width) * 4;
    pixels.resize(row * d.Height);
    for (UINT y = 0; y < d.Height; ++y)
        std::memcpy(&pixels[y * row], static_cast<const uint8_t*>(mapped.pData) + size_t(y) * mapped.RowPitch, row);
    context->Unmap(staging.Get(), 0);
    panel.Show(pixels.data(), int(d.Width), int(d.Height));
}

// The sidebar's box, with the panel's own words under it when it could not start.
inline void Checkbox(const std::filesystem::path& data_root, bool enabled) {
    ImGui::BeginDisabled(!enabled);
    if (ImGui::Checkbox("Show in headset", &wanted)) Save(data_root);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("Shows this launcher on a panel in your headset while no game runs. Point and pull the "
                          "trigger to click, use the stick to scroll, B to go back. Click the stick to bring "
                          "the panel in front of you.");
    if (const auto status = panel.Status(); wanted && !status.empty()) ImGui::TextWrapped("%s", status.c_str());
}

} // namespace WindowsHeadsetPanel
#endif
