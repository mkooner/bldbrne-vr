// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from mkooner's controller recovery in bldbrne-vr/bldbrne-vr#51.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace Linux {
// Monado can keep integrating a grip after optical tracking drops. Only bridge a short
// continuous stretch of valid poses. Never extrapolate a position or reuse an old velocity.
class HeldHand {
public:
    using Vector = std::array<float, 3>;
    // The PS VR2 controllers' position goes on from their motion sensors while the cameras do not see
    // them; a hard swing is easily longer unseen than 350 ms (5 of 15 test swings landed; 15 at 1 s).
    static constexpr std::int64_t MaxHoldNs = 1'000'000'000;
    static constexpr float MaxSpeed = 12.0f;

    bool Estimate(std::int64_t time, Vector position, bool pose_valid, bool tracked,
                  bool velocity_valid, Vector& velocity) {
        if (!pose_valid || time <= 0 || !std::isfinite(position[0]) ||
            !std::isfinite(position[1]) || !std::isfinite(position[2])) {
            Reset();
            return false;
        }
        // Queries for an earlier predicted display time must not rewind the history.
        if (time < last) return false;
        // Asked again for the same time: the same answer.
        if (time == last && estimated) {
            velocity = estimate;
            return true;
        }
        // Native samples always win, including the first frame after reacquisition.
        if (tracked && velocity_valid) {
            previous = position;
            last = seen = time;
            estimated = false;
            return false;
        }
        if (!seen || time == last) return false;
        const auto elapsed = time - last;
        if (time - seen > MaxHoldNs || elapsed > 50'000'000) {
            Reset();
            return false;
        }
        if (elapsed < 2'000'000) return false;
        const float scale = 1.0e9f / static_cast<float>(elapsed);
        Vector v{};
        float speed_sq = 0;
        for (int i = 0; i < 3; ++i) {
            v[i] = (position[i] - previous[i]) * scale;
            speed_sq += v[i] * v[i];
        }
        if (!(speed_sq <= MaxSpeed * MaxSpeed)) {
            Reset();
            return false;
        }
        previous = position;
        last = time;
        velocity = estimate = v;
        estimated = true;
        return true;
    }

    void Reset() {
        last = seen = 0;
        estimated = false;
    }

private:
    Vector previous{}, estimate{};
    bool estimated{};
    std::int64_t last{}, seen{};
};
} // namespace Linux
