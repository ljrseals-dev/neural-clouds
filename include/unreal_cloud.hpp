#pragma once
// Header-only C++17 neural multiple scattering for a CPU ray marcher.
#include <algorithm>
#include <cmath>
#include "cloud_weights.hpp"

namespace unreal::cloud {

// Raw network: features exactly as in train.py.
inline float eval(const float (&f)[5]) {
    float x[5], a[w::H], b[w::H];
    for (int i = 0; i < 5; ++i) x[i] = (f[i] - w::XM[i]) / w::XS[i];
    auto act = [](float v) { return v / (1.f + std::fabs(v)); };
    for (int j = 0; j < w::H; ++j) {
        float s = w::B0[j];
        for (int i = 0; i < 5; ++i) s += w::W0[j*5+i] * x[i];
        a[j] = act(s);
    }
    for (int j = 0; j < w::H; ++j) {
        float s = w::B1[j];
        for (int i = 0; i < w::H; ++i) s += w::W1[j*w::H+i] * a[i];
        b[j] = act(s);
    }
    float o = w::B2[0];
    for (int i = 0; i < w::H; ++i) o += w::W2[i] * b[i];
    return std::max(std::exp(o * w::TS + w::TM) - 1e-4f, 0.f);
}

inline float multipleScatter(float above, float below, float muSun,
                             float viewUp, float cosViewSun) {
    // clamp to the trained range
    above = std::clamp(above, 0.f, 64.f);
    below = std::clamp(below, 0.f, 64.f - above);
    const float f[5] = {std::log1p(above), std::log1p(below),
                        std::clamp(muSun, .05f, 1.f), viewUp, cosViewSun};
    return eval(f);
}

inline float phase(float c) {
    auto hg = [c](float g) {
        float d = 1.f + g*g - 2.f*g*c;
        return (1.f - g*g) / (12.5663706f * d * std::sqrt(d));
    };
    return .85f * hg(.8f) + .15f * hg(-.2f);
}

struct Sample { float radiance = 0.f, transmittance = 1.f; };

// One view-ray step. sunTau = optical depth toward the sun (your sun march).
inline void integrate(Sample& acc, float stepTau, float sunTau, float above,
                      float below, float muSun, float viewUp, float cosVS,
                      float sunIrradiance) {
    float T = std::exp(-stepTau);
    float src = .999f * phase(cosVS) * std::exp(-sunTau)
              + multipleScatter(above, below, muSun, viewUp, cosVS);
    acc.radiance += acc.transmittance * (1.f - T) * src * sunIrradiance;
    acc.transmittance *= T;
}

} // namespace unreal::cloud
