// Renders one procedural cloud to cloud.ppm (left: single only, right: + neural MS).
#include <cstdio>
#include <vector>
#include "../include/unreal_cloud.hpp"
namespace uc = unreal::cloud;

struct V { float x, y, z; };
static V at(V o, V d, float t) { return {o.x+d.x*t, o.y+d.y*t, o.z+d.z*t}; }
static V norm(V v) { float l = std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z); return {v.x/l,v.y/l,v.z/l}; }

static float density(V p) {             // extinction per unit, y is up
    float r = std::sqrt(p.x*p.x + p.y*p.y*1.6f + p.z*p.z);
    float n = std::sin(5*p.x)*std::sin(6*p.y+1)*std::sin(5*p.z+2)
            + .5f*std::sin(11*p.x+3)*std::sin(12*p.y)*std::sin(11*p.z);
    return std::clamp((1.f - r + .22f*n) * 4.f, 0.f, 1.f) * 9.f;
}
static float tau(V p, V d, int steps = 16) {
    float s = 0, dt = 2.4f/steps;
    for (int i = 0; i < steps; ++i) s += density(at(p, d, (i+.5f)*dt));
    return s*dt;
}

int main() {
    const int W = 320, Hh = 240;
    const V sun = norm({-.6f, .35f, .5f});
    std::vector<unsigned char> img(W*2*Hh*3);
    for (int mode = 0; mode < 2; ++mode)
    for (int py = 0; py < Hh; ++py)
    for (int px = 0; px < W; ++px) {
        V o{0, 0, -3}, d = norm({(px-W/2.f)/Hh*1.1f, (Hh/2.f-py)/Hh*1.1f, 1});
        float c = d.x*sun.x + d.y*sun.y + d.z*sun.z;
        uc::Sample s;
        for (float t = 1.6f; t < 4.4f && s.transmittance > .01f; t += .05f) {
            V p = at(o, d, t);
            float rho = density(p);
            if (rho <= 0) continue;
            if (mode) uc::integrate(s, rho*.05f, tau(p, sun), tau(p, {0,1,0}),
                                    tau(p, {0,-1,0}), sun.y, d.y, c, 12.f);
            else {
                float T = std::exp(-rho*.05f);
                s.radiance += s.transmittance*(1-T)*.999f*uc::phase(c)
                              *std::exp(-tau(p, sun))*12.f;
                s.transmittance *= T;
            }
        }
        const float sky[3] = {.20f,.28f,.48f}, tint[3] = {1.f,.72f,.48f};
        for (int k = 0; k < 3; ++k) {
            float v = s.radiance*tint[k] + s.transmittance*sky[k];
            v = std::pow(v/(1+v), 1/2.2f);
            img[(py*W*2 + mode*W + px)*3 + k] = (unsigned char)(255*v);
        }
    }
    FILE* f = std::fopen("cloud.ppm", "wb");
    std::fprintf(f, "P6 %d %d 255\n", W*2, Hh);
    std::fwrite(img.data(), 1, img.size(), f);
    std::fclose(f);
}
