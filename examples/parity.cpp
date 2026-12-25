#include <cstdio>
#include "../include/unreal_cloud.hpp"
int main() {
    FILE* fp = std::fopen("weights/parity.txt", "r");
    if (!fp) return 2;
    float f[5], ref, worst = 0; int n = 0;
    while (std::fscanf(fp, "%f %f %f %f %f %f", f, f+1, f+2, f+3, f+4, &ref) == 6) {
        worst = std::max(worst, std::fabs(unreal::cloud::eval(f) - ref)); ++n;
    }
    std::fclose(fp);
    std::printf("parity: %d vectors, max abs diff %g\n", n, worst);
    return (n && worst < 1e-4f) ? 0 : 1;
}
