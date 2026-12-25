# Neural cloud multiple scattering (Unrealistic Engine drop-in)

    python3 train.py                                  # needs NumPy only
    g++ -std=c++17 -O3 examples/parity.cpp -o parity && ./parity
    g++ -std=c++17 -O3 examples/render.cpp -o render && ./render   # cloud.ppm

- include/: header-only C++17 inference and ray-march step
- shaders/cloud_ms.glsl: same network for GPU (not compiled or tested yet)
- MLP 5-16-16-1, 385 parameters, replaces scattering orders >= 2

## Measured (default settings, seed 7, 80 epochs)
Against a 4096-path reference: median relative error 7.9%, p95 49%.
The reference is itself Monte Carlo, so it has some noise.

## Limits
- Trained on uniform flat slabs. Lumpy cumulus, especially silhouettes, is an approximation.
- Still needs optical depth toward the sun, above and below. Cache these in a
  low-resolution volume; the demo brute-forces them.
- No ground bounce or sky ambient. Phase function and albedo are fixed at training.
- Path length is capped at 128 scattering events.
