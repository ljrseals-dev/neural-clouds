#!/usr/bin/env python3
"""Train a tiny MLP that predicts cloud multiple scattering (orders >= 2).

Ground truth: Monte Carlo path tracing of a homogeneous plane-parallel slab,
sun irradiance = 1. NumPy only.

Features: log(1+z), log(1+H-z), mu_sun, view_up, cos(view, sun)
  z / H   vertical optical depth above the point / of the whole column
  view    direction of the camera ray (camera -> scene)
Target:  J_ms, the multiple-scattering source term (albedo included).
"""
import argparse, time
import numpy as np

ALBEDO, G1, G2, BLEND = 0.999, 0.8, -0.2, 0.85
EPS = 1e-4

def hg(c, g):
    return (1 - g*g) / (4*np.pi * np.power(1 + g*g - 2*g*c, 1.5))

def phase(c):
    return BLEND*hg(c, G1) + (1-BLEND)*hg(c, G2)

def sample_phase(d, rng):
    n = len(d)
    g = np.where(rng.random(n) < BLEND, G1, G2)
    s = (1 - g*g) / (1 - g + 2*g*rng.random(n))
    c = np.clip((1 + g*g - s*s) / (2*g), -1, 1)
    st = np.sqrt(1 - c*c)
    phi = 2*np.pi*rng.random(n)
    helper = np.where(np.abs(d[:, 2:3]) < 0.99, [0, 0, 1.0], [1.0, 0, 0])
    a = np.cross(helper, d)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    return d*c[:, None] + (a*np.cos(phi)[:, None] + b*np.sin(phi)[:, None])*st[:, None]

def path_trace(z0, H, d0, sun, paths, max_order, rng):
    """z is optical depth below the slab top; direction component 2 is 'up'."""
    n = len(z0)
    idx = np.repeat(np.arange(n), paths)
    z, h, d, s = z0[idx].copy(), H[idx], d0[idx].copy(), sun[idx]
    w = np.full(len(idx), ALBEDO)
    out = np.zeros(n)
    for order in range(max_order):
        d = sample_phase(d, rng)
        z = z - (-np.log(1 - rng.random(len(z))))*d[:, 2]
        keep = (z > 0) & (z < h)
        if order >= 8:                      # unbiased Russian roulette
            keep &= rng.random(len(z)) < 0.9
            w = w / 0.9
        idx, z, h, d, s, w = (x[keep] for x in (idx, z, h, d, s, w))
        if not len(idx):
            break
        w = w*ALBEDO
        c = np.einsum('ij,ij->i', d, s)
        out += np.bincount(idx, w*phase(c)*np.exp(-z/s[:, 2]), minlength=n)
    return out / paths

def make_dataset(n, paths, max_order, seed, chunk=200_000):
    rng = np.random.default_rng(seed)
    H = np.expm1(rng.uniform(np.log1p(0.25), np.log1p(64), n))
    z = np.expm1(rng.random(n)*np.log1p(H))          # denser near the lit top
    mu = rng.uniform(0.05, 1.0, n)
    az = rng.uniform(0, 2*np.pi, n)
    st = np.sqrt(1 - mu*mu)
    sun = np.stack([st*np.cos(az), st*np.sin(az), mu], 1)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    y = np.zeros(n)
    step, t = max(1, chunk//paths), time.time()
    for i in range(0, n, step):
        j = slice(i, i+step)
        y[j] = path_trace(z[j], H[j], d[j], sun[j], paths, max_order, rng)
        if (i//step) % 20 == 0:
            print(f"  traced {i}/{n}  {time.time()-t:.0f}s", flush=True)
    X = np.stack([np.log1p(z), np.log1p(H-z), mu, d[:, 2],
                  np.einsum('ij,ij->i', d, sun)], 1)
    return X.astype(np.float32), y.astype(np.float32)

def forward(P, x):
    acts = [x]
    for i in range(0, len(P)-2, 2):
        a = acts[-1] @ P[i] + P[i+1]
        acts.append(a / (1 + np.abs(a)))          # softsign: cheap in shaders
    return acts[-1] @ P[-2] + P[-1], acts

def train(X, y, hidden, epochs, seed):
    rng = np.random.default_rng(seed)
    t = np.log(y + EPS)
    nv = len(X)//10
    xm, xs = X[nv:].mean(0), X[nv:].std(0) + 1e-6
    tm, ts = t[nv:].mean(), t[nv:].std() + 1e-6
    Xn, tn = (X-xm)/xs, ((t-tm)/ts)[:, None]
    sizes = [5, hidden, hidden, 1]
    P = []
    for a, b in zip(sizes, sizes[1:]):
        P += [(rng.normal(0, 1/np.sqrt(a), (a, b))).astype(np.float32),
              np.zeros(b, np.float32)]
    M, V = [0*p for p in P], [0*p for p in P]
    step, B, best, bestP = 0, 512, 1e9, None
    total = epochs*((len(X)-nv)//B)
    for ep in range(epochs):
        order = rng.permutation(np.arange(nv, len(X)))
        for k in range((len(X)-nv)//B):
            i = order[k*B:(k+1)*B]
            out, acts = forward(P, Xn[i])
            g = 2*(out - tn[i])/B
            G = [None]*len(P)
            for L in range(len(P)//2 - 1, -1, -1):
                G[2*L], G[2*L+1] = acts[L].T @ g, g.sum(0)
                if L:
                    g = (g @ P[2*L].T) * (1 - np.abs(acts[L]))**2
            step += 1
            lr = 1e-4 + 0.5*(1e-2 - 1e-4)*(1 + np.cos(np.pi*step/total))
            for q in range(len(P)):
                M[q] = 0.9*M[q] + 0.1*G[q]
                V[q] = 0.999*V[q] + 0.001*G[q]**2
                P[q] -= lr*(M[q]/(1-0.9**step)) / (np.sqrt(V[q]/(1-0.999**step)) + 1e-8)
        val = float(np.mean((forward(P, Xn[:nv])[0] - tn[:nv])**2))
        if val < best:
            best, bestP = val, [p.copy() for p in P]
        if ep % 10 == 0 or ep == epochs-1:
            print(f"  epoch {ep:4d}  val mse {val:.4f}", flush=True)
    pred = np.maximum(np.exp(forward(bestP, Xn[:nv])[0][:, 0]*ts + tm) - EPS, 0)
    err = np.abs(pred - y[:nv]) / (y[:nv] + 1e-3)
    print(f"error vs. noisy held-out labels: median {np.median(err):.1%}, p95 {np.percentile(err,95):.1%}")
    return bestP, xm, xs, float(tm), float(ts)

def export(P, xm, xs, tm, ts, hidden):
    def arr(a):
        return ", ".join(f"{float(v):.8e}f" for v in np.ravel(a))
    names = ["W0", "B0", "W1", "B1", "W2", "B2"]
    # W stored row-major as [out][in]
    vals = [p.T if p.ndim == 2 else p for p in P]
    data = list(zip(names, vals)) + [("XM", xm), ("XS", xs)]

    cpp = ["#pragma once", "// generated by train.py", "namespace unreal::cloud::w {",
           f"inline constexpr int H = {hidden};",
           f"inline constexpr float TM = {tm:.8e}f, TS = {ts:.8e}f;"]
    cpp += [f"inline constexpr float {n}[{v.size}] = {{{arr(v)}}};" for n, v in data]
    cpp.append("}")
    open("include/cloud_weights.hpp", "w").write("\n".join(cpp) + "\n")

    gl = ["// generated by train.py (GLSL ES 3.00 / GLSL 3.30+)", f"#define CH {hidden}"]
    gl += [f"const float {n}[{v.size}] = float[{v.size}]({arr(v)});" for n, v in data]
    gl.append(f"""
float softsign1(float a) {{ return a / (1.0 + abs(a)); }}
// z: optical depth above, below: optical depth underneath
float cloudMS(float z, float below, float muSun, float viewUp, float cosVS) {{
  float x[5] = float[5](log(1.0+z), log(1.0+below), muSun, viewUp, cosVS);
  for (int i = 0; i < 5; ++i) x[i] = (x[i]-XM[i]) / XS[i];
  float a[CH], b[CH];
  for (int j = 0; j < CH; ++j) {{
    float s = B0[j];
    for (int i = 0; i < 5; ++i) s += W0[j*5+i]*x[i];
    a[j] = softsign1(s);
  }}
  for (int j = 0; j < CH; ++j) {{
    float s = B1[j];
    for (int i = 0; i < CH; ++i) s += W1[j*CH+i]*a[i];
    b[j] = softsign1(s);
  }}
  float o = B2[0];
  for (int i = 0; i < CH; ++i) o += W2[i]*b[i];
  return max(exp(o*{ts:.8e} + ({tm:.8e})) - {EPS}, 0.0);
}}""")
    open("shaders/cloud_ms.glsl", "w").write("\n".join(gl) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=80000)
    ap.add_argument("--paths", type=int, default=512)
    ap.add_argument("--max-order", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    X, y = make_dataset(a.samples, a.paths, a.max_order, a.seed)
    np.savez_compressed("weights/dataset.npz", X=X, y=y)
    P, xm, xs, tm, ts = train(X, y, a.hidden, a.epochs, a.seed)
    export(P, xm, xs, tm, ts, a.hidden)
    # accuracy against a much less noisy reference set
    Xt, yt = make_dataset(1500, a.paths*8, a.max_order, a.seed+1)
    out, _ = forward(P, (Xt-xm)/xs)
    pt = np.maximum(np.exp(out[:, 0]*ts+tm) - EPS, 0)
    e = np.abs(pt-yt)/(yt+1e-3)
    print(f"vs. {a.paths*8}-path reference: median {np.median(e):.1%}, "
          f"p95 {np.percentile(e, 95):.1%}")
    # parity vectors for the C++ test
    out, _ = forward(P, (X[:64]-xm)/xs)
    ref = np.maximum(np.exp(out[:, 0]*ts+tm) - EPS, 0)
    np.savetxt("weights/parity.txt", np.column_stack([X[:64], ref]), fmt="%.9g")
