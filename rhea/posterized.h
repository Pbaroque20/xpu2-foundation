// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// Rhea's posterized texture preview (the user, 2026-12-02: "a posterized 2d sdf preview during rhea"): before XPU2's
// frames arrive, the vector look shows each material's texture as a few flat colour regions with crisp edges, drawn
// as it draws everything else, instead of the material's single colour.
//
// A texture is baked once: its colour over [0,1)^2 sampled at Size x Size texels, reduced to at most Levels colours
// (k-means), and one signed distance field kept per colour (positive inside its region, negative outside, in texels,
// held within +/- Range). A lookup at any (u, v) takes each field bilinearly and gives the region whose field is
// highest, blended with the runner-up over the pixel's own footprint. Edges stay sharp at any magnification (the
// distance fields interpolate where colours would blur) and cost Levels bilinear reads.
//
// Header only, no XPU2 types: the bake takes a function giving the colour at (u, v), so the caller decides what is
// sampled (Rhea: the material's diffuse albedo, XPU2's own shading at that surface coordinate).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace rhea {

struct Posterized {
    static constexpr int MaxLevels = 4;
    int size = 0;    // texels along each side (0: nothing baked)
    int levels = 0;  // colours kept (1: a single flat colour, no fields read)
    float range = 8.0f;  // the fields' reach in texels (distances past it held at it)
    std::array<std::array<float, 3>, MaxLevels> palette{};
    // size * size texels, MaxLevels distances each (signed, in texels / range: within [-1, 1]).
    std::vector<float> field;

    bool empty() const { return size == 0 || levels == 0; }

    // The colour at (u, v) (repeating), with footprint the pixel's size in texture units (0: as sharp as can be).
    std::array<float, 3> at(double u, double v, double footprint = 0.0) const {
        if (empty()) return {0.0f, 0.0f, 0.0f};
        if (levels == 1) return palette[0];
        const double x = wrap(u) * size - 0.5, y = wrap(v) * size - 0.5;
        const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        const float fx = float(x - x0), fy = float(y - y0);
        const float* c00 = texel(x0, y0);
        const float* c10 = texel(x0 + 1, y0);
        const float* c01 = texel(x0, y0 + 1);
        const float* c11 = texel(x0 + 1, y0 + 1);
        float d[MaxLevels];
        int best = 0, second = -1;
        for (int k = 0; k < levels; ++k) {
            d[k] = (c00[k] * (1 - fx) + c10[k] * fx) * (1 - fy) + (c01[k] * (1 - fx) + c11[k] * fx) * fy;
            if (d[k] > d[best]) best = k;
        }
        for (int k = 0; k < levels; ++k)
            if (k != best && (second < 0 || d[k] > d[second])) second = k;
        // The edge lies where the two highest fields meet; half their difference (in texels) is the distance to it.
        // Blended over half a pixel each side: no stair steps when the texture is minified, a hard line when magnified
        // (footprint 0: a line with no width at all).
        const double gap = 0.5 * double(d[best] - d[second]) * range;
        const double width = std::max(1e-3, 0.5 * footprint * size);
        const double t = std::clamp(0.5 + 0.5 * gap / width, 0.0, 1.0);
        const float w = float(t * t * (3.0 - 2.0 * t));
        std::array<float, 3> out;
        for (int ch = 0; ch < 3; ++ch) out[ch] = palette[best][ch] * w + palette[second][ch] * (1.0f - w);
        return out;
    }

    // Bakes colour(u, v) -> std::array<float, 3> at size x size texels (2 x 2 samples each),
    // into at most levels colours. Regions smaller than a texel or two are folded into a neighbour by the k-means
    // itself (a colour with too few texels is dropped and its texels re-assigned).
    template <class Colour>
    static Posterized bake(Colour&& colour, int size = 128, int levels = 4, float range = 8.0f) {
        Posterized p;
        size = std::clamp(size, 4, 1024);
        levels = std::clamp(levels, 1, MaxLevels);
        p.size = size, p.range = std::max(1.0f, range);
        // Sampled at twice the texels along each side (one sample a fine texel), the colours and their edges found
        // there, each field then the mean of its four fine ones: edges placed to about a quarter of a texel.
        const int fine = 2 * size;
        const size_t n = size_t(fine) * fine;
        std::vector<std::array<float, 3>> texels(n);
        for (int j = 0; j < fine; ++j)
            for (int i = 0; i < fine; ++i) {
                const std::array<float, 3> c = colour((i + 0.5) / fine, (j + 0.5) / fine);
                for (int ch = 0; ch < 3; ++ch) texels[size_t(j) * fine + i][ch] = std::isfinite(c[ch]) ? std::max(0.0f, c[ch]) : 0.0f;
            }
        std::vector<std::uint8_t> label(n, 0);
        p.levels = cluster(texels, levels, label, p.palette);
        if (p.levels > 1) p.fields(label);
        return p;
    }

private:
    static double wrap(double a) {
        a -= std::floor(a);
        return a >= 1.0 ? 0.0 : a;
    }
    const float* texel(int i, int j) const {
        i %= size, j %= size;
        if (i < 0) i += size;
        if (j < 0) j += size;
        return &field[(size_t(j) * size + i) * MaxLevels];
    }
    static float lum(const std::array<float, 3>& c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }
    // Colours compared as seen (a square root of each channel: dark colours told apart as the eye does).
    static float distance2(const std::array<float, 3>& a, const std::array<float, 3>& b) {
        float s = 0;
        for (int ch = 0; ch < 3; ++ch) {
            const float d = std::sqrt(std::max(0.0f, a[ch])) - std::sqrt(std::max(0.0f, b[ch]));
            s += d * d;
        }
        return s;
    }
    // k-means from luminance quantiles; a centre left with under 1/200 of the texels (or within a just noticeable
    // step of another) is dropped. Returns the colours kept, the palette sorted by luminance, each texel's label.
    static int cluster(const std::vector<std::array<float, 3>>& texels, int levels, std::vector<std::uint8_t>& label,
                       std::array<std::array<float, 3>, MaxLevels>& palette) {
        const size_t n = texels.size();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lum(texels[a]) < lum(texels[b]); });
        std::vector<std::array<float, 3>> centre(levels);
        for (int k = 0; k < levels; ++k) centre[k] = texels[order[std::min(n - 1, size_t((k + 0.5) * n / levels))]];
        const float same = 0.03f * 0.03f;  // a just noticeable step in the square-rooted colours
        for (int round = 0; round < 24; ++round) {
            // Centres too close together merged (a texture of fewer colours than asked).
            for (size_t a = 0; a < centre.size(); ++a)
                for (size_t b = a + 1; b < centre.size();)
                    if (distance2(centre[a], centre[b]) < same) centre.erase(centre.begin() + b);
                    else ++b;
            std::vector<std::array<double, 3>> sum(centre.size(), {0, 0, 0});
            std::vector<size_t> count(centre.size(), 0);
            for (size_t i = 0; i < n; ++i) {
                int best = 0;
                float bd = std::numeric_limits<float>::max();
                for (size_t k = 0; k < centre.size(); ++k) {
                    const float d = distance2(texels[i], centre[k]);
                    if (d < bd) bd = d, best = int(k);
                }
                label[i] = std::uint8_t(best);
                for (int ch = 0; ch < 3; ++ch) sum[best][ch] += texels[i][ch];
                ++count[best];
            }
            bool moved = false;
            std::vector<std::array<float, 3>> next;
            for (size_t k = 0; k < centre.size(); ++k) {
                if (count[k] * 200 < n) {
                    moved = true;
                    continue;
                }
                std::array<float, 3> c;
                for (int ch = 0; ch < 3; ++ch) c[ch] = float(sum[k][ch] / double(count[k]));
                if (distance2(c, centre[k]) > 1e-8f) moved = true;
                next.push_back(c);
            }
            if (next.empty()) next.push_back(centre[0]);
            centre = next;
            if (!moved) break;
        }
        std::sort(centre.begin(), centre.end(), [](const auto& a, const auto& b) { return lum(a) < lum(b); });
        for (size_t i = 0; i < n; ++i) {
            int best = 0;
            float bd = std::numeric_limits<float>::max();
            for (size_t k = 0; k < centre.size(); ++k) {
                const float d = distance2(texels[i], centre[k]);
                if (d < bd) bd = d, best = int(k);
            }
            label[i] = std::uint8_t(best);
        }
        for (size_t k = 0; k < centre.size(); ++k) palette[k] = centre[k];
        return int(centre.size());
    }
    // Exact squared distances (Felzenszwalb and Huttenlocher's lower envelope of parabolas) along one row of a domain
    // padded by the field's reach on each side, the texture repeating into the padding.
    static void envelope(const std::vector<float>& f, std::vector<float>& d) {
        const int n = int(f.size());
        std::vector<int> v(n);
        std::vector<float> z(n + 1);
        int k = 0;
        v[0] = 0, z[0] = -std::numeric_limits<float>::infinity(), z[1] = std::numeric_limits<float>::infinity();
        for (int q = 1; q < n; ++q) {
            float s;
            for (;;) {
                const int r = v[k];
                s = ((f[q] + float(q) * q) - (f[r] + float(r) * r)) / (2.0f * (q - r));
                if (s <= z[k]) --k;  // z[0] is minus infinity: k stays at least 0
                else break;
            }
            ++k;
            v[k] = q, z[k] = s, z[k + 1] = std::numeric_limits<float>::infinity();
        }
        k = 0;
        d.assign(n, 0.0f);
        for (int q = 0; q < n; ++q) {
            while (z[k + 1] < float(q)) ++k;
            const float t = float(q - v[k]);
            d[q] = t * t + f[v[k]];
        }
    }
    // Distance (texels) from each of n x n texels to the nearest texel where in(i, j), over the repeating texture,
    // looked for as far as reach texels (farther ones held there or beyond).
    template <class In>
    static std::vector<float> distanceTo(int n, float reach, In&& in) {
        const int pad = int(std::ceil(reach)) + 1, m = n + 2 * pad;
        const float far = 1e20f;
        std::vector<float> grid(size_t(m) * m), f(m), d;
        auto at = [&](int i) { return ((i - pad) % n + n) % n; };
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < m; ++i) grid[size_t(j) * m + i] = in(at(i), at(j)) ? 0.0f : far;
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < m; ++i) f[i] = grid[size_t(j) * m + i];
            envelope(f, d);
            for (int i = 0; i < m; ++i) grid[size_t(j) * m + i] = d[i];
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) f[j] = grid[size_t(j) * m + i];
            envelope(f, d);
            for (int j = 0; j < m; ++j) grid[size_t(j) * m + i] = d[j];
        }
        std::vector<float> out(size_t(n) * n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) out[size_t(j) * n + i] = std::sqrt(grid[size_t(j + pad) * m + i + pad]);
        return out;
    }
    // Each colour's field from the fine labels (2 * size along each side): signed distances there, in fine texels,
    // halved to texels and averaged over each texel's four.
    void fields(const std::vector<std::uint8_t>& label) {
        const int fine = 2 * size;
        field.assign(size_t(size) * size * MaxLevels, -1.0f);
        for (int k = 0; k < levels; ++k) {
            const auto inside = distanceTo(fine, 2 * range, [&](int i, int j) { return label[size_t(j) * fine + i] != k; });
            const auto outside = distanceTo(fine, 2 * range, [&](int i, int j) { return label[size_t(j) * fine + i] == k; });
            for (int j = 0; j < size; ++j)
                for (int i = 0; i < size; ++i) {
                    float sum = 0;
                    for (int s = 0; s < 4; ++s) {
                        const size_t t = size_t(2 * j + (s >> 1)) * fine + 2 * i + (s & 1);
                        // The edge half way between a fine texel of the region and one outside it.
                        sum += label[t] == k ? inside[t] - 0.5f : 0.5f - outside[t];
                    }
                    field[(size_t(j) * size + i) * MaxLevels + k] = std::clamp(0.125f * sum / range, -1.0f, 1.0f);
                }
        }
    }
};

}  // namespace rhea
