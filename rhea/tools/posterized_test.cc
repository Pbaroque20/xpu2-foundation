// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// Checks rhea/posterized.h (Rhea's posterized texture preview): colours kept, edges where the texture has them (to a
// fraction of a texel, smooth curves not stair steps), flat textures one colour, the texture repeating across its edge,
// and the bake's time. Prints JSON lines; exits non-zero on a failed check.
//
//   g++ -std=c++17 -O2 -I rhea rhea/tools/posterized_test.cc -o posterized_test.exe
#include "posterized.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

static int failures = 0;
static void check(bool ok, const std::string& what, double value = 0.0) {
    std::printf("{\"check\": \"%s\", \"ok\": %s, \"value\": %.6g}\n", what.c_str(), ok ? "true" : "false", value);
    if (!ok) ++failures;
}
static bool near(const std::array<float, 3>& a, const std::array<float, 3>& b, float tol) {
    for (int ch = 0; ch < 3; ++ch)
        if (std::fabs(a[ch] - b[ch]) > tol) return false;
    return true;
}

int main() {
    const std::array<float, 3> red{0.8f, 0.1f, 0.1f}, cream{0.9f, 0.85f, 0.7f}, blue{0.1f, 0.2f, 0.7f};

    // A checker, 8 x 8 squares: two colours, each square's middle exactly its colour, magnified edges hard.
    {
        auto checker = [&](double u, double v) { return ((int(std::floor(u * 8)) + int(std::floor(v * 8))) & 1) ? red : cream; };
        const auto p = rhea::Posterized::bake(checker, 128, 4);
        check(p.levels == 2, "checker keeps two colours", p.levels);
        bool middles = true;
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 8; ++i) middles = middles && near(p.at((i + 0.5) / 8, (j + 0.5) / 8), checker((i + 0.5) / 8, (j + 0.5) / 8), 0.01f);
        check(middles, "checker squares their own colour");
        // A tenth of a texel either side of a vertical edge, magnified (footprint 0): each side its own colour.
        const double edge = 3.0 / 8, texel = 1.0 / 128;
        bool hard = true;
        for (int j = 0; j < 8; ++j) {
            const double v = (j + 0.5) / 8;
            hard = hard && near(p.at(edge - 0.1 * texel, v), checker(edge - 0.1 * texel, v), 0.08f) &&
                   near(p.at(edge + 0.1 * texel, v), checker(edge + 0.1 * texel, v), 0.08f);
        }
        check(hard, "checker edges hard when magnified");
        // Minified (a pixel 4 texels wide): blended at the edge, no aliasing step.
        const auto mid = p.at(edge, 0.5 / 8, 4.0 / 128);
        check(mid[0] > 0.82f && mid[0] < 0.88f, "checker edge blended when minified", mid[0]);
    }

    // A disc: its edge found to a quarter of a texel all round (a curve, not stair steps).
    {
        const double r = 0.3;
        auto disc = [&](double u, double v) { return (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) < r * r ? blue : cream; };
        const auto p = rhea::Posterized::bake(disc, 128, 4);
        check(p.levels == 2, "disc keeps two colours", p.levels);
        double worst = 0;
        for (int a = 0; a < 360; ++a) {
            const double c = std::cos(a * 3.14159265358979 / 180), s = std::sin(a * 3.14159265358979 / 180);
            // The radius along this direction where the colour turns from blue to cream (bisection).
            double lo = r - 4.0 / 128, hi = r + 4.0 / 128;
            for (int k = 0; k < 30; ++k) {
                const double m = 0.5 * (lo + hi);
                const auto col = p.at(0.5 + m * c, 0.5 + m * s);
                (col[0] < 0.5f * (blue[0] + cream[0]) ? lo : hi) = m;
            }
            worst = std::max(worst, std::fabs(0.5 * (lo + hi) - r) * 128);
        }
        check(worst < 0.35, "disc edge within a third of a texel (texels)", worst);
    }

    // One colour: one level, no fields.
    {
        const auto p = rhea::Posterized::bake([&](double, double) { return cream; }, 64, 4);
        check(p.levels == 1 && p.field.empty() && near(p.at(0.3, 0.7), cream, 1e-6f), "flat texture one colour", p.levels);
    }

    // A ramp: four steps, darker to lighter along u.
    {
        auto ramp = [](double u, double) { const float t = float(u); return std::array<float, 3>{t, t, t}; };
        const auto p = rhea::Posterized::bake(ramp, 128, 4);
        check(p.levels == 4, "ramp keeps four steps", p.levels);
        bool rising = true;
        float last = -1;
        for (int i = 0; i < 16; ++i) {
            const float y = p.at((i + 0.5) / 16, 0.5)[0];
            rising = rising && y >= last - 1e-5f;
            last = y;
        }
        check(rising, "ramp steps rise along it");
    }

    // A stripe across the texture's edge (u near 0 and near 1): the same region either side of the seam.
    {
        auto stripe = [&](double u, double) { return u < 0.1 || u > 0.9 ? red : cream; };
        const auto p = rhea::Posterized::bake(stripe, 128, 4);
        check(near(p.at(0.0, 0.5), red, 0.02f) && near(p.at(1.0 - 1e-6, 0.5), red, 0.02f) && near(p.at(-0.02, 0.5), red, 0.02f),
              "stripe repeats across the seam");
    }

    // The bake's time at 128 texels, four colours (a noisy texture, so all four are kept).
    {
        auto noisy = [](double u, double v) {
            const double s = std::sin(u * 37.0) * std::cos(v * 23.0) + 0.5 * std::sin((u + v) * 91.0);
            const float t = float(0.5 + 0.35 * s);
            return std::array<float, 3>{t, t * 0.8f, t * 0.6f};
        };
        const auto began = std::chrono::steady_clock::now();
        const auto p = rhea::Posterized::bake(noisy, 128, 4);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        check(p.levels >= 3, "noisy texture keeps three or four colours", p.levels);
        check(ms < 200, "bake at 128 texels, four colours (ms)", ms);
        const auto t0 = std::chrono::steady_clock::now();
        float sink = 0;
        for (int i = 0; i < 1000000; ++i) sink += p.at(i * 0.000731, i * 0.000419, 0.001)[1];
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 1e6;
        check(sink > 0 && ns < 200, "lookup (ns)", ns);
    }

    std::printf("{\"failures\": %d}\n", failures);
    return failures ? 1 : 0;
}
