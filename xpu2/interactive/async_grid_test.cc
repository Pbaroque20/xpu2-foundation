// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// Scheduler invariants of the asynchronous renderer's work grid (spec VER-5).
// Prints one JSON line; exits non-zero on the first failed check.
#include "async_grid.h"
#include <cstdio>
#include <atomic>
#include <set>
#include <thread>
using namespace xpu2::interactive::async;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        ++failures;
    }
}

// Every (pixel, sample index) of the image is covered by exactly one claimed chunk. With need, each tile's own depth
// (GridOptions::tileSpp): every pixel gets exactly its tile's samples.
static void exactlyOnce(U32 width, U32 height, U32 spp, GridOptions options, unsigned workers, const std::vector<U32>* need = nullptr) {
    if (need) options.tileSpp = need->data();
    Grid grid(width, height, spp, options);
    std::vector<std::vector<Chunk>> claimed(workers + 1);
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < workers; ++w)
        threads.emplace_back([&, w] {
            U32 cell = grid.seed(Device::Cpu, w, workers);
            for (;;) {
                cell = grid.choose(Device::Cpu, cell, w);
                if (cell == ~0u) break;
                Chunk c;
                if (grid.claim(cell, 1, &c)) claimed[w].push_back(c);
            }
        });
    // The GPU's cellular workers claim in bulk by the same rules.
    std::vector<Chunk> buffer(97);
    std::vector<U32> gpuCells(8);
    for (U32 w = 0; w < gpuCells.size(); ++w) gpuCells[w] = grid.seed(Device::Gpu, w, U32(gpuCells.size()));
    while (!grid.empty())
        for (U32 w = 0; w < gpuCells.size(); ++w) {
            const U32 cell = grid.choose(Device::Gpu, gpuCells[w], w);
            if (cell == ~0u) continue;
            gpuCells[w] = cell;
            const U32 n = grid.claim(cell, U32(buffer.size()), buffer.data(), Device::Gpu);
            claimed[workers].insert(claimed[workers].end(), buffer.begin(), buffer.begin() + n);
        }
    for (auto& t : threads) t.join();
    std::vector<U32> samples(size_t(width) * height, 0);
    std::set<std::pair<U32, U32>> seen;
    U64 chunks = 0;
    bool unique = true;
    for (auto& list : claimed)
        for (const Chunk& c : list) {
            ++chunks;
            unique &= seen.insert({c.tile, c.first}).second;
            for (U32 p = 0; p < TilePixels; ++p) {
                const U32 pixel = tilePixel(c.tile, p, width, height);
                if (pixel != ~0u) samples[pixel] += c.count;
            }
        }
    check(unique, "no chunk is claimed twice");
    check(chunks == grid.totalChunks(), "every chunk is claimed");
    bool full = true;
    const U32 tilesX = (width + TileSize - 1) / TileSize;
    for (U32 i = 0; i < samples.size(); ++i) full &= samples[i] == (need ? (*need)[((i / width) / TileSize) * tilesX + (i % width) / TileSize] : spp);
    check(full, need ? "every pixel gets exactly its tile's samples" : "every pixel gets exactly spp samples");
}

// Adaptive frames: the coordinator appends passes to an empty grid while the
// workers claim. Every appended chunk is claimed exactly once, across the
// queues' block boundaries.
static void appendWhileClaiming(unsigned workers) {
    const U32 width = 384, height = 288, tilesX = width / TileSize, tiles = tilesX * (height / TileSize);
    Grid grid(width, height, 1024, {64, 4, 0}, nullptr, true);
    std::atomic<bool> done{false};
    std::vector<std::vector<Chunk>> claimed(workers);
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < workers; ++w)
        threads.emplace_back([&, w] {
            U32 cell = grid.seed(Device::Cpu, w, workers);
            for (;;) {
                const U32 next = grid.choose(Device::Cpu, cell, w);
                if (next == ~0u) {
                    if (done.load(std::memory_order_acquire) && grid.empty()) break;
                    std::this_thread::yield();
                    continue;
                }
                cell = next;
                Chunk c;
                if (grid.claim(cell, 1, &c)) claimed[w].push_back(c);
            }
        });
    U64 appended = 0;
    for (U32 pass = 0; pass < 40; ++pass) {  // about 10,000 chunks a cell: past two 4,096-chunk blocks
        std::vector<std::vector<Chunk>> perCell(grid.cellCount());
        for (U32 tile = (pass * 7) % 3; tile < tiles; tile += 1 + pass % 3)
            for (U32 off = 0; off < 32; off += 4)
                perCell[grid.cellOf(tile)].push_back({tile, (pass << PassShift) | off, 4, grid.cellOf(tile)});
        for (U32 c = 0; c < perCell.size(); ++c)
            if (!perCell[c].empty()) {
                grid.append(c, perCell[c].data(), U32(perCell[c].size()));
                appended += perCell[c].size();
            }
        if (pass % 8 == 0) std::this_thread::yield();
    }
    done.store(true, std::memory_order_release);
    for (auto& t : threads) t.join();
    std::set<std::pair<U32, U32>> seen;
    U64 chunks = 0;
    bool unique = true;
    for (auto& list : claimed)
        for (const Chunk& c : list) {
            ++chunks;
            unique &= seen.insert({c.tile, c.first}).second;
        }
    check(unique, "no appended chunk is claimed twice");
    check(chunks == appended && chunks == grid.totalChunks(), "every appended chunk is claimed");
}

int main() {
    appendWhileClaiming(12);
    exactlyOnce(384, 288, 64, {}, 12);
    exactlyOnce(1920, 1080, 16, {64, 4, 2}, 12);
    exactlyOnce(100, 37, 9, {32, 4, 2}, 5);  // ragged edges, a partial last chunk
    exactlyOnce(64, 64, 7, {64, 3, 0}, 3);   // CPU only
    // Tiles of their own depths (Sol's frames), none for some: the frontier reads each cell's ranges where they start.
    {
        const U32 w = 384, h = 288, tiles = (w / TileSize) * (h / TileSize);
        std::vector<U32> need(tiles);
        for (U32 t = 0; t < tiles; ++t) need[t] = (t * 7u) % 13u;  // 0 to 12, of 12 samples a pixel at most
        exactlyOnce(w, h, 12, {64, 4, 2}, 12, &need);
        exactlyOnce(w, h, 12, {64, 4, 0}, 5, &need);
    }

    // Checkerboard seeding (GRD-02) and the cellular rules (CA rules, spec §8).
    Grid grid(256, 256, 4, {64, 4, 2});
    check(grid.owner(0) == Device::Gpu && grid.owner(1) == Device::Cpu && grid.owner(4) == Device::Cpu &&
              grid.owner(5) == Device::Gpu,
          "checkerboard seeding");
    const U32 start = 1;  // a CPU cell
    check(grid.choose(Device::Cpu, start, 0) == start, "finish the current cell first");
    std::vector<Chunk> drain(grid.remaining(start));
    grid.claim(start, U32(drain.size()), drain.data());
    const U32 next = grid.choose(Device::Cpu, start, 0);
    check(next != start && grid.owner(next) == Device::Cpu, "then a same-owner neighbour");
    // Empty every CPU cell (range by range, as the frontier lets them go): the CPU then steals from a GPU neighbour.
    for (bool left = true; left;) {
        left = false;
        for (U32 i = 0; i < grid.cellCount(); ++i)
            if (grid.owner(i) == Device::Cpu && grid.remaining(i)) {
                std::vector<Chunk> rest(grid.remaining(i));
                grid.claim(i, U32(rest.size()), rest.data());
                left = true;
            }
    }
    const U32 stolen = grid.choose(Device::Cpu, start, 0);
    check(stolen != ~0u && grid.owner(stolen) == Device::Gpu, "then steal from the other device");
    check(grid.owner(grid.choose(Device::Gpu, ~0u, 0)) == Device::Gpu, "the GPU takes its own cells first");

    // Progressive ranges (1, 1, 2, then the chunk size) and the frontier: a device's cells hand out a range only once
    // every cell it works has handed out the one before.
    {
        Grid g(128, 64, 16, {64, 4, 0});  // two CPU cells
        check(g.ranges().size() == 6 && g.ranges()[2].first == 2 && g.ranges()[2].count == 2 && g.ranges()[3].count == 4,
              "progressive ranges 1, 1, 2, 4");
        std::vector<Chunk> buf(1000);
        check(g.claim(0, 1000, buf.data()) == 64, "a cell hands out one range up to the frontier");
        check(g.claimable(0) == 0 && g.claimable(1) == 64, "the frontier waits for the other cell");
        check(g.claim(1, 1000, buf.data()) == 64 && g.frontier(Device::Cpu) == 1 && g.claimable(0) == 64,
              "and moves on once every cell has handed out its range");
    }
    // Important parts first: the important cells stay their owner's and run a range ahead, the rest are anyone's; a
    // right of passage only where the CPU would not hold the frame up.
    {
        Grid g(256, 64, 16, {64, 4, 2});  // four cells: GPU, CPU, GPU, CPU
        g.setScores({1.0f, 0.0f, 0.0f, 0.0f});
        check(g.important(0) && !g.important(2) && g.reserved(0) && !g.reserved(2), "above the mean is important");
        check(g.claimable(0, Device::Gpu) == 128 && g.claimable(2, Device::Gpu) == 64, "an important cell runs a range ahead");
        check(g.choose(Device::Cpu, 1, 0) == 1, "the open cells are anyone's");
        g.setRates(1e9, 1e3, 1, 0.01);  // a far faster GPU: its reserved work ends before a CPU chunk would
        g.gpuClaimed();
        check(!g.passage(Device::Cpu, 0), "no right of passage where a CPU chunk would hold the frame up");
        g.setRates(1e3, 1e9, 1, 0.01);  // a far slower GPU
        check(g.passage(Device::Cpu, 0), "a right of passage where the GPU would get there last");
    }

    // Ownership flips towards the device that rendered most of a cell (CA-10),
    // at most 8 a frame, never more than 10% of cells at once (CA-12).
    Ownership ownership;
    for (int frame = 0; frame < 12; ++frame) {
        Grid g(1024, 1024, 4, {64, 4, 2}, ownership.owners(256));
        for (U32 i = 0; i < g.cellCount(); ++i) g.rendered(i, Device::Gpu, 100);  // the GPU did everything
        ownership.finished(g);
    }
    Grid after(1024, 1024, 4, {64, 4, 2}, ownership.owners(256));
    U32 cpuCells = 0;
    for (U32 i = 0; i < after.cellCount(); ++i) cpuCells += after.owner(i) == Device::Cpu;
    check(cpuCells < 128 && cpuCells >= 128 - 8 * 5, "flips move cells to the GPU, at most 8 a frame");

    std::printf("{\"status\":\"%s\",\"failures\":%d}\n", failures ? "failed" : "passed", failures);
    return failures ? 1 : 0;
}
