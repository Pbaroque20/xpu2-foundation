// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// XPU2's preview session for MoonRay for Modo: the kit's persistent preview protocol v1
// (native-port/persistent_session.inc) rendered by the asynchronous renderer. No Modo API.
//
//   moonray_xpu2 -in <scene> [-in <scene> ...] -out <image> -exec_mode <mode> [-info] [-threads <n>]
//       With MOONRAY_MODO_SESSION set, the preview session; without it, the kit's own MoonRay renders the scene
//       (MOONRAY_XPU2_MOONRAY names its moonray.exe).
//   moonray_xpu2 --compile-shaders
//       Compiles the GPU programs into OptiX's disk cache, printing progress: about an hour the first time, then
//       cached for every session after. A mark of it is left (shaderMark) for this driver and these programs.
//   moonray_xpu2 --shaders-compiled
//   moonray_xpu2 --list-devices   (the processor groups and graphics cards, one a line, for Device Management)
//   moonray_xpu2 rhizome node | master | id | trust | approve | revoke | status   (a frame across machines: rhizome_session.inc, RHIZOME.md)
//       Exits 0 when the mark is there for every kind of card in the machine, 4 when it is out of date (other
//       programs, another driver, or a kind of card it was not compiled for), 3 when there is none.
//
// Where XPU2 does not render a scene (PATH_TRACER.md says what it renders), its GPU programs are not compiled yet,
// or the GPU fails, the session prints "@@MODO_XPU2 FALLBACK <reason>" and ends: the kit then starts MoonRay in its
// place. The picture goes out through shared memory with its rows in MoonRay's film order, and the outlines of
// the work as @@MODO_TILES, the work grid's cells being rendered (its cellular rules move the CPU's workers from cell
// to cell), @@MODO_WORKERS: each CPU worker's 8-pixel tile, and @@MODO_GPU_WORKERS: the cells the GPU's queued
// launches hold (the private kit draws them in a colour of their own). Where the GPU has handed samples on and they
// still wait: @@MODO_DEFERRED_TILES, those it deferred to the CPU lane, and @@MODO_PROVISIONAL_TILES, its provisional
// samples not yet rendered again in full (the kit fills them orange and blue until they are).
// Winsock before windows.h (Rhizome, rhizome_session.inc).
#include <winsock2.h>
#include <ws2tcpip.h>
#undef near  // windows.h's, which the integrator's names would meet
#undef far
#include <OpenImageDenoise/oidn.h>  // types only: the library is loaded at run time (CpuDenoiser)
#include "async_render.h"
#include "visibility_first.h"
#include "outline_blocks.h"
#include "../../native-port/modo_protocol_line.h"
#include "../../native-port/modo_scene_memory.h"
#include "../../native-port/modo_shared_image.h"
#include <OpenImageIO/imageio.h>
#include "aov_write.h"
#include "aov_deep_write.h"
#include "entity_classes.h"
#include "aov_display.h"
#include "../../rhea/rhea_realtime.h"
#include "../../rhea/rhea_cache.h"
#include <scene_rdl2/scene/rdl2/RenderOutput.h>
#include <scene_rdl2/scene/rdl2/rdl2.h>
#include <scene_rdl2/scene/rdl2/BinaryReader.h>
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <new>
#include <psapi.h>
#include <functional>
#include <dxgi.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
using namespace xpu2::interactive;
namespace rdl = scene_rdl2::rdl2;
using Clock = std::chrono::steady_clock;
using async::TileSize;
using U32 = unsigned int;

namespace {

// Whether the scene's routing left objects to the CPU alone (logClasses, at each scene's preparation): a drag's frames
// then keep the CPU lane (rheaFrames).
bool sceneHasCpuAloneObjects = false;

fs::path executableFolder() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    path.resize(n);
    return fs::path(path).parent_path();
}

std::string fileText(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    cpu::need(bool(file), "Cannot read " + path.string());
    return std::string((std::istreambuf_iterator<char>(file)), {});
}

// The session's memory ceiling (memoryCeiling), 0 before it is set.
size_t ceilingBytes = 0;

// A ceiling on the session's memory, its own job object's: past it Windows refuses an allocation, which the session
// reports as a fallback (main), where without it a scene asking for too much took memory the machine could not page
// out and froze it (his Lamborghini with its geometry budget raised to 16 GB). XPU2_SESSION_MEMORY_MB sets it; else the
// RAM free as the session starts, less a reserve for Windows and Modo meanwhile: a tenth of the machine's, 4 GB at least.
void memoryCeiling() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (!GlobalMemoryStatusEx(&status)) return;
    const size_t reserve = std::max<size_t>(size_t(status.ullTotalPhys / 10), 4ull << 30);
    size_t limit = status.ullAvailPhys > reserve + (2ull << 30) ? size_t(status.ullAvailPhys) - reserve : 2ull << 30;
    if (const char* mb = std::getenv("XPU2_SESSION_MEMORY_MB"))
        if (const long long n = std::atoll(mb); n > 0) limit = size_t(n) << 20;
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    info.ProcessMemoryLimit = limit;
    if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info) &&
        AssignProcessToJobObject(job, GetCurrentProcess())) {
        ceilingBytes = limit;
        std::printf("MoonRay XPU2: memory ceiling %zu MB (%.1f GB of the machine's %.1f GB free)\n", limit >> 20, double(status.ullAvailPhys) / (1 << 30),
                    double(status.ullTotalPhys) / (1 << 30));
    } else {
        std::printf("MoonRay XPU2: no memory ceiling (the job object was refused: %lu)\n", GetLastError());
        CloseHandle(job);
    }
}

// The session's committed memory now and at its peak, in MB.
// Where the scene's textures stand, for the MoonRay XPU2 Terminal: at a load (whole) and after each frame (what changes).
void logTextures(const cpu::Plan& plan, const async::GpuLane* card, bool whole) {
    std::vector<std::shared_ptr<texture::File>> files;
    for (auto* bindings : {&plan.diffuseMaps, &plan.emissionMaps})
        for (auto& pair : *bindings)
            if (std::find(files.begin(), files.end(), pair.second.file) == files.end()) files.push_back(pair.second.file);
    for (auto& file : plan.textures)
        if (std::find(files.begin(), files.end(), file) == files.end()) files.push_back(file);
    if (files.empty()) return;
    const texture::TextureReport r = texture::reportTextures(files, plan.realtime);
    const auto mb = [](uint64_t bytes) { return double(bytes) / (1 << 20); };
    if (whole) {
        std::printf("MoonRay XPU2: textures: %zu files (%zu 8-bit, %zu half, %zu float), %zu of them grey, %zu held in one channel, %zu float ones in half floats; at most %u pixels a side%s; finest levels %.0f MB if all read, coarser levels %.0f MB\n",
                    r.files, r.eightBit, r.half, r.floats, r.grey, r.oneChannel, r.rounded, r.largest, plan.realtime ? " in realtime" : "", mb(r.finest), mb(r.coarser));
        std::printf("MoonRay XPU2: textures could save: grey maps held in three channels as one %.0f MB, half-float maps held as floats as 16-bit %.0f MB, flat tiles of levels read whole about %.0f MB (read in %.3f s)\n",
                    mb(r.saveGrey), mb(r.saveHalf), mb(r.saveFlat), r.scanSeconds);
    }
    std::printf("MoonRay XPU2: textures in RAM: coarser levels %.0f MB, %llu of %llu finest tiles decoded (%.0f MB; %llu of them flat, one value each; %llu in floats, past half floats' range)\n", mb(r.coarser),
                (unsigned long long)r.tilesDecoded, (unsigned long long)r.tiles, mb(r.decoded), (unsigned long long)r.flatTiles, (unsigned long long)r.wideTiles);
    if (card) std::printf("MoonRay XPU2: textures on the card: %s\n", card->textureCardText().c_str());
    if (const std::string overflow = texture::overflowWords(); !overflow.empty()) std::printf("MoonRay XPU2: textures %s (texture overflow mode; %zu of %zu files compressed)\n", overflow.c_str(), r.compressed, r.files);
    std::fflush(stdout);
}

std::string memoryText() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof counters;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof counters)) return "unknown";
    char text[160];
    std::snprintf(text, sizeof text, "%zu MB committed, %zu MB at most so far%s", counters.PrivateUsage >> 20, counters.PeakPagefileUsage >> 20,
                  ceilingBytes ? (", of a " + std::to_string(ceilingBytes >> 20) + " MB ceiling").c_str() : "");
    return text;
}

// What a byte of prepared positions and triangles costs in all, in bytes of the session's memory: its tessellation's
// buffers, normals, texture coordinates and the CPU's acceleration structure besides (5.7 GB committed for 576 MB on a
// displaced, instanced test scene).
constexpr size_t GeometryFootprint = 11;  // 10.4 measured, and a margin
// The same on the card, compacted acceleration structures and their buffers: 6 measured (3.3 GB for 552 MB), and a margin;
// besides what the card holds whatever the geometry (GpuFixedBytes).
constexpr size_t GeometryVramFootprint = 7;
// What the card holds whatever the geometry: OptiX's stacks for every thread the card runs at once (about 45 KB each),
// the driver's own. About 8 GB on his RTX 3090.
constexpr size_t GpuFixedBytes = 8ull << 30;

// The largest graphics card's own memory (DXGI's dedicated video memory), 0 where it is not known.
size_t cardMemory() {
    static const size_t bytes = [] {
        HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
        if (!dxgi) return size_t(0);
        using Create = HRESULT(WINAPI*)(REFIID, void**);
        const auto create = reinterpret_cast<Create>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
        IDXGIFactory1* factory = nullptr;
        size_t most = 0;
        if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
            IDXGIAdapter1* adapter = nullptr;
            for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(adapter->GetDesc1(&desc))) most = std::max<size_t>(most, desc.DedicatedVideoMemory);
                adapter->Release();
            }
            factory->Release();
        }
        return most;
    }();
    return bytes;
}

// The prepared geometry a scene may have (cpu::Limits::bytes: its meshes' positions and triangles once tessellated and
// displaced, shared instances' once): XPU2_SESSION_GEOMETRY_MB when set (tests); else what the machine has room for,
// measured as each scene is prepared: the RAM free then, less a reserve for Windows and Modo (a tenth of the machine's,
// 4 GB at least) and for the GPU lane's pinned memory (an eighth, 2 to 8 GB), over GeometryFootprint, within the
// session's memory ceiling (memoryCeiling), between 256 MB and 64 GB. The card's share is routed, not refused (gpuGeometryBudget). A scene asking more falls back to XPU as it is
// prepared, where a fixed 1 GiB refused scenes the machine held easily, and more than the machine has froze it.
size_t geometryBudget() {
    if (const char* mb = std::getenv("XPU2_SESSION_GEOMETRY_MB"))
        if (const long long n = std::atoll(mb); n > 0) return std::min<size_t>(size_t(n) << 20, cpu::HardGeometryBytes);
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (!GlobalMemoryStatusEx(&status)) return size_t(1) << 30;
    const size_t total = size_t(status.ullTotalPhys), free = size_t(status.ullAvailPhys);
    const size_t reserve = std::max<size_t>(total / 10, 4ull << 30) + std::clamp<size_t>(total / 8, 2ull << 30, 8ull << 30);
    size_t budget = (free > reserve ? free - reserve : 0) / GeometryFootprint;
    if (ceilingBytes) budget = std::min(budget, ceilingBytes / GeometryFootprint);
    return std::clamp<size_t>(budget, 256ull << 20, cpu::HardGeometryBytes);
}

// The geometry the card holds (cpu::Limits::gpuBytes): its memory less a fifth for the rest of the frame and Modo's
// viewport, over GeometryVramFootprint. Past it the largest meshes are left to the CPU lane (cpu::routeMeshes), where
// before the scene fell back whole. XPU2_SESSION_GPU_GEOMETRY_MB sets it (tests).
size_t gpuGeometryBudget() {
    if (const char* mb = std::getenv("XPU2_SESSION_GPU_GEOMETRY_MB"))
        if (const long long n = std::atoll(mb); n > 0) return size_t(n) << 20;
    const size_t card = cardMemory();
    if (!card) return ~size_t(0);
    const size_t spare = card - card / 5;
    return std::max<size_t>(256ull << 20, (spare > GpuFixedBytes ? spare - GpuFixedBytes : 0) / GeometryVramFootprint);
}

// Where the preparation's time went (cpu::prepLaps): its stages and the parts within them, also when it stopped short.
void logPreparation(const char* how, double canonicalSeconds, double cpuSceneSeconds) {
    std::string laps;
    for (const auto& [what, s] : cpu::prepLaps().laps) {
        char text[160];
        std::snprintf(text, sizeof text, "%s%s %.2f s", laps.empty() ? "" : ", ", what.c_str(), s);
        laps += text;
    }
    if (cpuSceneSeconds >= 0)
        std::printf("MoonRay XPU2: %s: canonical %.2f s; plan: %s; CPU scene %.2f s\n", how, canonicalSeconds, laps.c_str(), cpuSceneSeconds);
    else
        std::printf("MoonRay XPU2: %s: canonical %.2f s; plan: %s\n", how, canonicalSeconds, laps.c_str());
    if (!cpu::prepLaps().parts.empty()) {
        std::string parts;
        for (const auto& [what, s] : cpu::prepLaps().parts) {
            char text[160];
            std::snprintf(text, sizeof text, "%s%s %.2f s", parts.empty() ? "" : ", ", what.c_str(), s);
            parts += text;
        }
        std::printf("MoonRay XPU2: within the plan: %s\n", parts.c_str());
    }
    std::printf("MoonRay XPU2: memory: %s\n", memoryText().c_str());
    std::fflush(stdout);
}

std::string oneLine(std::string text) {
    for (char& c : text)
        if (c == '\n' || c == '\r') c = ' ';
    return text.substr(0, 600);
}

// The renderer's files beside the executable (build_session.py lays them out): the program for every frame, its
// material module and the adaptive pass chain.
struct Programs {
    std::string uniform, material, chain, maps, lights, lobes, volumes, dwa, dwaLobes, extras, volumeMaps;
};
Programs programs(const fs::path& folder) {
    return {fileText(folder / "async_gpu.ptx"), fileText(folder / "material" / "async_material.ptx"),
            fileText(folder / "adaptive" / "async_adaptive.ptx"), fileText(folder / "maps" / "async_maps.ptx"),
            fileText(folder / "lights" / "async_lights.ptx"), fileText(folder / "lobes" / "async_lobes.ptx"),
            fileText(folder / "volumes" / "async_volumes.ptx"), fileText(folder / "dwa" / "async_dwa.ptx"),
            fileText(folder / "dwalobes" / "async_dwalobes.ptx"), fileText(folder / "extras" / "async_extras.ptx"),
            fileText(folder / "volumemaps" / "async_volumes.ptx")};
}

// card: the graphics card, CUDA's numbering (multi_device.h).
// lane: its place among the lanes (0 the first); XPU2_SIMULATE_CARD_THREADS narrows it as a smaller card would be.
std::unique_ptr<async::GpuLane> gpuLane(const Programs& p, std::function<void(unsigned, unsigned)> progress = {}, int card = 0,
                                        int lane = 0) {
    async::GpuOptions options;
    options.device = card;
    options.lane = lane;
    // Made on the node nearest the card, where there are several (multi_device.h).
    options.node = gpu::cardNode(card, lane);
    multi::OnNode near(options.node);
    if (const unsigned threads = multi::simulatedEntry("XPU2_SIMULATE_CARD_THREADS", size_t(lane)))
        options.launchThreads = std::min(options.launchThreads, threads);
    options.compileProgress = std::move(progress);
    options.mapsPtx = p.maps;
    options.lightsPtx = p.lights;
    options.lobesPtx = p.lobes;
    options.volumesPtx = p.volumes;
    options.volumeMapsPtx = p.volumeMaps;
    options.dwaPtx = p.dwa;
    options.dwaLobesPtx = p.dwaLobes;
    options.extrasPtx = p.extras;
    return std::make_unique<async::GpuLane>(p.uniform, p.material, p.chain, options);
}

// OptiX hands out compile tasks whether or not its disk cache holds a program, so whether it does is kept as a mark
// of our own: a file named for the programs' text and the graphics driver (a new driver empties OptiX's cache),
// left once they have compiled.
// It also says, inside, which programs and which driver it was for: a mark that is not this one tells why they are out of
// date (shadersCompiled).
struct ShaderStamp {
    std::uint64_t programs = 0, driver = 0;
    fs::path mark;
};
ShaderStamp shaderStamp(const Programs& p) {
    ShaderStamp stamp;
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* data, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(data)[i]) * 1099511628211ull;
    };
    for (const std::string* s : {&p.uniform, &p.material, &p.chain, &p.maps, &p.lights, &p.lobes, &p.volumes, &p.dwa, &p.dwaLobes, &p.extras, &p.volumeMaps}) mix(s->data(), s->size());
    // A test build's lower OptiX optimization (XPU2_OPTIX_LEVEL, async_gpu.h) is another program in OptiX's cache.
    if (const char* level = std::getenv("XPU2_OPTIX_LEVEL")) {
        const std::string l = level;
        mix(l.data(), l.size());
    }
    if (const char* levels = std::getenv("XPU2_OPTIX_LEVELS")) {
        const std::string l = std::string("levels ") + levels;
        mix(l.data(), l.size());
    }
    // So is a diagnostic build's with OptiX's exceptions (XPU2_OPTIX_EXCEPTIONS).
    if (std::getenv("XPU2_OPTIX_EXCEPTIONS")) mix("exceptions", 10);
    stamp.programs = h;
    wchar_t system[MAX_PATH] = {};
    GetSystemDirectoryW(system, MAX_PATH);
    WIN32_FILE_ATTRIBUTE_DATA driver{};
    if (GetFileAttributesExW((fs::path(system) / "nvcuda.dll").c_str(), GetFileExInfoStandard, &driver))
        mix(&driver.ftLastWriteTime, sizeof(driver.ftLastWriteTime)), mix(&driver.nFileSizeLow, sizeof(driver.nFileSizeLow));
    {
        const std::uint64_t programs = stamp.programs;
        stamp.driver = (std::uint64_t(driver.ftLastWriteTime.dwHighDateTime) << 32 | driver.ftLastWriteTime.dwLowDateTime) ^ driver.nFileSizeLow;
        stamp.programs = programs;
    }
    const char* local = std::getenv("LOCALAPPDATA");
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.compiled", (unsigned long long)h);
    stamp.mark = fs::u8path(local ? local : ".") / "MoonRayForModo" / "xpu2-shaders" / name;
    // XPU2_SHADER_MARKS: the marks kept in that folder instead (a test of a machine with none compiled, OptiX's own cache
    // left as it is).
    if (const char* marks = std::getenv("XPU2_SHADER_MARKS"); marks && *marks) stamp.mark = fs::u8path(marks) / name;
    return stamp;
}
fs::path shaderMark(const Programs& p) { return shaderStamp(p).mark; }

// A kind of graphics card, by its name: OptiX's cache holds the programs for each kind, cards of one kind sharing them.
// A simulated lane (XPU2_SIMULATE_CARDS) is the first card's kind.
std::string cardKind(int ordinal) {
    static const std::vector<gpu::CardInfo> infos = gpu::cardInfos();
    if (ordinal >= 0 && size_t(ordinal) < infos.size() && !infos[size_t(ordinal)].name.empty()) return infos[size_t(ordinal)].name;
    return infos.empty() || infos[0].name.empty() ? std::string("graphics card") : infos[0].name;
}

// The kinds of card a mark says the programs were compiled for: a line "card <name>" each, after the programs and
// driver. A mark from before the lines (one compile for the first card, and the others with it) is the first card's.
std::set<std::string> compiledKinds(const fs::path& mark) {
    std::set<std::string> kinds;
    std::ifstream file(mark);
    if (!file) return kinds;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("card ", 0) == 0 && line.size() > 5) kinds.insert(line.substr(5));
    }
    if (kinds.empty()) kinds.insert(cardKind(0));
    return kinds;
}

void markCompiled(const Programs& p, const std::set<std::string>& kinds) {
    std::error_code ignored;
    const ShaderStamp stamp = shaderStamp(p);
    fs::create_directories(stamp.mark.parent_path(), ignored);
    std::ofstream file(stamp.mark);
    file << "compiled\n" << stamp.programs << ' ' << stamp.driver << '\n';
    for (const std::string& kind : kinds) file << "card " << kind << '\n';
}

// The kinds of the machine's cards, switched on or not, that the mark does not hold: each needs compiling.
std::vector<std::pair<int, std::string>> uncompiledCards(const fs::path& mark, bool every = true) {
    const std::set<std::string> held = fs::exists(mark) ? compiledKinds(mark) : std::set<std::string>{};
    std::vector<std::pair<int, std::string>> out;
    std::set<std::string> listed;
    for (int card : multi::cardOrdinals(gpu::cardCount(), every)) {
        if (!gpu::supported(card)) continue;  // older than XPU2's programs can run on: never compiled for
        const std::string kind = cardKind(card);
        if (!held.count(kind) && listed.insert(kind).second) out.emplace_back(card, kind);
    }
    return out;
}

// --compile-shaders: the GPU programs into OptiX's disk cache, with progress as it goes.
// The shader compile's memory (asked 2026-11-07: "i dont want my computer to crash"). A map callable called from inside
// the volume march took OptiX's compile past 44 GB; with the map program built into the volume module instead, the whole
// compile peaked at 4.2 GB and took 8 minutes (RTX 3090, 2026-11-07). Before it begins: free RAM at least what it needs
// (CompileNeedGB, XPU2_COMPILE_NEED_GB another; XPU2_COMPILE_ANYWAY=1 skips the check), else a message and exit 3. While
// it runs: free RAM looked at each second, and under the floor (a twentieth of the machine's, at least 2 GB) the compile
// stops itself (exit 4) before Windows runs out; OptiX's cache keeps the modules it finished, so compiling again goes on
// from there. (Its tasks also wait while RAM is short: GpuLane::compileMemoryRoom.)
// Twice the measured peak, for drivers and cards that compile larger.
constexpr double CompileNeedGB = 8.0;
// Low memory (XPU2_COMPILE_LOW_MEMORY=1: one module at a time, async_gpu.h): what the largest module alone takes, with
// the same margin.
constexpr double CompileNeedLowGB = 6.0;
// A whole compile's peak (8.5 GB, 2026-11-27, RTX 3090): below it and the floor, a compile run on its own goes one module
// at a time (compileShaders).
constexpr double CompilePeakGB = 9.0;
class CompileGuard {
public:
    CompileGuard() = default;
    ~CompileGuard() {
        stop_ = true;
        if (watch_.joinable()) watch_.join();
    }
    // Whether there is room to begin; the watch started if so.
    bool room() {
        MEMORYSTATUSEX m = status();
        const double freeGB = gb(m.ullAvailPhys), totalGB = gb(m.ullTotalPhys);
        const char* low = std::getenv("XPU2_COMPILE_LOW_MEMORY");
        double need = low && low[0] == '1' ? CompileNeedLowGB : CompileNeedGB;
        if (const char* n = std::getenv("XPU2_COMPILE_NEED_GB")) need = std::max(1.0, std::atof(n));
        const bool anyway = std::getenv("XPU2_COMPILE_ANYWAY") && std::getenv("XPU2_COMPILE_ANYWAY")[0] == '1';
        floor_ = std::max(2.0, totalGB / 20.0);
        least_ = freeGB;
        if (freeGB < need && !anyway) {
            std::printf("MoonRay XPU2 shaders: not compiled: not enough free memory (%.1f GB free of %.1f GB; the compile needs about %.0f GB). "
                        "Close other programs and compile again.\n",
                        freeGB, totalGB, need);
            std::fflush(stdout);
            return false;
        }
        watch_ = std::thread([this] {
            while (!stop_) {
                const double f = gb(status().ullAvailPhys);
                if (f < least_) least_ = f;
                if (f < floor_) {
                    std::printf("MoonRay XPU2 shaders: stopped: memory ran low (%.1f GB free); the modules compiled so far are kept, "
                                "compile again with more memory free\n",
                                f);
                    std::fflush(stdout);
                    std::_Exit(4);
                }
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        });
        return true;
    }
    double peakGB() const {
        PROCESS_MEMORY_COUNTERS c{};
        c.cb = sizeof c;
        return K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c) ? gb(c.PeakPagefileUsage) : 0.0;
    }
    double leastFreeGB() const { return least_; }
private:
    static MEMORYSTATUSEX status() {
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        GlobalMemoryStatusEx(&m);
        return m;
    }
    static double gb(unsigned long long b) { return double(b) / double(1ull << 30); }
    std::thread watch_;
    std::atomic<bool> stop_{false};
    std::atomic<double> least_{0.0};
    double floor_ = 2.0;
};

// The machine's cards, each named, that are too old for XPU2's programs (gpu::supported); empty where none is.
std::string olderCards() {
    std::string names;
    for (int card = 0; card < gpu::cardCount(); ++card)
        if (!gpu::supported(card)) names += (names.empty() ? "" : ", ") + cardKind(card);
    return names;
}

int compileShaders(const fs::path& folder) {
    const auto began = Clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(Clock::now() - began).count(); };
    // Cards, but none XPU2's programs run on (a GTX 1080 Ti): nothing to compile, and the processor renders.
    if (gpu::cardCount() > 0 && !gpu::anySupported()) {
        std::cout << "MoonRay XPU2 shaders: not needed: " << olderCards()
                  << " is older than XPU2's GPU programs run on (an RTX 20 series card or newer); XPU2 renders on the processor"
                  << std::endl;
        return 0;
    }
    try {
        const Programs p = programs(folder);
        std::cout << "MoonRay XPU2 shaders: compiling (about an hour the first time; at once when OptiX's cache has them)"
                  << std::endl;
        double last = 0;
        auto progress = [&](unsigned done, unsigned waiting) {
            if (seconds() - last < 10) return;
            last = seconds();
            // The compile's memory too (its committed RAM now and at most), after the time: the kit reads the counts and
            // the seconds by their places (moonray_xpu2.py's _counts).
            PROCESS_MEMORY_COUNTERS m{};
            m.cb = sizeof m;
            const bool known = K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m);
            std::printf("MoonRay XPU2 shaders: %u compile tasks done, %u waiting, %.0f s, memory %.1f GB (at most %.1f GB)\n", done, waiting, last,
                        known ? double(m.PagefileUsage) / double(1ull << 30) : 0.0, known ? double(m.PeakPagefileUsage) / double(1ull << 30) : 0.0);
            std::fflush(stdout);
        };
        // Every kind of graphics card in the machine, switched on or not (multi_device.h), that the mark does not hold
        // yet: OptiX's cache holds the programs for each kind of card, so a card switched on later renders at once, and
        // a kind compiled before is not compiled again. Each kind is added to the mark as it is done.
        const fs::path mark = shaderMark(p);
        std::set<std::string> kinds = fs::exists(mark) ? compiledKinds(mark) : std::set<std::string>{};
        const auto missing = uncompiledCards(mark);
        if (missing.empty() && fs::exists(mark)) {
            std::printf("MoonRay XPU2 shaders: up to date for every graphics card\n");
            return 0;
        }
        // Run on its own (Compile XPU2 Shaders.cmd, or by hand: the kit says which itself): one module at a time where free
        // RAM is short of a whole compile's peak above the guard's floor, as the kit chooses (moonray_xpu2.py).
        if (!std::getenv("XPU2_COMPILE_LOW_MEMORY")) {
            MEMORYSTATUSEX m{};
            m.dwLength = sizeof m;
            if (GlobalMemoryStatusEx(&m)) {
                const double freeGB = double(m.ullAvailPhys) / double(1ull << 30), totalGB = double(m.ullTotalPhys) / double(1ull << 30);
                const bool low = freeGB < CompilePeakGB + std::max(2.0, totalGB / 20.0);
                _putenv_s("XPU2_COMPILE_LOW_MEMORY", low ? "1" : "0");
                std::printf("MoonRay XPU2 shaders: %.1f GB free of %.0f GB: %s\n", freeGB, totalGB,
                            low ? "one module at a time (low memory)" : "every module at once");
                std::fflush(stdout);
            }
        }
        // Memory (CompileGuard): not begun without the RAM it needs, stopped before the machine runs short.
        CompileGuard guard;
        if (!guard.room()) return 3;
        if (missing.empty()) {
            gpuLane(p, progress, 0);
            kinds.insert(cardKind(0));
        }
        for (const auto& [card, kind] : missing) {
            std::printf("MoonRay XPU2 shaders: graphics card %d (%s)\n", card, kind.c_str());
            std::fflush(stdout);
            gpuLane(p, progress, card);
            kinds.insert(kind);
            markCompiled(p, kinds);
        }
        markCompiled(p, kinds);
        std::printf("MoonRay XPU2 shaders: compiled in %.0f s (memory at most %.1f GB, the machine's least free %.1f GB)\n", seconds(),
                    guard.peakGB(), guard.leastFreeGB());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "MoonRay XPU2 shaders: " << e.what() << std::endl;
        return 1;
    }
}

// --list-devices: a line for each processor group (group, its number or simulated place, its processors, the
// processor's name) and each graphics card (card, CUDA's number or simulated lane, its UUID, its memory in bytes, its
// name), tab-separated. Simulated groups and lanes (XPU2_SIMULATE_GROUPS, XPU2_SIMULATE_CARDS) are listed as
// they render, so Device Management can be tried on a machine without them.
int listDevices() {
    const std::string cpu = multi::processorName();
    const bool simulatedGroups = multi::simulated("XPU2_SIMULATE_GROUPS") > 1;
    const auto& groups = multi::allGroups();
    for (size_t i = 0; i < groups.size(); ++i)
        std::printf("group\t%u\t%u\t%s\n", simulatedGroups ? unsigned(i) : unsigned(groups[i].number), groups[i].processors, cpu.c_str());
    const std::vector<gpu::CardInfo> cards = gpu::cardInfos();
    if (const unsigned n = multi::simulated("XPU2_SIMULATE_CARDS"); n > 1 && !cards.empty()) {
        for (unsigned k = 0; k < n; ++k)
            std::printf("card\t%u\t%s-%u\t%zu\t%s (simulated %u)\n", k, cards[0].uuid.c_str(), k, cards[0].bytes, cards[0].name.c_str(), k + 1);
    } else {
        for (size_t k = 0; k < cards.size(); ++k)
            std::printf("card\t%zu\t%s\t%zu\t%s\n", k, cards[k].uuid.c_str(), cards[k].bytes, cards[k].name.c_str());
    }
    std::fflush(stdout);
    return 0;
}

int shadersCompiled(const fs::path& folder) {
    if (gpu::cardCount() > 0 && !gpu::anySupported()) {
        std::cout << "MoonRay XPU2 shaders: not needed: " << olderCards() << " is too old for them; the processor renders" << std::endl;
        return 0;
    }
    try {
        const ShaderStamp stamp = shaderStamp(programs(folder));
        if (fs::exists(stamp.mark)) {
            // These programs and this driver, but a kind of card in the machine not compiled for (one added since):
            // out of date, naming it, and Compile XPU2 Shaders compiles that kind alone.
            const auto missing = uncompiledCards(stamp.mark);
            if (!missing.empty()) {
                std::string names;
                for (const auto& [card, kind] : missing) names += (names.empty() ? "" : ", ") + kind;
                std::cout << "MoonRay XPU2 shaders: out of date: new graphics card " << names << std::endl;
                return 4;
            }
            std::cout << "MoonRay XPU2 shaders: compiled" << std::endl;
            return 0;
        }
        // Not these, but compiled before: out of date (exit 4), and why, by the newest mark that says what it was for.
        std::error_code ignored;
        fs::path newest;
        fs::file_time_type when{};
        for (const auto& entry : fs::directory_iterator(stamp.mark.parent_path(), ignored)) {
            if (entry.path().extension() != ".compiled") continue;
            const auto written = entry.last_write_time(ignored);
            if (newest.empty() || written > when) {
                newest = entry.path();
                when = written;
            }
        }
        if (newest.empty()) {
            std::cout << "MoonRay XPU2 shaders: not compiled" << std::endl;
            return 3;
        }
        std::ifstream file(newest);
        std::string word;
        std::uint64_t oldPrograms = 0, oldDriver = 0;
        const bool said = bool(file >> word >> oldPrograms >> oldDriver);
        const char* why = !said ? "" : oldPrograms == stamp.programs ? ": new graphics driver" : oldDriver == stamp.driver ? ": XPU2 updated" : ": XPU2 and graphics driver updated";
        std::cout << "MoonRay XPU2 shaders: out of date" << why << std::endl;
        return 4;
    } catch (const std::exception& e) {
        std::cerr << "MoonRay XPU2 shaders: " << e.what() << std::endl;
        return 1;
    }
}

// Without a session, the kit's MoonRay renders the scene with the same arguments.
int passThrough(int argc, char** argv) {
    const char* moonray = std::getenv("MOONRAY_XPU2_MOONRAY");
    if (!moonray) {
        std::cerr << "MoonRay XPU2 renders previews only; MOONRAY_XPU2_MOONRAY names the MoonRay for the rest" << std::endl;
        return 2;
    }
    std::wstring command = L"\"" + fs::u8path(moonray).wstring() + L"\"";
    for (int i = 1; i < argc; ++i) command += L" \"" + fs::u8path(argv[i]).wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return 2;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return int(code);
}

struct Args {
    std::vector<std::string> scenes;
    unsigned threads = 0;
    std::string out;
};
Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "-in" && i + 1 < argc) a.scenes.push_back(argv[++i]);
        else if (k == "-threads" && i + 1 < argc) a.threads = unsigned(std::stoul(argv[++i]));
        else if (k == "-out" && i + 1 < argc) a.out = argv[++i];
        else if (k == "-exec_mode" && i + 1 < argc) ++i;
    }
    return a;
}

// The geometry's binary scene (RDLB) as the kit hands it over in shared memory, "modo-memory-rdlb:<length>:<name>":
// read as MoonRay reads the file (BinaryReader), without the gigabyte or so of a heavy scene's geometry going to the
// disk and back.
bool modoBinaryMemory(const std::string& ref) { return ref.rfind("modo-memory-rdlb:", 0) == 0; }
void readBinaryMemory(rdl::SceneContext& context, const std::string& ref) {
    const size_t start = 17, split = ref.find(':', start);
    if (split == std::string::npos) throw std::runtime_error("Invalid shared binary scene reference");
    const std::string count = ref.substr(start, split - start), name = ref.substr(split + 1);
    if (count.empty() || count.size() > 15 || count.find_first_not_of("0123456789") != std::string::npos ||
        name.rfind("Local\\MoonRayForModoScene_", 0) != 0 ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_\\") != std::string::npos)
        throw std::runtime_error("Invalid shared binary scene name");
    const auto size = std::stoull(count);
    if (size < 16 || size > (64ull << 30)) throw std::runtime_error("Shared binary scene of an invalid size");
    HANDLE mapping = OpenFileMappingA(FILE_MAP_READ, FALSE, name.c_str());
    if (!mapping) throw std::runtime_error("Shared binary scene unavailable");
    const auto* data = static_cast<const unsigned char*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size_t(size)));
    if (!data) {
        CloseHandle(mapping);
        throw std::runtime_error("Cannot map shared binary scene");
    }
    struct Held {
        HANDLE mapping;
        const void* data;
        ~Held() { UnmapViewOfFile(data); CloseHandle(mapping); }
    } held{mapping, data};
    // Two big-endian lengths, the manifest's and the payload's, then each (rdlb.py; BinaryReader::fromStream).
    auto length = [&](size_t at) { std::uint64_t v = 0; for (int k = 0; k < 8; ++k) v = (v << 8) | data[at + k]; return v; };
    const std::uint64_t manifest = length(0), payload = length(8);
    if (manifest > size - 16 || payload > size - 16 - manifest) throw std::runtime_error("Shared binary scene is truncated");
    rdl::BinaryReader(context).fromBytes(std::string(reinterpret_cast<const char*>(data) + 16, size_t(manifest)),
                                         std::string(reinterpret_cast<const char*>(data) + 16 + manifest, size_t(payload)));
}

// One file the kit names: a path, "modo-memory:<length>:<name>", text it holds in shared memory, or
// "modo-memory-rdlb:<length>:<name>", the geometry's binary scene held the same way.
void readInto(rdl::SceneContext& context, const std::string& name) {
    if (modoBinaryMemory(name)) readBinaryMemory(context, name);
    else if (modoSceneMemory(name)) rdl::AsciiReader(context).fromString(modoReadSceneMemory(name), "@modo-memory");
    else rdl::readSceneFromFile(name, context);
}

// The scene as the kit has handed it over, and what XPU2 makes of it: the canonical copy, the plan, the CPU's
// geometry. A scene is made again only when it has changed.
struct Scene {
    fs::path dso, staging;
    std::unique_ptr<rdl::SceneContext> source;
    std::unique_ptr<CanonicalSession> canonical;
    std::uint64_t epoch = 0, frames = 0;
    fs::path lastFolder;
    cpu::PlanView plan;
    std::unique_ptr<async::CpuScene> cpuScene;
    aov::DisplayFilters displayFilters;  // the scene's display filters, MoonRay's own (aov_display.h)
    bool changed = true;
    // The camera-only fast path (realtime): whether the changes since the last preparation are the camera's alone, and
    // the plan the last camera-only one was made from (the GPU's configuration alone goes again, GpuLane::updateCamera).
    bool cameraOnly = false;
    cpu::PlanView cameraFrom;
    // Whether the last preparation's changes were the camera's alone, even where the plan had to be made again for it
    // (geometry tessellated for the camera: "not the camera alone"): XPU2 RT (Rhea) then keeps its last picture to warp.
    bool cameraEdit = false;
    // XPU2 RT's drag steps (the session's, for each command): a camera move keeps geometry tessellated for the camera as
    // it is (cpu::updateCamera's keepCameraGeometry), the user's sea re-tessellated at every step otherwise (0.7 s each,
    // and phase one's picture stopped at its coarse stage). cameraGeometryStale: kept so since the last full preparation;
    // the next command not a drag's step tessellates it again for its camera (apply, prepare).
    bool keepCameraGeometry = false, cameraGeometryStale = false;
    // The plan the last placement-only one was made from (the card's instances, mesh records and lights go again,
    // GpuLane::updatePlacements).
    cpu::PlanView placedFrom;
    // This command's preparation was placement-only (items moved by their transforms, lights): Rhea draws it as it draws a
    // camera move (phase one from the store, ahead of the GPU), the user, 2026-11-29: Rhea "sluggish" for mesh transforms
    // against camera moves. Set by prepare, each command.
    bool placementEdit = false;
    // A placement-only edit's moved volumes whose baked grids are to be made again (cpu::placeVolume, deferred): made on
    // a worker while the frame renders with the old grids moved along, then swapped in (the render loop).
    std::vector<unsigned> pendingBakes;
    // The placement-only fast path (realtime): the plan of the last full preparation (basePlan), the render space its
    // meshes were prepared in (baseW2R), and where each of its geometries stood then (basePlaced); whether the changes
    // since are moves of geometries alone (placementOnly; the camera and the outputs' files besides, placementCamera,
    // outputsRenamed), and those moves (moved: node_xform then and now). The change flags stay up until the next full
    // preparation, as for the camera alone: each placement-only plan is made from the base, with every move since.
    cpu::PlanView basePlan;
    double baseW2R[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::map<std::string, rdl::Mat4d> basePlaced;
    // The geometries an instancer copies: moving one may move its copies (use_reference_xforms), read again whole.
    std::set<std::string> baseReferenced;
    bool placementOnly = false, placementCamera = false;
    std::map<std::string, std::pair<rdl::Mat4d, rdl::Mat4d>> moved;
    // A moved instancer's instances' transforms now (cpu::placeMoved's instancePlaces), and how many it had at the base.
    std::map<std::string, std::vector<rdl::Mat4d>> instancePlaces;
    std::map<std::string, size_t> baseInstances;
    // And the lights edited since the base plan (any of their settings), admitted again (cpu::updateLights).
    std::vector<const rdl::SceneObject*> editedLights;
    // Work for this thread while the next full preparation's plan and CPU scene are made on a worker (the session's first
    // GPU lane, which only the thread that feeds it may make: async::GpuLane): run once by that preparation, which then
    // clears it, and it must not throw. A preparation that makes no plan (no edit, the camera or placements alone) leaves
    // it set for the caller.
    std::function<void()> alongside;
    // All that was made of the scene let go, for it to be made again (texture overflow mode), its edits kept.
    void dropForOverflow() {
        cpuScene.reset();
        plan.reset();
        basePlan.reset();
        cameraFrom.reset();
        placedFrom.reset();
        coarse = coarseCamera = cameraOnly = placementOnly = false;
        changed = true;
    }
    // A full plan the placement-only fast path starts from (after a full preparation, or the full plan after a coarse
    // one): its render space, and where its meshes' geometries stand.
    void keepBase(const cpu::PlanView& full) {
        basePlan = full;
        std::memcpy(baseW2R, full->world2render, sizeof baseW2R);
        basePlaced.clear();
        baseReferenced.clear();
        baseInstances.clear();
        for (auto it = source->beginSceneObject(); it != source->endSceneObject(); ++it) {
            if (it->second->getSceneClass().getName() != "InstanceGeometry") continue;
            for (const rdl::SceneObject* r : it->second->get<rdl::SceneObjectVector>("references"))
                if (r) baseReferenced.insert(r->getName());
        }
        for (const auto& e : full->meshes) {
            if (e.owner.empty() || basePlaced.count(e.owner)) continue;
            if (!source->sceneObjectExists(e.owner)) continue;
            const rdl::SceneObject* o = source->getSceneObject(e.owner);
            basePlaced[e.owner] = o->get<rdl::Mat4d>("node_xform", rdl::TIMESTEP_BEGIN);
            if (e.ownerInstancer) baseInstances[e.owner] = o->get<rdl::Mat4dVector>("xform_list").size();
        }
    }
    // A moved instancer's instances' transforms as prepare makes them (InstanceGeometry by its xform_list, its reference's
    // node_xform first where use_reference_xforms, its own after), into instancePlaces; false where that is not how it
    // places them (another method, shutter transforms, velocities) or its count of instances is not the base's.
    bool instancesNow(const rdl::SceneObject& o, const rdl::Mat4d& now) {
        const auto& list = o.get<rdl::Mat4dVector>("xform_list");
        if (o.get<rdl::Int>("method") != 2 || !o.get<rdl::Mat4dVector>("xform_list_close").empty() ||
            !o.get<rdl::Vec3fVector>("velocities").empty() || list.size() != baseInstances[o.getName()]) {
            std::printf("MoonRay XPU2: not placements alone: %s places its instances otherwise\n", o.getName().c_str());
            return false;
        }
        const auto& refs = o.get<rdl::SceneObjectVector>("references");
        const auto& indices = o.get<rdl::IntVector>("ref_indices");
        const bool byReference = o.get<rdl::Bool>("use_reference_xforms");
        auto& places = instancePlaces[o.getName()];
        places.resize(list.size());
        for (size_t i = 0; i < list.size(); ++i) {
            rdl::Mat4d x = list[i];
            if (byReference) {
                int index = indices.size() == list.size() ? indices[i] : 0;
                if (index < 0 || index >= int(refs.size())) index = 0;
                if (refs.empty() || !refs[size_t(index)]) return false;
                x = refs[size_t(index)]->get<rdl::Mat4d>("node_xform", rdl::TIMESTEP_BEGIN) * x;
            }
            places[i] = x * now;
        }
        return true;
    }
    // Whether every change since the base plan is a geometry's node_xform alone or a light's (and the camera's, or
    // outputs' files), each geometry one of the base plan's, still at the shutter's open and close alike.
    bool onlyPlacementsDirty() {
        moved.clear();
        editedLights.clear();
        instancePlaces.clear();
        placementCamera = outputsRenamed = false;
        const rdl::SceneObject* camera = source->getSceneVariables().get(rdl::SceneVariables::sCamera);
        for (auto it = source->beginSceneObject(); it != source->endSceneObject(); ++it) {
            const rdl::SceneObject* o = it->second;
            if (!o->isDirty()) continue;
            if (o == camera) {
                placementCamera = true;
                continue;
            }
            if (o->isA<rdl::RenderOutput>()) {
                outputsRenamed = true;
                continue;
            }
            if (o->isA<rdl::Light>()) {
                editedLights.push_back(o);
                continue;
            }
            if (baseReferenced.count(o->getName())) {
                std::printf("MoonRay XPU2: not placements alone: %s is an instancer's reference\n", o->getName().c_str());
                return false;
            }
            const auto held = basePlaced.find(o->getName());
            if (held == basePlaced.end()) {
                std::printf("MoonRay XPU2: not placements alone: %s changed\n", o->getName().c_str());
                return false;
            }
            const auto& cls = o->getSceneClass();
            // An instancer of the base plan's (its shared instances') may have its instances' transforms changed too.
            const bool instancer = baseInstances.count(o->getName()) > 0;
            for (auto a = cls.beginAttributes(); a != cls.endAttributes(); ++a) {
                if ((*a)->getName() == "node_xform" || (instancer && (*a)->getName() == "xform_list") || !o->isAttributeSet(*a)) continue;
                std::printf("MoonRay XPU2: not placements alone: %s's %s changed\n", o->getName().c_str(), (*a)->getName().c_str());
                return false;
            }
            const rdl::Mat4d now = o->get<rdl::Mat4d>("node_xform", rdl::TIMESTEP_BEGIN);
            if (!(o->get<rdl::Mat4d>("node_xform", rdl::TIMESTEP_END) == now)) {
                std::printf("MoonRay XPU2: not placements alone: %s moves during the shutter\n", o->getName().c_str());
                return false;
            }
            moved[o->getName()] = {held->second, now};
            if (instancer && !instancesNow(*o, now)) return false;
        }
        return !moved.empty() || !editedLights.empty();
    }
    // The coarse first pass (coarse_geometry.h; XPU2_SESSION_COARSE_FIRST=0 leaves it out): a full preparation is made
    // coarse first, where that makes any mesh lighter (coarse), and the full plan from the same canonical frame
    // (frameHeld) by refine() while the coarse one renders. In realtime for the session's first preparation alone: the kit
    // has cut its geometry already, but a heavy scene's tessellation still kept its first picture back, and after it an
    // edit keeps what it can (a coarse pass again would make every mesh twice).
    bool coarseFirst = true, coarse = false;
    // The camera moved since the coarse plan's frame, before its full plan came: that plan, made from the frame, has the
    // camera as it was (the frame's picture would end there, whatever the view had come to).
    bool coarseCamera = false;
    std::function<void()> beforeFullPreparation;
    CanonicalView frameHeld;
    // Whether the scene's tessellation is heavy enough for a coarse first pass to bring its first picture on: its
    // subdivision surfaces' and displaced meshes' faces times their resolution squared (an adaptive mesh's as 4), two
    // triangles a quad, over two million. A scene whose preparation is its materials, textures and the reading of its
    // meshes would only prepare twice (a car: first picture 28.6 s to 31.0 s, the frame 30.8 s to 43.8 s).
    bool heavyTessellation() const {
        const rdl::SceneVariables& sv = source->getSceneVariables();
        const rdl::SceneObject* held = sv.get<rdl::SceneObject*>("layer");
        const rdl::Layer* layer = held ? held->asA<rdl::Layer>() : nullptr;
        const bool displacement = sv.get<rdl::Bool>("enable_displacement");
        auto displaced = [&](const rdl::Geometry* g, const std::string& part) {
            try {
                const int id = layer->getAssignmentId(g, part);
                return id >= 0 && layer->lookupDisplacement(id) != nullptr;
            } catch (...) {
                return false;
            }
        };
        double triangles = 0;
        for (auto it = source->beginSceneObject(); it != source->endSceneObject(); ++it) {
            const rdl::SceneObject& o = *it->second;
            if (o.getSceneClass().getName() != "RdlMeshGeometry") continue;
            bool heavy = o.get<rdl::Bool>("is_subd");
            if (!heavy && displacement && layer) {
                const rdl::Geometry* g = o.asA<rdl::Geometry>();
                heavy = displaced(g, "");
                for (const auto& part : o.get<rdl::StringVector>("part_list"))
                    if (!heavy) heavy = displaced(g, part);
            }
            if (!heavy) continue;
            const double r = o.get<rdl::Float>("adaptive_error") > 0.0f ? 4.0 : std::max(1.0, double(o.get<rdl::Float>("mesh_resolution")));
            triangles += double(o.get<rdl::IntVector>("face_vertex_count").size()) * r * r * 2.0;
            if (triangles > 2e6) return true;
        }
        return false;
    }
    // The kit's texture needs (texture_density.py: the UserData /modo/xpu2/texture_density, paths and sides), handed to
    // texture overflow mode (host_texture.h setNeeds); none where the scene has none.
    void readTextureNeeds() const {
        std::vector<std::string> paths;
        std::vector<int> sides;
        try {
            if (source && source->sceneObjectExists("/modo/xpu2/texture_density")) {
                const rdl::SceneObject* o = source->getSceneObject("/modo/xpu2/texture_density");
                for (const auto& path : o->get<rdl::StringVector>("string_values")) paths.push_back(path);
                for (const int side : o->get<rdl::IntVector>("int_values")) sides.push_back(side);
            }
        } catch (...) {
            paths.clear();
        }
        texture::setNeeds(paths, sides);
    }
    // Whether the kit asks for realtime (the generations' UserData, its ninth value), read before the plan is made.
    bool realtimeAsked() const {
        if (!source || !source->sceneObjectExists("/modo/xpu2/generations")) return false;
        try {
            const rdl::SceneObject* o = source->getSceneObject("/modo/xpu2/generations");
            const auto& v = o->get<rdl::FloatVector>("float_values_0");
            return v.size() >= 9 && v[8] != 0.0f;
        } catch (...) {
            return false;
        }
    }
    // Whether every object edited since the last full preparation is the camera the scene renders through (the source's
    // objects stay dirty until a full preparation has taken them into the canonical copy and commits them).
    // Render outputs may be edited too (outputsRenamed): the kit names each preview's files anew, so every edit of a
    // realtime preview moved the camera and renamed its outputs, none was the camera's alone, and each prepared the whole
    // scene again. Whether only their files changed is told by their plan made again (sameButFiles), not by what rdl
    // says changed: that is since its last update(), which nothing here calls, so every attribute ever set.
    bool onlyCameraDirty() {
        const rdl::SceneObject* camera = source->getSceneVariables().get(rdl::SceneVariables::sCamera);
        bool cameraDirty = false;
        outputsRenamed = false;
        for (auto it = source->beginSceneObject(); it != source->endSceneObject(); ++it) {
            if (!it->second->isDirty()) continue;
            if (it->second == camera) {
                cameraDirty = true;
                continue;
            }
            if (!it->second->isA<rdl::RenderOutput>()) {
                std::printf("MoonRay XPU2: not the camera alone: %s changed\n", it->second->getName().c_str());
                return false;
            }
            outputsRenamed = true;
        }
        // Outputs renamed alone (a preview sent again as it was) are taken the same way.
        return cameraDirty || outputsRenamed;
    }
    // Two outputs the same but for the files they go to and the scene objects they came from.
    static bool sameOutput(const aov::Output& a, const aov::Output& b) {
        return a.name == b.name && a.result == b.result && a.channels == b.channels && a.schema == b.schema && a.entry == b.entry &&
               a.displayFilter == b.displayFilter && a.lpePrefixFlags == b.lpePrefixFlags && a.stateAov == b.stateAov && a.filter == b.filter &&
               a.half == b.half && a.compression == b.compression && a.compressionLevel == b.compressionLevel && a.part == b.part &&
               a.cryptoCategory == b.cryptoCategory && a.cryptoLayers == b.cryptoLayers &&
               std::equal(std::begin(a.cryptoExtra), std::end(a.cryptoExtra), std::begin(b.cryptoExtra)) &&
               a.cryptoReflected == b.cryptoReflected && a.cryptoRefracted == b.cryptoRefracted && a.metadata == b.metadata &&
               a.metadataName == b.metadataName && a.metadataNames == b.metadataNames && a.metadataTypes == b.metadataTypes &&
               a.metadataValues == b.metadataValues;
    }
    // Two plans of the outputs the same but for their files' names: the same files, images, entries, channels, labels
    // and expressions, so that what the scene's plan took of the one holds for the other.
    static bool sameButFiles(const aov::Plan& a, const aov::Plan& b) {
        if (a.files.size() != b.files.size() || a.all.size() != b.all.size() || a.entries.size() != b.entries.size() ||
            a.channels != b.channels || a.closestCount != b.closestCount || a.types != b.types || a.materials.size() != b.materials.size() ||
            a.materialSchemas != b.materialSchemas || a.materialExpressions != b.materialExpressions || a.labelLists != b.labelLists ||
            a.lobeLabels != b.lobeLabels || a.materialLabels != b.materialLabels || a.geomLabels != b.geomLabels || a.prims != b.prims ||
            a.lpeLabelNames != b.lpeLabelNames || a.lpe != b.lpe || a.lpeValid != b.lpeValid || a.lpeStates != b.lpeStates ||
            a.lpeLabels != b.lpeLabels || a.lpeStride != b.lpeStride || a.lpeWords != b.lpeWords || a.lpeCamera != b.lpeCamera ||
            a.wireframe != b.wireframe || a.motion != b.motion || a.weight != b.weight || a.heatMap != b.heatMap || a.beautyAux != b.beautyAux ||
            a.alphaAux != b.alphaAux || a.cryptomatte != b.cryptomatte || a.deep != b.deep || a.resumable != b.resumable ||
            a.checkpoint != b.checkpoint || a.resume != b.resume || a.displayFilters != b.displayFilters ||
            !std::equal(std::begin(a.aperture), std::end(a.aperture), std::begin(b.aperture)) ||
            !std::equal(std::begin(a.region), std::end(a.region), std::begin(b.region)))
            return false;
        for (size_t i = 0; i < a.entries.size(); ++i)
            if (std::memcmp(&a.entries[i], &b.entries[i], sizeof a.entries[i]) != 0) return false;
        for (size_t i = 0; i < a.files.size(); ++i) {
            if (a.files[i].images.size() != b.files[i].images.size()) return false;
            for (size_t j = 0; j < a.files[i].images.size(); ++j) {
                const auto &x = a.files[i].images[j], &y = b.files[i].images[j];
                if (x.part != y.part || x.outputs.size() != y.outputs.size()) return false;
                for (size_t k = 0; k < x.outputs.size(); ++k)
                    if (!sameOutput(x.outputs[k], y.outputs[k])) return false;
            }
        }
        return true;
    }
    bool outputsRenamed = false;

    void load(const std::vector<std::string>& files) {
        cpuScene.reset();
        plan.reset();
        canonical.reset();
        cameraOnly = false;  // a whole scene: no camera-alone edit carried over (cameraEdit)
        source = std::make_unique<rdl::SceneContext>();
        source->setProxyModeEnabled(true);
        source->setDsoPath(dso.string());
        for (const auto& f : files) readInto(*source, f);
        canonical.reset(new CanonicalSession(dso.string(), {3301, 0, 0, 0}));
        // The scene indexer's classification of every object (entity_classes.h).
        canonical->classifier([](const rdl::SceneObject& o) {
            const classes::Class c = classes::classify(o);
            Decision d;
            d.support = c.support;
            d.evidence = c.reason;
            d.families = c.families;
            return d;
        });
        epoch = 0;
        changed = true;
    }
    void apply(const std::string& delta) {
        readInto(*source, delta);
        // An edit that changed nothing (the kit telling of the camera again where it stands: a drag's release, Modo telling
        // of a viewport's camera only once the mouse is let go): the scene as it was, prepared as it is, nothing forgotten
        // (Rhea's picture and its colours kept, its phase one finished and XPU2's frame fading in after it).
        bool any = false;
        for (auto it = source->beginSceneObject(); it != source->endSceneObject() && !any; ++it) any = it->second->isDirty();
        if (!any && plan && !changed) {
            // Geometry tessellated for the camera that a drag's steps kept (keepCameraGeometry): tessellated again for the
            // camera where the drag left it, as a camera edit (Rhea's store kept).
            if (cameraGeometryStale && !keepCameraGeometry) {
                std::printf("MoonRay XPU2: the geometry tessellated for the camera made again where the drag left it\n");
                changed = cameraOnly = true;
                return;
            }
            std::printf("MoonRay XPU2: an edit that changed nothing: the scene as it was\n");
            return;
        }
        changed = true;
        cameraOnly = plan && onlyCameraDirty();
        placementOnly = !cameraOnly && basePlan && !coarse && onlyPlacementsDirty();
    }
    // The plan for the scene as it stands; refusals throw cpu::Unsupported.
    void prepare() {
        placementEdit = false;
        if (!changed) return;
        cameraEdit = cameraOnly;
        cameraFrom.reset();
        placedFrom.reset();
        pendingBakes.clear();
        // A camera-only edit: the plan as it was with its camera, render space and render origin made again
        // (cpu::updateCamera), the CPU's Embree scenes taken over; no canonical copy, no plan, until a full preparation.
        if (cameraOnly && plan && cpuScene) {
            const auto began = std::chrono::steady_clock::now();
            auto next = std::make_shared<cpu::Plan>(*plan);
            bool renamed = true;
            if (outputsRenamed && next->aovs) {
                // The outputs' plan made again for their files' new names, taken where it is the same in all else.
                try {
                    auto outputs = aov::buildPlan(*source);
                    renamed = sameButFiles(*outputs, *next->aovs);
                    if (renamed) next->aovs = outputs;
                } catch (...) {
                    renamed = false;
                }
            }
            std::string refused;
            // A drag's step (keepCameraGeometry): geometry tessellated for the camera kept as it is, made again later.
            const bool keep = keepCameraGeometry && next->cameraDependent;
            const bool moved = renamed && cpu::updateCamera(*next, *source, &refused, keep);
            if (!moved)
                std::printf("MoonRay XPU2: not the camera alone: %s\n",
                            renamed ? ("the plan cannot take a camera alone: " + refused).c_str() : "the outputs changed besides their files");
            if (moved) {
                cameraFrom = plan;
                plan = next;
                cpuScene = std::make_unique<async::CpuScene>(plan, std::move(*cpuScene));
                changed = cameraOnly = false;
                if (keep) cameraGeometryStale = true;
                if (coarse) coarseCamera = true;
                std::printf("MoonRay XPU2: the camera alone changed: prepared in %.1f ms%s\n",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() * 1000.0,
                            keep ? " (the geometry tessellated for the camera kept for the drag)" : "");
                return;
            }
        }
        // A placement-only edit: the base plan with each moved geometry's meshes placed anew (cpu::placeMoved), and the
        // camera and outputs' files as they now are; its CPU scene made again, the card's meshes kept (GpuLane::prepare
        // takes over each mesh's structure by its data).
        if (placementOnly && basePlan && !coarse) {
            const auto began = std::chrono::steady_clock::now();
            auto next = std::make_shared<cpu::Plan>(*basePlan);
            std::string why;
            bool ok = !placementCamera || cpu::updateCamera(*next, *source);
            if (!ok) why = "the plan cannot take the camera";
            if (ok && outputsRenamed && next->aovs) {
                try {
                    auto outputs = aov::buildPlan(*source);
                    ok = sameButFiles(*outputs, *next->aovs);
                    if (ok) next->aovs = outputs;
                } catch (...) {
                    ok = false;
                }
                if (!ok) why = "the outputs changed besides their files";
            }
            if (ok) ok = cpu::placeMoved(*next, moved, instancePlaces, baseW2R, why, &pendingBakes);
            if (ok) ok = cpu::updateLights(*next, *source, editedLights, why);
            if (ok) {
                placedFrom = plan;
                plan = next;
                // The CPU's Embree scenes taken over where no mesh is placed otherwise (lights alone, or the moves undone),
                // or with the moved meshes' transforms set (two levels) or their geometries made again.
                const auto planned = std::chrono::steady_clock::now();
                std::vector<unsigned> replaced;
                const char* embree = "made whole";
                unsigned movedAlone = 0, remade = 0;
                if (cpuScene && cpuScene->plan && async::CpuScene::sameGeometry(*cpuScene->plan, *plan)) {
                    cpuScene = std::make_unique<async::CpuScene>(plan, std::move(*cpuScene));
                    embree = "kept";
                } else if (cpuScene && cpuScene->plan && async::CpuScene::replacedMeshes(*cpuScene->plan, *plan, replaced)) {
                    cpuScene = std::make_unique<async::CpuScene>(plan, std::move(*cpuScene), replaced);
                    movedAlone = cpuScene->moved;
                    remade = cpuScene->remade;
                    embree = "taken over";
                } else
                    cpuScene = std::make_unique<async::CpuScene>(plan);
                std::printf("MoonRay XPU2: the CPU's scene %s (%u geometries moved by their transforms, %u made again) in %.1f ms\n", embree,
                            movedAlone, remade, std::chrono::duration<double>(std::chrono::steady_clock::now() - planned).count() * 1000.0);
                changed = placementOnly = cameraOnly = false;
                placementEdit = true;
                std::printf("MoonRay XPU2: placements and lights alone changed (%zu geometries, %zu lights): prepared in %.1f ms\n",
                            moved.size(), editedLights.size(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() * 1000.0);
                return;
            }
            std::printf("MoonRay XPU2: not placements alone: %s\n", why.c_str());
        }
        placementOnly = false;
        cameraOnly = false;
        // The full plan being made reads the canonical copy, which this changes: it first, for this to keep what it can.
        if (beforeFullPreparation) beforeFullPreparation();
        coarseCamera = false;
        ++epoch;
        const fs::path folder = staging / ("frame-" + std::to_string(++frames));
        const auto began = std::chrono::steady_clock::now();
        auto seconds = [](std::chrono::steady_clock::time_point from) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        };
        auto frame = canonical->prepare(*source, folder, {3301, epoch, epoch, epoch});
        const double canonicalSeconds = seconds(began);
        logClasses(*frame->routing);
        // The outputs in the order the scene declared them (the canonical copy holds them by name).
        aov::outputOrder().clear();
        for (const rdl::RenderOutput* ro : source->getAllRenderOutputs()) aov::outputOrder().push_back(ro->getName());
        std::unique_ptr<async::CpuScene> madeAlongside;  // the CPU's scene the worker made (alongside), if it did
        double madeAlongsideSeconds = 0;
        try {
            cpu::Limits limits;
            limits.bytes = geometryBudget();
            limits.gpuBytes = gpuGeometryBudget();
            limits.coarse = coarseFirst && (!realtimeAsked() || !plan) && heavyTessellation();
            if (alongside) {
                // The plan, and the CPU's scene where there is none to take over, on a worker from the canonical replica (as
                // the full plan behind a coarse first pass is: refine), while this thread does its own work. The canonical
                // copy answers on this thread alone (inspectPrepared's check is made here). What the plan leaves in its
                // thread's own state comes back with it: the outputs' order goes in, the scene's shutter times out.
                const std::function<void()> work = std::move(alongside);
                alongside = nullptr;
                const cpu::PlanView previous = plan;
                const bool whole = !cpuScene;
                plan = canonical->inspectPrepared(frame, [&](const rdl::SceneContext& replica, CanonicalView exact) {
                    cpu::PlanView made;
                    std::exception_ptr failed;
                    cpu::TimeRescale shutter;
                    const std::vector<std::string> order = aov::outputOrder();
                    std::thread worker([&] {
                        try {
                            aov::outputOrder() = order;
                            made = cpu::prepare(replica, exact, previous, limits, assetRoot(), cpu::Domain::SurfaceTextures, true, true);
                            shutter = cpu::sceneTimeRescale;
                            if (whole) {
                                const auto sceneBegan = std::chrono::steady_clock::now();
                                madeAlongside = std::make_unique<async::CpuScene>(made);
                                madeAlongsideSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - sceneBegan).count();
                            }
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    });
                    try {
                        work();
                    } catch (...) {
                        worker.join();
                        throw;
                    }
                    worker.join();
                    if (failed) std::rethrow_exception(failed);
                    cpu::sceneTimeRescale = shutter;
                    return made;
                });
            } else
                plan = cpu::prepare(*canonical, frame, plan, limits, assetRoot(), cpu::Domain::SurfaceTextures, true, true);
            coarse = limits.coarse && plan->coarsened > 0;
            frameHeld = frame;
        } catch (...) {
            canonical->reject(frame);
            logPreparation("preparation stopped", canonicalSeconds, -1);
            throw;
        }
        cpu::need(canonical->acknowledge(frame) && canonical->publish(frame), "Canonical publish");
        // The source's edits are in the canonical copy now: clean, so that the next preparation reads only what is
        // edited after it (and a camera-only edit is told from the rest).
        source->commitAllChanges();
        const auto planned = std::chrono::steady_clock::now();
        // The CPU's Embree scenes kept where no mesh changed (a camera, a light, a material edited), or taken over with
        // the changed meshes alone made again (a mesh edited: in two levels, its own tree alone is built).
        {
            const auto cpuBegan = std::chrono::steady_clock::now();
            std::vector<unsigned> replaced;
            if (madeAlongside) {
                cpuScene = std::move(madeAlongside);
                std::printf("MoonRay XPU2: the CPU's scene made whole in %.2f s (beside the GPU lane)\n", madeAlongsideSeconds);
            } else if (cpuScene && cpuScene->plan && async::CpuScene::sameGeometry(*cpuScene->plan, *plan))
                cpuScene = std::make_unique<async::CpuScene>(plan, std::move(*cpuScene));
            else if (cpuScene && cpuScene->plan && async::CpuScene::replacedMeshes(*cpuScene->plan, *plan, replaced)) {
                cpuScene = std::make_unique<async::CpuScene>(plan, std::move(*cpuScene), replaced);
                cpuScene->prune();
                std::printf("MoonRay XPU2: the CPU's scene taken over (%u geometries moved by their transforms, %u made again) in %.1f ms\n",
                            cpuScene->moved, cpuScene->remade,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - cpuBegan).count() * 1000.0);
            } else {
                cpuScene = std::make_unique<async::CpuScene>(plan);
                std::printf("MoonRay XPU2: the CPU's scene made whole in %.2f s\n",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - cpuBegan).count());
            }
        }
        // Where the preparation's time went: the canonical copy, the plan by its stages (cpu::prepLaps), the CPU's scene.
        logPreparation("prepared", canonicalSeconds, seconds(planned));
        {const auto& c = cpu::geometryCacheCounts();
            if (c.reused || c.saved)
                std::printf("MoonRay XPU2: tessellation cache: %u meshes reused (%zu MB read), %u saved\n", c.reused.load(), c.reusedBytes.load() >> 20, c.saved.load());}
        std::printf("MoonRay XPU2: geometry: %zu MB of positions and triangles, of a %zu MB budget; the GPU holds %zu MB of a %zu MB budget, %u meshes left to the CPU\n",
                    plan->bytes >> 20, geometryBudget() >> 20, plan->gpuBytes >> 20, gpuGeometryBudget() == ~size_t(0) ? size_t(0) : gpuGeometryBudget() >> 20, plan->cpuOnlyMeshes);
        const auto& subd = cpu::subdTimes();
        if (subd.meshes)
            std::printf("MoonRay XPU2: tessellation: %lld meshes (MoonRay's subdivision and PolyMesh) in %.2f s; displacement %lld vertices, "
                        "%.2f s over %lld threads, spanning %.2f s\n",
                        (long long)subd.meshes, double(subd.tessellateNs) * 1e-9, (long long)subd.displaceCalls, double(subd.displaceNs) * 1e-9,
                        (long long)subd.threads, double(subd.last - subd.first) * 1e-9);
        prepareDisplayFilters();
        std::error_code ignored;
        if (!lastFolder.empty()) fs::remove_all(lastFolder, ignored);
        lastFolder = folder;
        changed = false;
        cameraGeometryStale = false;  // tessellated for the camera as it now is
        if (!coarse) keepBase(plan);
        else basePlan.reset();
    }
    // The display filters of the plan's outputs (aov_display.h), which they point into: made again with each plan, a
    // coarse first pass's full plan too (its own outputs; the coarse plan's are let go with it).
    void prepareDisplayFilters() {
        displayFilters = aov::DisplayFilters();
        if (plan->aovs && !plan->aovs->displayFilters.empty())
            displayFilters.prepare(canonical->replica(), *plan->aovs, dso.string(), plan->width, plan->height);
    }
    // The full plan after a coarse one (the coarse first pass): from the same canonical frame, the coarse plan's
    // materials, textures and lights taken over (its coarse meshes never are), and its CPU scene. On a thread of its own,
    // from the canonical replica (replica, taken on this thread, the canonical copy's own), while the coarse plan renders
    // on this one, where the GPU lane's context is.
    // fullDetail (visibility_first.h): a coarse plan of its own first, those geometries at full detail and the rest the
    // coarse plan's stand-ins, the full plan after it from that one.
    static std::pair<cpu::PlanView, std::unique_ptr<async::CpuScene>> refine(const rdl::SceneContext& replica, CanonicalView frame,
                                                                             cpu::PlanView coarsePlan,
                                                                             std::shared_ptr<const std::set<std::string>> fullDetail = nullptr,
                                                                             std::shared_ptr<const std::atomic<bool>> cancel = nullptr) {
        cpu::Limits limits;
        limits.bytes = geometryBudget();
        limits.gpuBytes = gpuGeometryBudget();
        limits.cancel = cancel;
        if (fullDetail) {
            limits.coarse = true;
            limits.fullDetail = std::move(fullDetail);
        }
        auto full = cpu::prepare(replica, frame, coarsePlan, limits, assetRoot(), cpu::Domain::SurfaceTextures, true, true);
        if (cancel && cancel->load()) throw cpu::Cancelled{};  // its CPU scene not built for nothing
        return {full, std::make_unique<async::CpuScene>(full)};
    }
    // The classification's summary for the log: objects by class, the GPU families the scene's objects need on
    // each side, the objects that send the scene to MoonRay.
    static std::string familyNames(uint64_t families) {
        static const std::pair<uint64_t, const char*> names[] = {
            {classes::FamilyStructure, "structure"}, {classes::FamilyCamera, "camera"}, {classes::FamilyTriangles, "triangles"},
            {classes::FamilySubdivision, "subdivision"}, {classes::FamilyDisplacement, "displacement"}, {classes::FamilyCurves, "curves"},
            {classes::FamilyPoints, "points"}, {classes::FamilyInstances, "instances"}, {classes::FamilyMotion, "motion"},
            {classes::FamilyDwaBase, "DwaBase"}, {classes::FamilyLayers, "layers"}, {classes::FamilyHair, "hair"},
            {classes::FamilyGlitter, "glitter"}, {classes::FamilyToon, "toon"}, {classes::FamilySubsurface, "subsurface"},
            {classes::FamilyUsd, "USD"}, {classes::FamilySwitch, "switch"}, {classes::FamilyMapsProcedural, "procedural maps"},
            {classes::FamilyMapsImage, "image maps"}, {classes::FamilyMapsNormal, "normal maps"}, {classes::FamilyMapsProjection, "projections"},
            {classes::FamilyLights, "lights"}, {classes::FamilyLightTextures, "light textures"}, {classes::FamilyMeshLights, "mesh lights"},
            {classes::FamilyLightFilters, "light filters"}, {classes::FamilyVolumes, "volumes"}, {classes::FamilyVolumesMapped, "mapped volumes"},
            {classes::FamilyVdb, "VDB"}, {classes::FamilyVolumeEmission, "volume emission"}, {classes::FamilyCutouts, "cutouts"}};
        std::string out;
        for (const auto& [bit, name] : names)
            if (families & bit) out += (out.empty() ? "" : ", ") + std::string(name);
        return out.empty() ? "none" : out;
    }
    // The scene index and its routing for the log (the MoonRay Terminal): the objects it holds by kind, its
    // dependencies and memory, what the last edit touched; then each object's device, the GPU families the scene's
    // objects need on each side, and the objects that send the scene to MoonRay.
    static void logClasses(const Snapshot& s) {
        if (s.scene) {
            static const std::pair<ix::Kind, const char*> kinds[] = {
                {ix::Kind::Geometry, "geometry"}, {ix::Kind::Instance, "instances"}, {ix::Kind::Material, "materials"},
                {ix::Kind::Texture, "textures"}, {ix::Kind::Light, "lights"}, {ix::Kind::Environment, "environments"},
                {ix::Kind::Camera, "cameras"}, {ix::Kind::Volume, "volumes"}, {ix::Kind::Attribute, "attributes"},
                {ix::Kind::Auxiliary, "other"}};
            std::string held;
            size_t objects = 0;
            for (const auto& [kind, name] : kinds) {
                const size_t n = s.scene->kinds.count(kind) ? s.scene->kinds.at(kind).size() : 0;
                objects += n;
                if (n) held += (held.empty() ? "" : ", ") + std::to_string(n) + " " + name;
            }
            std::printf("MoonRay XPU2 scene index: revision %llu, %zu objects (%s), %zu dependencies, %.1f MB held\n",
                        (unsigned long long)s.scene->revision, objects, held.empty() ? "none" : held.c_str(), s.scene->edgeCount,
                        double(s.scene->residentBytes) / (1 << 20));
            const auto& c = s.scene->changes;
            if (!c.direct.empty() || !c.removed.empty())
                std::printf("MoonRay XPU2 scene index: this edit: %zu objects changed, %zu more affected through them, %zu removed; %zu buffers (%.1f MB) prepared\n",
                            c.direct.size(), c.affected.size(), c.removed.size(), c.preparedBuffers, double(c.preparedBytes) / (1 << 20));
        }
        size_t counts[3] = {0, 0, 0};
        uint64_t gpu = 0, cpuOnly = 0;
        std::vector<std::string> fallbacks;
        for (auto it = s.decisions.begin(); it != s.decisions.end(); ++it) {
            const Decision& d = it->second;
            ++counts[static_cast<unsigned>(d.support)];
            if (d.support == Support::Both) gpu |= d.families;
            if (d.support == Support::Cpu) cpuOnly |= d.families & ~classes::GpuFamilies;
            if (d.support == Support::Fallback && fallbacks.size() < 4) fallbacks.push_back(d.evidence);
        }
        sceneHasCpuAloneObjects = counts[1] > 0;
        std::printf("MoonRay XPU2 routing: %zu objects on either device, %zu on the CPU alone, %zu MoonRay's; %s\n", counts[2], counts[1], counts[0],
                    s.mode == Mode::Fallback ? "the scene goes to MoonRay" : s.mode == Mode::NativeCpu ? "rendered on the CPU" : "rendered on the CPU and GPU");
        std::printf("MoonRay XPU2 routing: the GPU runs %s\n", familyNames(gpu).c_str());
        if (cpuOnly) std::printf("MoonRay XPU2 routing: the CPU alone runs %s\n", familyNames(cpuOnly).c_str());
        for (const auto& f : fallbacks) std::printf("MoonRay XPU2 routing: MoonRay's: %s\n", f.c_str());
        std::fflush(stdout);
    }
    // Textures anywhere on the system drive (the asset root bounds what a texture path may be).
    static fs::path assetRoot() {
        const char* drive = std::getenv("SystemDrive");
        return fs::u8path(std::string(drive ? drive : "C:") + "\\");
    }
};

// What the frame writes when it ends: the scene's render outputs (aov_plan.h, aov_write.h), as MoonRay writes them.
// What XPU2 does not make yet leaves the scene to MoonRay.
void checkOutputs(const aov::Plan& plan, bool gpu, bool volumes) {
    // Deep outputs (aov_deep.h, aov_deep_write.h): hard surfaces' beauty and alpha, up to three deep IDs, files of deep
    // outputs alone; a scene with volumes is left to MoonRay, whose deep volume segments XPU2 does not make.
    if (plan.deep) {
        cpu::need(plan.deepRefused.empty(), plan.deepRefused + " is not rendered by XPU2 yet");
        cpu::need(plan.deepIds.size() <= 3, "Deep output with more than three deep ID attributes is not rendered by XPU2 yet");
        cpu::need(!volumes, "Deep output of a scene with volumes is not rendered by XPU2 yet (deep volume segments)");
        for (const aov::File& f : plan.files) {
            bool mixed = false;
            aov::deepFile(f, mixed);
            cpu::need(!mixed, f.name + " has a mixture of deep and non-deep images");
        }
    }
    // Checkpoints and resume: a frame by sampling generations saves its films and where its generations stood between two
    // of them (async::ResumeState, saveGenerations); a uniform frame goes in stages of samples (stagedFrame). Either is
    // saved beside its checkpoint files and read back by a render taken up. MoonRay's own saves are not read (they say
    // which samples a tile holds, progressCheckpointTileSamples, not XPU2's film): such a render begins anew, and says so.
    (void)plan;
}

// A checkpoint render's saves (Safe Denoising), on a thread of their own so that the render goes on meanwhile: each the
// frame so far, written to its files' checkpoint names, each file reported as MoonRay reports it ("Wrote: <path>"),
// which the kit follows. A save asked for while one is being written is let go: the next one is soon.
class Checkpoints {
public:
    Checkpoints() : thread_([this] { loop(); }) {}
    ~Checkpoints() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }
    // Before a frame: the plan and display filters its saves use. The plan held: a coarse first pass's, given before it,
    // was let go once the full plan took its place, and the saves read its outputs after they were freed (nothing saved,
    // "basic_string::_M_create", or a crash at the first checkpoint, one render in five).
    void frame(std::shared_ptr<const aov::Plan> plan, aov::DisplayFilters* filters, unsigned width, unsigned height) {
        wait();
        std::lock_guard<std::mutex> lock(mutex_);
        plan_ = std::move(plan);
        filters_ = filters;
        width_ = width;
        height_ = height;
    }
    // first: written before the save's files (a resumable checkpoint's state), so that their "Wrote:" lines mean it is whole.
    void save(async::RenderResult&& sofar, std::function<void()> first = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (busy_ || !plan_) return;
        pending_ = std::move(sofar);
        first_ = std::move(first);
        busy_ = true;
        wake_.notify_all();
    }
    // Returns once no save is being written (before a frame's own files, or another scene).
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return !busy_; });
    }

private:
    void loop() {
        for (;;) {
            async::RenderResult r;
            std::function<void()> first;
            std::shared_ptr<const aov::Plan> plan;
            aov::DisplayFilters* filters;
            unsigned width, height;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || busy_; });
                if (stop_) return;
                r = std::move(pending_);
                first = std::move(first_);
                plan = plan_;
                filters = filters_;
                width = width_;
                height = height_;
            }
            try {
                if (first) first();
                if (filters && !filters->empty()) {
                    std::vector<std::vector<float>> filtered;
                    filters->run(*plan, r, filtered);
                    size_t k = 0;
                    for (const aov::Output* out : plan->all)
                        if (out->result == aov::ResultDisplayFilter && k < filtered.size()) r.displayFilters[out->name] = std::move(filtered[k++]);
                }
                std::vector<std::string> warnings;
                const std::string error = aov::writeOutputs(*plan, r, width, height, warnings, true, [](const std::string& name) {
                    std::printf("Wrote: %s\n", name.c_str());
                    std::fflush(stdout);
                });
                if (!error.empty()) std::printf("MoonRay XPU2: checkpoint not saved: %s\n", error.c_str());
            } catch (const std::exception& e) {
                std::printf("MoonRay XPU2: checkpoint not saved: %s\n", e.what());
            }
            std::fflush(stdout);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_ = false;
            }
            done_.notify_all();
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    bool stop_ = false, busy_ = false;
    async::RenderResult pending_;
    std::function<void()> first_;
    std::shared_ptr<const aov::Plan> plan_;
    aov::DisplayFilters* filters_ = nullptr;
    unsigned width_ = 0, height_ = 0;
    std::thread thread_;
};

// A checkpoint render's film (checkpoint_active, resume_render): the frame rendered in stages of sample indices, each
// stage every pixel's samples [first, first + count) as Rhizome's shares render them (RenderOptions::share), merged here
// by each output's filter (async::mergeAovPixel). After every stage the film holds exactly the first `done` samples of
// every pixel, so a save says which samples it holds, and a render taken up from it renders the rest: the samples
// are defined by their identity, so the frame is the one an uninterrupted render makes. Saved beside the checkpoint
// files as <checkpoint file>.xpu2resume.
struct StagedFilm {
    aov::Tables tables;
    U32 width = 0, height = 0, spp = 0, done = 0;
    size_t pixels = 0;
    std::vector<double> sums, odd, aovs;
    std::vector<float> depths;
    std::vector<U32> counts;
    std::shared_ptr<aov::CryptoBuffer> crypto;
    bool multiPresence = false;

    static constexpr uint32_t Magic = 0x53523258u;  // "X2RS"
    static constexpr uint32_t Version = 1;

    void init(const async::Renderer& r, const cpu::Plan& plan) {
        tables = r.aovTables();
        width = plan.width, height = plan.height, done = 0;
        spp = plan.spp;
        for (unsigned s : plan.pixelSamples) spp = std::max<U32>(spp, s);
        pixels = size_t(width) * height;
        sums.assign(pixels * 4, 0.0);
        counts.assign(pixels, 0u);
        odd.clear(), aovs.clear(), depths.clear();
        if (plan.aovs && (plan.aovs->beautyAux || plan.aovs->alphaAux)) odd.assign(pixels * 4, 0.0);
        if (tables.channels) {
            aovs.resize(pixels * tables.channels);
            depths.resize(pixels * std::max<U32>(tables.closestCount, 1));
            for (size_t p = 0; p < pixels; ++p) async::initAovPixel(tables, aovs.data() + p * tables.channels, depths.data() + p * tables.closestCount);
        }
        crypto.reset();
        if (plan.aovs && plan.aovs->cryptomatte) {
            crypto = std::make_shared<aov::CryptoBuffer>();
            multiPresence = plan.aovs->cryptoMultiPresence;
            crypto->init(width, height, plan.aovs->cryptoCategories, multiPresence);
        }
    }
    // A stage's result (a share of the whole frame) added in.
    void add(const async::RenderResult& r) {
        for (size_t p = 0; p < pixels && p < r.counts.size(); ++p) {
            const U32 k = r.counts[p];
            if (!k) continue;
            counts[p] += k;
            for (int c = 0; c < 4; ++c) sums[p * 4 + c] += double(r.rgba[p * 4 + c]) * k;
            if (!odd.empty() && r.odd.size() >= (p + 1) * 4)
                for (int c = 0; c < 4; ++c) odd[p * 4 + c] += double(r.odd[p * 4 + c]) * k;
        }
        if (tables.channels && !r.aovRaw.empty())
            for (size_t p = r.shareFrom; p < r.shareTo && p < pixels; ++p) {
                const size_t b = p - r.shareFrom;
                async::mergeAovPixel(tables, aovs.data() + p * tables.channels, depths.data() + p * tables.closestCount,
                                     r.aovRaw.data() + b * tables.channels, r.aovRawDepths.data() + b * tables.closestCount);
            }
        if (crypto && r.crypto && !r.crypto->empty())
            for (size_t p = 0; p < pixels; ++p)
                for (U32 c = 0; c < crypto->categories() && c < r.crypto->categories(); ++c)
                    for (const auto& g : r.crypto->fragments(c, p)) crypto->merge(p, c, g);
    }
    // The frame so far as a frame's end makes it: means, AOVs resolved, Cryptomatte finalized. Statistics from base.
    async::RenderResult result(async::Renderer& renderer, async::RenderResult base = {}) const {
        base.rgba.assign(pixels * 4, 0.0f);
        base.counts = counts;
        base.odd.clear();
        if (!odd.empty()) base.odd.assign(pixels * 4, 0.0f);
        for (size_t p = 0; p < pixels; ++p)
            if (counts[p])
                for (int c = 0; c < 4; ++c) {
                    base.rgba[p * 4 + c] = float(sums[p * 4 + c] / counts[p]);
                    if (!odd.empty()) base.odd[p * 4 + c] = float(odd[p * 4 + c] / counts[p]);
                }
        base.aov.clear();
        if (tables.channels) renderer.resolveMerged(aovs, depths, base.counts, base.aov);
        base.crypto.reset();
        if (crypto) {
            base.crypto = std::make_shared<aov::CryptoBuffer>(*crypto);
            base.crypto->finalize(base.counts);
        }
        base.aovRaw.clear(), base.aovRawDepths.clear();
        return base;
    }
    // The film and how far it is, to path (written whole, then named).
    bool save(const std::string& path, std::string& error) const {
        const std::string part = path + ".part";
        {
            std::ofstream f(part, std::ios::binary | std::ios::trunc);
            if (!f) {
                error = "cannot write " + part;
                return false;
            }
            auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
            auto u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
            auto array = [&](const auto& v) {
                u64(v.size());
                f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(v[0])));
            };
            u32(Magic), u32(Version), u32(width), u32(height), u32(spp), u32(done), u32(tables.channels), u32(tables.closestCount);
            array(sums), array(counts), array(odd), array(aovs), array(depths);
            const U32 cats = crypto ? crypto->categories() : 0u;
            u32(cats);
            for (size_t p = 0; p < pixels && cats; ++p)
                for (U32 c = 0; c < cats; ++c) {
                    const auto& list = crypto->fragments(c, p);
                    u32(uint32_t(list.size()));
                    f.write(reinterpret_cast<const char*>(list.data()), std::streamsize(list.size() * sizeof(aov::CryptoBuffer::Fragment)));
                }
            if (!f) {
                error = "cannot write " + part;
                return false;
            }
        }
        std::error_code e;
        std::filesystem::rename(part, path, e);
        if (e) {
            error = "cannot name " + path + ": " + e.message();
            return false;
        }
        return true;
    }
    // A save read back into this film (initialised for the same scene); why not, if it does not fit.
    bool load(const std::string& path, std::string& why) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            why = "no saved render at " + path;
            return false;
        }
        bool bad = false;
        auto u32 = [&]() {
            uint32_t v = 0;
            if (!f.read(reinterpret_cast<char*>(&v), sizeof v)) bad = true;
            return v;
        };
        auto array = [&](auto& v, size_t expected) {
            uint64_t n = 0;
            if (!f.read(reinterpret_cast<char*>(&n), sizeof n) || n != expected) {
                bad = true;
                return;
            }
            v.resize(size_t(n));
            if (!f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(v[0])))) bad = true;
        };
        if (u32() != Magic || u32() != Version) {
            why = path + " is not an XPU2 save";
            return false;
        }
        const U32 w = u32(), h = u32(), s = u32(), d = u32(), ch = u32(), cl = u32();
        if (bad || w != width || h != height || s != spp || ch != tables.channels || cl != tables.closestCount || d > spp) {
            why = path + " is of another render (its size, samples or outputs differ)";
            return false;
        }
        std::vector<double> sums2, odd2, aovs2;
        std::vector<U32> counts2;
        std::vector<float> depths2;
        array(sums2, sums.size()), array(counts2, counts.size()), array(odd2, odd.size()), array(aovs2, aovs.size()), array(depths2, depths.size());
        const U32 cats = u32();
        if (bad || cats != (crypto ? crypto->categories() : 0u)) {
            why = path + " is of another render (its outputs differ)";
            return false;
        }
        std::shared_ptr<aov::CryptoBuffer> crypto2;
        if (crypto) {
            crypto2 = std::make_shared<aov::CryptoBuffer>();
            crypto2->init(width, height, cats, multiPresence);
            for (size_t p = 0; p < pixels && !bad; ++p)
                for (U32 c = 0; c < cats && !bad; ++c) {
                    const uint32_t n = u32();
                    if (n > 4096) bad = true;
                    for (uint32_t k = 0; k < n && !bad; ++k) {
                        aov::CryptoBuffer::Fragment g;
                        if (!f.read(reinterpret_cast<char*>(&g), sizeof g)) bad = true;
                        else crypto2->merge(p, c, g);
                    }
                }
        }
        if (bad) {
            why = path + " is cut short";
            return false;
        }
        sums.swap(sums2), counts.swap(counts2), odd.swap(odd2), aovs.swap(aovs2), depths.swap(depths2);
        if (crypto) crypto = crypto2;
        done = d;
        return true;
    }
};

// Where a checkpoint render's film is saved, beside its first checkpoint file (or its first file), and where a render to
// be taken up looks for it: beside its resume file, its checkpoint file or its file, the first there.
inline std::string stagedSavePath(const aov::Plan& plan) {
    for (const aov::File& f : plan.files)
        if (!f.checkpoint.empty()) return f.checkpoint + ".xpu2resume";
    return plan.files.empty() ? std::string("checkpoint.exr.xpu2resume") : plan.files[0].name + ".xpu2resume";
}
inline std::string stagedResumePath(const aov::Plan& plan) {
    for (const aov::File& f : plan.files)
        for (const std::string* name : {&f.resume, &f.checkpoint, &f.name})
            if (!name->empty() && std::filesystem::exists(*name + ".xpu2resume")) return *name + ".xpu2resume";
    return stagedSavePath(plan);
}
// The samples a stage takes: about a sixteenth of the frame's (XPU2_SESSION_CHECKPOINT_STAGE sets it).
inline U32 stagedStep(U32 spp) {
    if (const char* v = std::getenv("XPU2_SESSION_CHECKPOINT_STAGE")) {
        const long n = std::strtol(v, nullptr, 10);
        if (n > 0) return U32(n);
    }
    return std::max<U32>(1u, (spp + 15) / 16);
}

// A frame stopped by hand (drained) keeps the picture its previews showed. Its pixels no sample reached yet (cells the
// frame had not come to) were black: in the beauty they are filled as the previews fill them (Renderer::fillGaps: from
// the finest level of a pyramid of averages that covers them), and every other output takes the values of a pixel with
// samples in that same block, so that neither the picture kept nor the files the kit denoises show black squares. Their
// counts stay none: a save taken up later still renders them. Only within the sub viewport (view: min x, min y, max x,
// max y, half open), whose outside takes no samples; a camera that makes no ray for some pixels (a fisheye's corners)
// is left as it is.
void fillDrained(async::RenderResult& r, const cpu::Plan& plan, U32 aovChannels) {
    const U32 w = plan.width, h = plan.height;
    const size_t pixels = size_t(w) * h;
    if (!w || !h || r.counts.size() < pixels || r.rgba.size() < pixels * 4) return;
    if (plan.camera.type == surface::CameraFisheye || plan.camera.type == surface::CameraBake) return;
    const int* view = plan.viewport;
    auto inView = [&](U32 x, U32 y) { return int(x) >= view[0] && int(y) >= view[1] && int(x) < view[2] && int(y) < view[3]; };
    size_t reached = 0, gaps = 0;
    for (U32 y = 0; y < h; ++y)
        for (U32 x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            if (r.counts[i]) ++reached;
            else gaps += inView(x, y);
        }
    if (!reached || !gaps) return;
    // Level k holds blocks of 2^(k+1) pixels a side: the beauty's sums over the pixels with samples, their number, and
    // one of them.
    struct Level {
        U32 w, h;
        std::vector<float> sum;
        std::vector<U32> n, one;
    };
    std::vector<Level> levels;
    auto level = [&](U32 lw, U32 lh) {
        Level l{(lw + 1) / 2, (lh + 1) / 2, {}, {}, {}};
        l.sum.assign(size_t(l.w) * l.h * 4, 0.0f);
        l.n.assign(size_t(l.w) * l.h, 0u);
        l.one.assign(size_t(l.w) * l.h, ~0u);
        return l;
    };
    {
        Level l = level(w, h);
        for (U32 y = 0; y < h; ++y)
            for (U32 x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!r.counts[i]) continue;
                const size_t to = size_t(y / 2) * l.w + x / 2;
                for (int c = 0; c < 4; ++c) l.sum[to * 4 + c] += std::isfinite(r.rgba[i * 4 + c]) ? r.rgba[i * 4 + c] : 0.0f;
                if (!l.n[to]++) l.one[to] = U32(i);
            }
        levels.push_back(std::move(l));
    }
    while (levels.back().w > 1 || levels.back().h > 1) {
        const Level& f = levels.back();
        Level l = level(f.w, f.h);
        for (U32 y = 0; y < f.h; ++y)
            for (U32 x = 0; x < f.w; ++x) {
                const size_t from = size_t(y) * f.w + x, to = size_t(y / 2) * l.w + x / 2;
                if (!f.n[from]) continue;
                for (int c = 0; c < 4; ++c) l.sum[to * 4 + c] += f.sum[from * 4 + c];
                if (!l.n[to]) l.one[to] = f.one[from];
                l.n[to] += f.n[from];
            }
        levels.push_back(std::move(l));
    }
    const bool odd = r.odd.size() >= pixels * 4, aovs = aovChannels && r.aov.size() >= pixels * aovChannels;
    for (U32 y = 0; y < h; ++y)
        for (U32 x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            if (r.counts[i] || !inView(x, y)) continue;
            for (size_t k = 0; k < levels.size(); ++k) {
                const Level& l = levels[k];
                const size_t at = size_t(y >> (k + 1)) * l.w + (x >> (k + 1));
                if (!l.n[at]) continue;
                for (int c = 0; c < 4; ++c) r.rgba[i * 4 + c] = l.sum[at * 4 + c] / float(l.n[at]);
                const size_t from = l.one[at];
                if (odd)
                    for (int c = 0; c < 4; ++c) r.odd[i * 4 + c] = r.odd[from * 4 + c];
                if (aovs) std::copy_n(r.aov.begin() + from * aovChannels, aovChannels, r.aov.begin() + i * aovChannels);
                break;
            }
        }
}

// A checkpoint render: the frame in stages (StagedFilm), its pictures the film so far with the stage under way blended
// in, the film saved every checkpoint_interval (the checkpoint files, and the .xpu2resume beside them), and with
// resume_render taken up from its save. Uniform: a stage samples every pixel alike, whatever the scene's sampling.
async::RenderResult stagedFrame(async::Renderer& renderer, const async::RenderOptions& base, const async::Watch& watch,
                                const cpu::Plan& plan, Checkpoints& checkpoints) {
    using Clock = std::chrono::steady_clock;
    const aov::Plan& outputs = *plan.aovs;
    StagedFilm film;
    film.init(renderer, plan);
    if (outputs.resume) {
        const std::string path = stagedResumePath(outputs);
        std::string why;
        if (film.load(path, why))
            std::printf("MoonRay XPU2: the render taken up from %s: %u of %u samples a pixel done\n", path.c_str(), film.done, film.spp);
        else
            std::printf("MoonRay XPU2: the render begun anew (%s)\n", why.c_str());
        std::fflush(stdout);
    }
    std::printf("MoonRay XPU2: a checkpoint render: every pixel sampled alike, %u samples a pixel in stages of %u\n", film.spp, stagedStep(film.spp));
    std::fflush(stdout);
    const std::string savePath = stagedSavePath(outputs);
    const double interval = std::max(1.0, outputs.checkpointMinutes * 60.0);
    auto lastSave = Clock::now();
    async::RenderResult last, total;
    unsigned long long cpuSamples = 0, gpuSamples = 0, launches = 0;
    double seconds = 0;
    bool drained = false;
    while (film.done < film.spp) {
        const U32 first = film.done, count = std::min(stagedStep(film.spp), film.spp - first);
        const double whole = double(film.spp);
        // The pictures: the film so far, the stage's samples blended in by how far it is.
        async::Watch stage = watch;
        stage.checkpoint = nullptr;
        stage.checkpointSeconds = 0;
        auto blend = [&film, count](const float* stageMean, size_t stride, double fraction, float* out, size_t outStride) {
            const double n = fraction * count;
            for (size_t p = 0; p < film.pixels; ++p) {
                const double k = film.counts[p];
                for (int c = 0; c < 3; ++c) {
                    const double s = std::isfinite(stageMean[p * stride + c]) ? stageMean[p * stride + c] : 0.0;
                    out[p * outStride + c] = k + n > 0 ? float((film.sums[p * 4 + c] + s * n) / (k + n)) : 0.0f;
                }
            }
        };
        if (watch.preview)
            stage.preview = [&, first](const std::vector<float>& rgb, U32 w, U32 h, double fraction) {
                if (!first || rgb.size() < film.pixels * 3) return watch.preview(rgb, w, h, (first + fraction * count) / whole);
                std::vector<float> mixed(rgb.size());
                blend(rgb.data(), 3, fraction, mixed.data(), 3);
                watch.preview(mixed, w, h, (first + fraction * count) / whole);
            };
        if (watch.previewResult)
            stage.previewResult = [&, first](const async::RenderResult& sofar, double fraction) {
                if (!first || sofar.rgba.size() < film.pixels * 4) return watch.previewResult(sofar, (first + fraction * count) / whole);
                async::RenderResult mixed = sofar;
                blend(sofar.rgba.data(), 4, fraction, mixed.rgba.data(), 4);
                for (size_t p = 0; p < film.pixels && p < mixed.counts.size(); ++p) mixed.counts[p] += film.counts[p];
                watch.previewResult(mixed, (first + fraction * count) / whole);
            };
        async::RenderOptions o = base;
        o.watch = &stage;
        o.share = true;
        o.region[0] = 0, o.region[1] = 0, o.region[2] = int(plan.width), o.region[3] = int(plan.height);
        o.sampleFirst = first, o.sampleCount = count;
        o.partial = false;  // every sample whole: the stages must add up to the frame
        o.coverOnDrain = first == 0;  // a stop in a later stage keeps the film so far, which covers every pixel
        o.deviceChain = false;
        last = renderer.render(o);
        if (last.failed || last.cancelled) return last;
        film.add(last);
        cpuSamples += last.cpuSamples, gpuSamples += last.gpuSamples, launches += last.launches, seconds += last.seconds;
        if (last.drained) {
            drained = true;
            break;
        }
        film.done = first + count;
        // A save every checkpoint_interval: the checkpoint files (on their own thread) and the film beside them.
        if (outputs.checkpoint && film.done < film.spp &&
            std::chrono::duration<double>(Clock::now() - lastSave).count() >= interval) {
            lastSave = Clock::now();
            checkpoints.save(film.result(renderer));
            std::string error;
            if (film.save(savePath, error))
                std::printf("MoonRay XPU2: checkpoint: %u of %u samples a pixel, saved to %s\n", film.done, film.spp, savePath.c_str());
            else
                std::printf("MoonRay XPU2: checkpoint not saved: %s\n", error.c_str());
            std::fflush(stdout);
        }
    }
    total = film.result(renderer, std::move(last));
    total.cpuSamples = cpuSamples, total.gpuSamples = gpuSamples, total.launches = launches, total.seconds = seconds;
    total.drained = drained;
    // A finished render's save: the whole frame, so that a render taken up from it again has nothing left to do.
    if (outputs.checkpoint && !drained) {
        std::string error;
        if (!film.save(savePath, error)) std::printf("MoonRay XPU2: checkpoint not saved: %s\n", error.c_str());
    }
    return total;
}

// A frame by sampling generations as its resumable checkpoint saves it (async::ResumeState), beside its checkpoint files
// as <checkpoint file>.xpu2resume, under its own mark ("X2RG"; a uniform frame's staged film is "X2RS"): the frame's
// size and sampling first, to be checked when it is read back, then the films and the generations.
constexpr uint32_t GenerationsMagic = 0x47523258u, GenerationsVersion = 1;
struct GenerationsHeader {
    uint32_t magic = GenerationsMagic, version = GenerationsVersion, width = 0, height = 0, minSamples = 0, maxSamples = 0;
    unsigned long long budget = 0;
    uint32_t bySamples = 0, channels = 0, closest = 0;
    float noise = 0;
    static GenerationsHeader of(const cpu::Plan& plan, const aov::Tables& t) {
        GenerationsHeader h;
        h.width = plan.width, h.height = plan.height, h.minSamples = plan.minSamples, h.maxSamples = plan.maxSamples;
        h.budget = plan.sampleBudget, h.bySamples = plan.budgetBySamples ? 1u : 0u, h.noise = plan.noiseTarget;
        h.channels = t.channels, h.closest = t.closestCount;
        return h;
    }
    bool same(const GenerationsHeader& o) const {
        return magic == o.magic && version == o.version && width == o.width && height == o.height && minSamples == o.minSamples &&
               maxSamples == o.maxSamples && budget == o.budget && bySamples == o.bySamples && noise == o.noise && channels == o.channels &&
               closest == o.closest;
    }
};
inline bool saveGenerations(const std::string& path, const GenerationsHeader& h, const async::ResumeState& s, std::string& error) {
    const std::string part = path + ".part";
    {
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        if (!f) {
            error = "cannot write " + part;
            return false;
        }
        auto raw = [&](const void* p, size_t n) { f.write(static_cast<const char*>(p), std::streamsize(n)); };
        auto array = [&](const auto& v) {
            const uint64_t n = v.size();
            raw(&n, sizeof n);
            raw(v.data(), v.size() * sizeof(v[0]));
        };
        raw(&h, sizeof h);
        array(s.sums), array(s.odd), array(s.counts), array(s.planned), array(s.aovRaw), array(s.aovDepths), array(s.expected),
            array(s.trace), array(s.cells);
        const uint32_t generated = s.generated, stop = s.stop ? 1u : 0u;
        raw(&generated, sizeof generated), raw(&stop, sizeof stop);
        raw(&s.spent, sizeof s.spent), raw(&s.budgetSeconds, sizeof s.budgetSeconds), raw(&s.elapsed, sizeof s.elapsed);
        const uint32_t cats = s.crypto && !s.crypto->empty() ? s.crypto->categories() : 0u;
        raw(&cats, sizeof cats);
        const size_t pixels = size_t(h.width) * h.height;
        for (size_t p = 0; p < pixels && cats; ++p)
            for (uint32_t c = 0; c < cats; ++c) {
                const auto& list = s.crypto->fragments(c, p);
                const uint32_t n = uint32_t(list.size());
                raw(&n, sizeof n);
                raw(list.data(), list.size() * sizeof(aov::CryptoBuffer::Fragment));
            }
        if (!f) {
            error = "cannot write " + part;
            return false;
        }
    }
    std::error_code e;
    std::filesystem::rename(part, path, e);
    if (e) {
        error = "cannot name " + path + ": " + e.message();
        return false;
    }
    return true;
}
inline std::shared_ptr<async::ResumeState> loadGenerations(const std::string& path, const GenerationsHeader& want, bool multiPresence,
                                                           std::string& why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        why = "no saved render at " + path;
        return nullptr;
    }
    bool bad = false;
    auto raw = [&](void* p, size_t n) {
        if (n && !f.read(static_cast<char*>(p), std::streamsize(n))) bad = true;
    };
    auto array = [&](auto& v) {
        uint64_t n = 0;
        raw(&n, sizeof n);
        if (bad || n > (uint64_t(1) << 34)) {
            bad = true;
            return;
        }
        v.resize(size_t(n));
        raw(v.data(), v.size() * sizeof(v[0]));
    };
    GenerationsHeader h;
    raw(&h, sizeof h);
    if (bad || h.magic != GenerationsMagic) {
        why = path + " is not a saved render by sampling generations";
        return nullptr;
    }
    if (!h.same(want)) {
        why = path + " is of another render (its size, sampling or outputs differ)";
        return nullptr;
    }
    auto s = std::make_shared<async::ResumeState>();
    array(s->sums), array(s->odd), array(s->counts), array(s->planned), array(s->aovRaw), array(s->aovDepths), array(s->expected),
        array(s->trace), array(s->cells);
    uint32_t generated = 0, stop = 0, cats = 0;
    raw(&generated, sizeof generated), raw(&stop, sizeof stop);
    raw(&s->spent, sizeof s->spent), raw(&s->budgetSeconds, sizeof s->budgetSeconds), raw(&s->elapsed, sizeof s->elapsed);
    raw(&cats, sizeof cats);
    s->generated = generated, s->stop = stop != 0;
    const size_t pixels = size_t(h.width) * h.height;
    if (cats && !bad) {
        s->crypto = std::make_shared<aov::CryptoBuffer>();
        s->crypto->init(h.width, h.height, cats, multiPresence);
        for (size_t p = 0; p < pixels && !bad; ++p)
            for (uint32_t c = 0; c < cats && !bad; ++c) {
                uint32_t n = 0;
                raw(&n, sizeof n);
                if (n > 4096) bad = true;
                for (uint32_t k = 0; k < n && !bad; ++k) {
                    aov::CryptoBuffer::Fragment g;
                    raw(&g, sizeof g);
                    if (!bad) s->crypto->merge(p, c, g);
                }
            }
    }
    if (bad || s->sums.size() != pixels * 4 || s->counts.size() != pixels || s->planned.size() != pixels) {
        why = path + " is cut short";
        return nullptr;
    }
    return s;
}

// The outlines of the work, thirty times a second, from a thread of their own.
class Outlines {
public:
    explicit Outlines(bool on) : on_(on) {
        if (on_) thread_ = std::thread([this] { loop(); });
    }
    ~Outlines() {
        stop_.store(true);
        if (thread_.joinable()) thread_.join();
    }
    void watch(const async::Renderer* renderer, const std::string& id, U32 width, U32 height) {
        std::lock_guard<std::mutex> lock(mutex_);
        renderer_ = renderer;
        id_ = id;
        width_ = width;
        height_ = height;
    }

private:
    void loop() {
        std::vector<U32> tiles, cells, live, deferred, provisional;
        while (!stop_.load()) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (renderer_) {
                    renderer_->activity(tiles, cells);
                    renderer_->liveTiles(live);
                    tell(tiles, cells, renderer_->cellSize(), live);
                    renderer_->handoff(deferred, provisional);
                    handoff(deferred, provisional);
                } else {
                    // Between frames nothing waits: what was shown is taken away.
                    handoffEnded();
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
    }
    // Where the GPU has handed samples on and they still wait (Renderer::handoff, async_cpu.h HandoffTiles), which the kit
    // fills over the picture: @@MODO_DEFERRED_TILES, the samples it deferred to the CPU lane, and
    // @@MODO_PROVISIONAL_TILES, its provisional samples not yet rendered again in full. A line of each when what it holds
    // changes, and again every half second while it holds any (in case the kit missed one); one with none once they
    // are all rendered or the frame has ended.
    void handoff(const std::vector<U32>& deferred, const std::vector<U32>& provisional) {
        const std::vector<U32>* kinds[2] = {&deferred, &provisional};
        const auto now = Clock::now();
        for (int k = 0; k < 2; ++k) {
            std::ostringstream s;
            s << HandoffNames[k] << " " << id_ << " " << width_ << " " << height_;
            const std::string head = s.str();
            for (const auto& r : outline::tileBlocks(*kinds[k], width_, height_))
                s << " " << r.x0 << "," << r.y0 << "," << r.x1 << "," << r.y1;
            const std::string text = s.str();
            const bool any = text.size() > head.size();
            if (text == handoffSent_[k] && (!any || now - handoffAt_[k] < std::chrono::milliseconds(500))) continue;
            modoProtocolLine(text);
            handoffSent_[k] = text;
            handoffHead_[k] = head;
            handoffAt_[k] = now;
        }
    }
    void handoffEnded() {
        for (int k = 0; k < 2; ++k)
            if (handoffSent_[k].size() > handoffHead_[k].size()) {
                modoProtocolLine(handoffHead_[k]);
                handoffSent_[k] = handoffHead_[k];
            }
    }
    static constexpr const char* HandoffNames[2] = {"@@MODO_DEFERRED_TILES", "@@MODO_PROVISIONAL_TILES"};
    std::string handoffSent_[2], handoffHead_[2];
    Clock::time_point handoffAt_[2];
    struct Rect {
        U32 x0, y0, x1, y1;
        bool operator<(const Rect& o) const { return std::tie(x0, y0, x1, y1) < std::tie(o.x0, o.y0, o.x1, o.y1); }
    };
    // In the film's coordinates, which are MoonRay's.
    Rect rect(U32 x0, U32 y0, U32 side) const { return {x0, y0, std::min(x0 + side, width_), std::min(y0 + side, height_)}; }
    void tell(const std::vector<U32>& tiles, const std::vector<U32>& cells, U32 cellSize, const std::vector<U32>& live) {
        const U32 tilesX = (width_ + TileSize - 1) / TileSize, cellsX = (width_ + cellSize - 1) / cellSize;
        std::vector<Rect> workers, gpuWorkers;
        for (U32 t : tiles) workers.push_back(rect(t % tilesX * TileSize, t / tilesX * TileSize, TileSize));
        for (U32 c : cells) {
            if (gpuWorkers.size() >= 512) break;
            gpuWorkers.push_back(rect(c % cellsX * cellSize, c / cellsX * cellSize, cellSize));
        }
        // The buckets are the work grid's cells (the cellular rules move workers between them): those the CPU's
        // workers are in, and those the GPU's queued launches hold.
        std::set<Rect> buckets;
        // An adaptive frame's buckets are its live tiles, the generation being sampled (runs of them along each row
        // of tiles, so a large image's cells fit the line).
        for (size_t i = 0; i < live.size() && buckets.size() < 512;) {
            size_t j = i + 1;
            while (j < live.size() && live[j] == live[j - 1] + 1 && live[j] / tilesX == live[i] / tilesX) ++j;
            const U32 x0 = live[i] % tilesX * TileSize, y0 = live[i] / tilesX * TileSize;
            buckets.insert({x0, y0, std::min((live[j - 1] % tilesX + 1) * TileSize, width_), std::min(y0 + TileSize, height_)});
            i = j;
        }
        if (!live.empty()) {
            auto line = [&](const char* kind, auto begin, auto end) {
                std::ostringstream s;
                s << kind << " " << id_ << " " << width_ << " " << height_;
                for (auto k = begin; k != end; ++k) s << " " << k->x0 << "," << k->y0 << "," << k->x1 << "," << k->y1;
                modoProtocolLine(s.str());
            };
            line("@@MODO_TILES", buckets.begin(), buckets.end());
            line("@@MODO_WORKERS", workers.begin(), workers.end());
            line("@@MODO_GPU_WORKERS", gpuWorkers.begin(), gpuWorkers.end());
            return;
        }
        for (U32 t : tiles) {
            const U32 x = t % tilesX * TileSize / cellSize * cellSize, y = t / tilesX * TileSize / cellSize * cellSize;
            buckets.insert(rect(x, y, cellSize));
        }
        for (U32 c : cells) {
            if (buckets.size() >= 512) break;
            buckets.insert(rect(c % cellsX * cellSize, c / cellsX * cellSize, cellSize));
        }
        auto line = [&](const char* kind, auto begin, auto end) {
            std::ostringstream s;
            s << kind << " " << id_ << " " << width_ << " " << height_;
            for (auto i = begin; i != end; ++i) s << " " << i->x0 << "," << i->y0 << "," << i->x1 << "," << i->y1;
            modoProtocolLine(s.str());
        };
        line("@@MODO_TILES", buckets.begin(), buckets.end());
        line("@@MODO_WORKERS", workers.begin(), workers.end());
        line("@@MODO_GPU_WORKERS", gpuWorkers.begin(), gpuWorkers.end());
    }
    bool on_;
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    const async::Renderer* renderer_ = nullptr;
    std::string id_;
    U32 width_ = 0, height_ = 0;
    std::thread thread_;
};

// moonray_xpu2 render (standaloneRender): one frame of a scene rendered to its files and the session ended, without Modo;
// what XPU2 gives up is then MoonRay's, as a preview's is.
struct Standalone {
    bool on = false;
    bool fellBack = false;
    std::string beauty;  // -out: the frame's beauty, as an image of its own beside the scene's outputs
};
Standalone& standalone() {
    static Standalone s;
    return s;
}

// -out of moonray_xpu2 render: the frame's beauty and alpha as one image (OpenEXR, or what the name's extension says),
// its rows from the top as images keep them (the film runs from the bottom).
void writeBeauty(const std::string& path, const async::RenderResult& result, unsigned width, unsigned height) {
    std::vector<float> pixels(size_t(width) * height * 4);
    for (unsigned y = 0; y < height; ++y)
        std::copy_n(result.rgba.data() + size_t(height - 1 - y) * width * 4, size_t(width) * 4, pixels.data() + size_t(y) * width * 4);
    auto out = OIIO::ImageOutput::create(path);
    if (!out) throw std::runtime_error("cannot write " + path + ": " + OIIO::geterror());
    const OIIO::ImageSpec spec(int(width), int(height), 4, OIIO::TypeDesc::FLOAT);
    if (!out->open(path, spec) || !out->write_image(OIIO::TypeDesc::FLOAT, pixels.data()))
        throw std::runtime_error("cannot write " + path + ": " + out->geterror());
    out->close();
    std::printf("Wrote: %s\n", path.c_str());
    std::fflush(stdout);
}

void fallback(const std::string& reason) {
    standalone().fellBack = true;
    std::cerr << "MoonRay XPU2: " << reason << std::endl;
    modoProtocolLine("@@MODO_XPU2 FALLBACK " + oneLine(reason));
}

bool envOn(const char* name, bool otherwise) {
    const char* v = std::getenv(name);
    return v ? std::string(v) == "1" : otherwise;
}

// The shared picture with the screen's fade in (rhea/DESIGN.md 33): Rhea's phase one drawn from the radiance cache (or
// any phase one that replaces another picture rather than following the camera) cross-fades from the picture on screen
// over a short time, where it snapped in at once. Every picture published during the fade is the one the session made,
// blended with the picture on screen when the fade began by smoothstep(elapsed / seconds); a ticker publishes the last
// one again as the time goes (pictures come or not) and, at the end, as it is: the screen ends on the session's own
// picture, bit for bit. The session's own state (the warp, shownCopy, the denoised picture kept) is its pictures as
// made, so XPU2's completion fade under it goes on as before. A camera move ends it (end): drags as before. Calls under
// the session's lock (the one given to begin).
// A frame's end waits for a fade under way (settle) before it reports DONE: the ticker published up to the fade's length
// after it, and the kit takes a frame's DONE as its end (render.py _persistent_ready). XPU2_SESSION_SAY_PICTURE_HASH=1:
// the frame's end says the last picture handed over and the session's own last one (hashes; equal when the screen ends
// on the session's picture).
class FadingShared {
public:
    ModoSharedImage image;
    ~FadingShared() {
        stop = true;
        if (ticker.joinable()) ticker.join();
    }
    bool ready() { return image.ready(); }
    template <class Sample>
    bool publish(const std::string& generation, const std::string& key, unsigned width, unsigned height, Sample sample) {
        if (f.active && (key != f.key || width != f.w || height != f.h)) f.active = false;
        const double s = f.active ? weight() : 1.0;
        const bool ended = f.active && s >= 1.0;
        if (ended) f.active = false;
        bool ok;
        if (!f.active) {
            uint64_t h = 0;
            ok = image.publish(generation, key, width, height, [&](size_t i, float* px) {
                sample(i, px);
                if (sayHash()) h += pixelHash(i, px);
            });
            if (ok && sayHash()) ownHash = lastHash = h;
        } else {
            // The session's picture kept (the ticker's to publish again), and shown blended with the one the fade began on.
            const size_t n = size_t(width) * height;
            f.target.resize(n * 3);
            for (size_t i = 0; i < n; ++i) sample(i, &f.target[i * 3]);
            f.generation = generation, f.haveTarget = true;
            if (sayHash()) {
                uint64_t h = 0;
                for (size_t i = 0; i < n; ++i) h += pixelHash(i, &f.target[i * 3]);
                ownHash = h;
            }
            ok = blended(s);
            if (ok) ++f.pictures;
        }
        if (ok) lastKey = key, lastW = width, lastH = height, lastAt = std::chrono::steady_clock::now();
        if (ended) said("the session's next picture as it is");
        return ok;
    }
    // The fade begun from the picture on screen (the last handed over, of this key and size), over seconds. False:
    // nothing of that key and size on screen, or no fade (seconds 0).
    bool begin(const std::string& key, unsigned width, unsigned height, double seconds, std::mutex& lock) {
        const size_t n = size_t(width) * height;
        if (!(seconds > 0) || lastKey != key || lastW != width || lastH != height || !image.picture() || image.pictureBytes() != n * 3 * sizeof(float))
            return false;
        f.from.assign(image.picture(), image.picture() + n * 3);
        f.key = key, f.w = width, f.h = height, f.seconds = seconds, f.began = std::chrono::steady_clock::now();
        f.haveTarget = false, f.pictures = 0, f.ticks = 0, f.active = true;
        if (!running) {
            if (ticker.joinable()) ticker.join();  // gone by itself (its last act, under the lock: running cleared)
            running = true;
            ticker = std::thread([this, &lock] { tick(lock); });
        }
        return true;
    }
    // Ended where it is: the next picture published as it is (a camera move, a drag's step).
    void end() {
        if (f.active) said("ended by a camera move");
        f.active = false;
    }
    bool fading() const { return f.active; }
    // A frame's end (before its DONE): a fade under way finished first. It ends by itself within its length (the ticker's
    // last act publishes the session's picture as it is); a command come meanwhile (interrupted) ends it at once on that
    // picture, where the kit has taken the one before (image.ready), else where it is. Returns the seconds waited (-1: no
    // fade under way).
    template <class Interrupted>
    double settle(std::mutex& lock, Interrupted interrupted) {
        const auto from = std::chrono::steady_clock::now();
        bool any = false;
        for (;;) {
            {
                std::lock_guard<std::mutex> hold(lock);
                if (!f.active) break;
                any = true;
                const bool late = std::chrono::steady_clock::now() - from > std::chrono::duration<double>(f.seconds + 2.0);
                if (interrupted() || late) {
                    if (f.haveTarget && image.ready() &&
                        image.publish(f.generation, f.key, f.w, f.h, [&](size_t i, float* px) { std::copy_n(&f.target[i * 3], 3, px); })) {
                        lastHash = ownHash;
                        lastAt = std::chrono::steady_clock::now();
                        said(late ? "the session's picture as it is at the frame's end, late" : "the session's picture as it is, a command come");
                    } else {
                        said("ended where it was, a command come");
                    }
                    f.active = false;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        return any ? std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() : -1.0;
    }
    // XPU2_SESSION_SAY_PICTURE_HASH=1: the frame's end says both hashes.
    static bool sayHash() {
        static const bool on = [] {
            const char* v = std::getenv("XPU2_SESSION_SAY_PICTURE_HASH");
            return v && v[0] == '1';
        }();
        return on;
    }
    void sayHashes(const std::string& id) const {
        if (!sayHash()) return;
        std::printf("MoonRay XPU2: frame %s ends on the picture %016llx; the session's own last picture %016llx (%s)\n", id.c_str(),
                    (unsigned long long)lastHash, (unsigned long long)ownHash, lastHash == ownHash ? "the same" : "different");
        std::fflush(stdout);
    }

private:
    uint64_t lastHash = 0, ownHash = 0;  // sayHash: the last picture handed over, and the session's own last one
    // Order-free (summed over pixels): each pixel's bits and place mixed.
    static uint64_t pixelHash(size_t i, const float* px) {
        uint32_t b[3];
        std::memcpy(b, px, sizeof b);
        uint64_t h = (uint64_t(i) + 1) * 0x9E3779B97F4A7C15ull;
        for (uint32_t v : b) {
            h ^= v;
            h *= 0x100000001B3ull;
            h ^= h >> 29;
        }
        return h;
    }
    struct Fade {
        bool active = false, haveTarget = false;
        std::string key, generation;
        unsigned w = 0, h = 0;
        std::vector<float> from, target;
        std::chrono::steady_clock::time_point began;
        double seconds = 0;
        unsigned pictures = 0, ticks = 0;
    } f;
    std::string lastKey;
    unsigned lastW = 0, lastH = 0;
    std::chrono::steady_clock::time_point lastAt;
    std::thread ticker;
    std::atomic<bool> stop{false};
    bool running = false;  // under the lock
    void said(const char* how) const {
        std::printf("MoonRay XPU2: Rhea: faded in over %.3f s (%u pictures of the session's blended, %u again by the fade; %s)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - f.began).count(), f.pictures, f.ticks, how);
        std::fflush(stdout);
    }
    double weight() const {
        const double t = std::clamp(std::chrono::duration<double>(std::chrono::steady_clock::now() - f.began).count() / f.seconds, 0.0, 1.0);
        return t * t * (3 - 2 * t);
    }
    bool blended(double s) {
        const float a = float(s);
        uint64_t h = 0;
        const bool ok = image.publish(f.generation, f.key, f.w, f.h, [&](size_t i, float* px) {
            for (int c = 0; c < 3; ++c) px[c] = f.from[i * 3 + c] + a * (f.target[i * 3 + c] - f.from[i * 3 + c]);
            if (sayHash()) h += pixelHash(i, px);
        });
        if (ok) lastHash = h;
        return ok;
    }
    // About 60 times a second while the fade lasts: the last picture again, blended as the time has come, where none
    // was published since; at the end the last picture as the session made it.
    void tick(std::mutex& lock) {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            std::lock_guard<std::mutex> hold(lock);
            if (stop || !f.active) {
                running = false;
                return;
            }
            if (!f.haveTarget || !image.ready()) {
                if (!f.haveTarget && weight() >= 1.0) f.active = false;
                continue;
            }
            const double s = weight();
            if (s >= 1.0) {
                const bool ok = image.publish(f.generation, f.key, f.w, f.h, [&](size_t i, float* px) { std::copy_n(&f.target[i * 3], 3, px); });
                if (!ok) continue;
                lastHash = ownHash;
                lastAt = std::chrono::steady_clock::now();
                said("the last picture as it is");
                f.active = false;
                running = false;
                return;
            }
            if (std::chrono::steady_clock::now() - lastAt < std::chrono::milliseconds(16)) continue;
            if (blended(s)) ++f.ticks, lastAt = std::chrono::steady_clock::now();
        }
    }
};

// Open Image Denoise on the processor, for a machine none of whose graphics cards runs OptiX's denoiser: its RT filter
// at its fast quality, loaded from MoonRay's runtime beside XPU2's (libOpenImageDenoise-2.dll and its CPU device). The
// guides as the GPU's denoiser takes them (XPU2_SESSION_RT_GUIDES; clean: the albedo denoised on its own first).
class CpuDenoiser {
public:
    CpuDenoiser() {
        const char* guides = std::getenv("XPU2_SESSION_RT_GUIDES");
        const char* cleaned = std::getenv("MOONRAY_MODO_DENOISE_CLEAN_GUIDES");
        mode_ = guides ? std::string(guides) : cleaned && cleaned[0] == '0' ? "raw" : "clean";
    }
    ~CpuDenoiser() {
        if (device_ && releaseDevice_) releaseDevice_(device_);
        if (library_) FreeLibrary(library_);
    }
    CpuDenoiser(const CpuDenoiser&) = delete;
    bool run(const float* color, const float* albedo, const float* normal, float* out, U32 w, U32 h, std::string& error) {
        if (!load(error)) return false;
        const size_t n = size_t(w) * h * 3;
        const bool withAlbedo = mode_ == "raw" || mode_ == "clean", withNormal = mode_ != "none";
        std::vector<float> cleanAlbedo;
        if (withAlbedo && mode_ == "clean") {
            cleanAlbedo.resize(n);
            if (!filter(albedo, nullptr, nullptr, cleanAlbedo.data(), w, h, false, error)) return false;
        }
        const float* a = withAlbedo ? (cleanAlbedo.empty() ? albedo : cleanAlbedo.data()) : nullptr;
        return filter(color, a, withNormal ? normal : nullptr, out, w, h, true, error);
    }

private:
    bool filter(const float* color, const float* albedo, const float* normal, float* out, U32 w, U32 h, bool hdr, std::string& error) {
        OIDNFilter f = newFilter_(device_, "RT");
        auto image = [&](const char* name, const float* data) {
            setImage_(f, name, const_cast<float*>(data), OIDN_FORMAT_FLOAT3, w, h, 0, 3 * sizeof(float), size_t(w) * 3 * sizeof(float));
        };
        image("color", color);
        if (albedo) image("albedo", albedo);
        if (normal) image("normal", normal);
        image("output", out);
        setBool_(f, "hdr", hdr);
        if (albedo || normal) setBool_(f, "cleanAux", mode_ == "clean");
        setInt_(f, "quality", OIDN_QUALITY_FAST);
        commitFilter_(f);
        executeFilter_(f);
        releaseFilter_(f);
        const char* message = nullptr;
        if (deviceError_(device_, &message) != OIDN_ERROR_NONE) {
            error = std::string("Open Image Denoise: ") + (message ? message : "failed");
            return false;
        }
        return true;
    }
    bool load(std::string& error) {
        if (device_) return true;
        if (tried_) {
            error = loadError_;
            return false;
        }
        tried_ = true;
        wchar_t exe[MAX_PATH];
        const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        const fs::path here = n && n < MAX_PATH ? fs::path(exe).parent_path() : fs::current_path();
        // Beside XPU2, in MoonRay's runtime beside XPU2's (an installed kit), or where XPU2_SESSION_OIDN_DIR says.
        std::vector<fs::path> places{here / "libOpenImageDenoise-2.dll", here.parent_path() / "runtime" / "libOpenImageDenoise-2.dll"};
        if (const char* dir = std::getenv("XPU2_SESSION_OIDN_DIR")) places.push_back(fs::path(dir) / "libOpenImageDenoise-2.dll");
        for (const fs::path& dll : places)
            if (!library_ && fs::exists(dll)) library_ = LoadLibraryExW(dll.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!library_) {
            error = loadError_ = "Open Image Denoise not found beside XPU2 or in MoonRay's runtime";
            return false;
        }
#define OIDN_LOAD(field, name) field = reinterpret_cast<decltype(field)>(GetProcAddress(library_, #name)); if (!field) { error = loadError_ = "Open Image Denoise lacks " #name; return false; }
        OIDN_LOAD(newDevice_, oidnNewDevice)
        OIDN_LOAD(commitDevice_, oidnCommitDevice)
        OIDN_LOAD(releaseDevice_, oidnReleaseDevice)
        OIDN_LOAD(deviceError_, oidnGetDeviceError)
        OIDN_LOAD(newFilter_, oidnNewFilter)
        OIDN_LOAD(setImage_, oidnSetSharedFilterImage)
        OIDN_LOAD(setBool_, oidnSetFilterBool)
        OIDN_LOAD(setInt_, oidnSetFilterInt)
        OIDN_LOAD(commitFilter_, oidnCommitFilter)
        OIDN_LOAD(executeFilter_, oidnExecuteFilter)
        OIDN_LOAD(releaseFilter_, oidnReleaseFilter)
#undef OIDN_LOAD
        device_ = newDevice_(OIDN_DEVICE_TYPE_CPU);
        if (!device_) {
            error = loadError_ = "Open Image Denoise has no processor device";
            return false;
        }
        commitDevice_(device_);
        const char* message = nullptr;
        if (deviceError_(device_, &message) != OIDN_ERROR_NONE) {
            error = loadError_ = std::string("Open Image Denoise: ") + (message ? message : "no device");
            releaseDevice_(device_);
            device_ = nullptr;
            return false;
        }
        return true;
    }
    std::string mode_, loadError_;
    bool tried_ = false;
    HMODULE library_ = nullptr;
    OIDNDevice device_ = nullptr;
    decltype(&oidnNewDevice) newDevice_ = nullptr;
    decltype(&oidnCommitDevice) commitDevice_ = nullptr;
    decltype(&oidnReleaseDevice) releaseDevice_ = nullptr;
    decltype(&oidnGetDeviceError) deviceError_ = nullptr;
    decltype(&oidnNewFilter) newFilter_ = nullptr;
    decltype(&oidnSetSharedFilterImage) setImage_ = nullptr;
    decltype(&oidnSetFilterBool) setBool_ = nullptr;
    decltype(&oidnSetFilterInt) setInt_ = nullptr;
    decltype(&oidnCommitFilter) commitFilter_ = nullptr;
    decltype(&oidnExecuteFilter) executeFilter_ = nullptr;
    decltype(&oidnReleaseFilter) releaseFilter_ = nullptr;
};

// Realtime's denoiser on whichever device can (multi_device.h): OptiX's on the first graphics card that runs it, the
// first card first and then the others, and Open Image Denoise on the processor where none does. A device that fails
// hands its pictures on to the next for the rest of the session, and the Terminal says where they went.
class DenoiseEngine {
public:
    DenoiseEngine(async::GpuLane* first, bool upscale) {
        if (first) {
            cards_.push_back(std::make_unique<async::GpuLane::Denoiser>(*first, upscale));
            names_.push_back(first->lane());
            for (const auto& f : first->followers()) {
                keep_.push_back(f);  // the card's lane outlives its denoiser, should the card be left out meanwhile
                cards_.push_back(std::make_unique<async::GpuLane::Denoiser>(*f, upscale));
                names_.push_back(f->lane());
            }
        }
    }
    // Whether the last picture came out twice its size each way (OptiX's upscaling model).
    bool upscaled() const { return upscaled_; }
    bool run(const float* color, const float* albedo, const float* normal, float* out, U32 w, U32 h, std::string& error) {
        while (at_ < cards_.size()) {
            std::string failed;
            // Simulation: XPU2_SIMULATE_DENOISE_FAIL=N, the first N cards' OptiX denoisers fail (multi_device.h).
            if (at_ < multi::simulated("XPU2_SIMULATE_DENOISE_FAIL")) failed = "failed (simulated, XPU2_SIMULATE_DENOISE_FAIL)";
            else if (cards_[at_]->run(color, albedo, normal, out, w, h, failed)) {
                upscaled_ = cards_[at_]->upscales();
                said("OptiX on lane " + std::to_string(names_[at_]));
                return true;
            }
            ++at_;
            std::printf("MoonRay XPU2: OptiX's denoiser on lane %d: %s; realtime pictures are denoised %s\n", names_[at_ - 1],
                        failed.c_str(), at_ < cards_.size() ? ("on lane " + std::to_string(names_[at_])).c_str()
                                                             : "by Open Image Denoise on the processor");
            std::fflush(stdout);
        }
        upscaled_ = false;
        const bool ok = cpu_.run(color, albedo, normal, out, w, h, error);
        if (ok) said("Open Image Denoise on the processor");
        else if (!cpuFailed_) {
            cpuFailed_ = true;
            std::printf("MoonRay XPU2: Open Image Denoise on the processor: %s; realtime pictures are not denoised\n", error.c_str());
            std::fflush(stdout);
        }
        return ok;
    }

private:
    // Once a device: the Terminal says which denoises realtime's pictures.
    void said(const std::string& where) {
        if (where == saidWhere_) return;
        saidWhere_ = where;
        std::printf("MoonRay XPU2: realtime pictures denoised by %s\n", where.c_str());
        std::fflush(stdout);
    }
    std::string saidWhere_;
    bool cpuFailed_ = false;
    std::vector<std::shared_ptr<async::GpuLane>> keep_;  // before cards_: let go after the denoisers on them
    std::vector<std::unique_ptr<async::GpuLane::Denoiser>> cards_;
    std::vector<int> names_;
    size_t at_ = 0;
    bool upscaled_ = false;
    CpuDenoiser cpu_;
};

// Realtime's pictures denoised in the session, where the kit's Denoised Beauty is chosen with RT on: OptiX's denoiser
// on the GPU (async::GpuLane::Denoiser), with the first hits' albedo and normal (the kit's denoiser guides), on a
// thread of its own so that the GPU is fed meanwhile. The newest picture wins: one asked for while another is being
// denoised takes the place of any waiting. (Open Image Denoise on the CPU took 0.24 s for a 640 by 360 picture at its
// fast quality on a six-core machine, and as long again for each guide it cleans: too slow for realtime.)
class RealtimeDenoiser {
public:
    struct Picture {
        std::string id;  // the frame it is of
        U32 width = 0, height = 0;
        std::vector<float> color, albedo, normal;  // three floats a pixel each, in the film's order
        // A picture some of whose pixels no sample has reached yet is denoised at half its size (each two by two
        // pixels one) and shown at its own: filled from their neighbours, those pixels read to the denoiser as
        // detail, and it left such a picture all but as it was (a mean change of 0.0001 against 0.03 once every
        // pixel had a sample).
        U32 shownWidth = 0, shownHeight = 0;  // its size shown, where it is denoised at half
        // The view it is published as: the denoised beauty chosen, or the beauty itself while the view or the scene moves
        // (Lower Resolution While Moving: a picture from a quarter of its pixels, denoised and upscaled by OptiX).
        std::string view = "denoised_beauty";
    };
    using Publish = std::function<void(const Picture&, const std::vector<float>&)>;
    // The half-size pictures denoised by OptiX's upscaling model, made at their own size (Denoiser upscale).
    // lane: the first graphics card's (null: none); the pictures go to whichever device can (DenoiseEngine).
    RealtimeDenoiser(async::GpuLane* lane, Publish publish) : engine_(lane, false), half_(lane, true), publish_(std::move(publish)) {
        thread_ = std::thread([this] { loop(); });
    }
    ~RealtimeDenoiser() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            quit_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }
    void submit(Picture&& picture) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            waiting_ = std::move(picture);
            hasWaiting_ = true;
        }
        wake_.notify_all();
    }
    // The picture waiting let go (its frame is over); the one in hand finishes, and goes out only if its frame is
    // still the one rendering.
    void drop() {
        std::lock_guard<std::mutex> lock(mutex_);
        hasWaiting_ = false;
    }
    // The picture waiting let go, and the one in hand finished.
    void flush() {
        std::unique_lock<std::mutex> lock(mutex_);
        hasWaiting_ = false;
        idle_.wait(lock, [&] { return !busy_; });
    }
    // A picture denoised on the caller's thread (a frame's last, after flush).
    bool denoise(const Picture& picture, std::vector<float>& out) {
        std::lock_guard<std::mutex> lock(deviceMutex_);
        return run(picture, out);
    }
    std::string error() {
        std::lock_guard<std::mutex> lock(deviceMutex_);
        return error_;
    }
    // The last picture's time, and the pictures denoised since asked.
    double milliseconds() const { return ms_.load(); }
    unsigned taken() { return count_.exchange(0); }

private:
    void loop() {
        for (;;) {
            Picture picture;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return quit_ || hasWaiting_; });
                if (quit_) return;
                picture = std::move(waiting_);
                hasWaiting_ = false;
                busy_ = true;
            }
            std::vector<float> out;
            bool ok;
            {
                std::lock_guard<std::mutex> lock(deviceMutex_);
                ok = run(picture, out);
            }
            if (ok) publish_(picture, out);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_ = false;
            }
            idle_.notify_all();
        }
    }
    bool run(const Picture& p, std::vector<float>& out) {
        if (!error_.empty()) return false;
        const size_t n = size_t(p.width) * p.height * 3;
        if (!n || p.color.size() != n || p.albedo.size() != n || p.normal.size() != n) return false;
        const auto began = Clock::now();
        out.resize(n);
        // A diagnostic (XPU2_SESSION_RT_SHOW=color, albedo or normal): the denoiser's input shown in its place.
        if (const char* show = std::getenv("XPU2_SESSION_RT_SHOW")) {
            const std::string which(show);
            out = which == "albedo" ? p.albedo : which == "normal" ? p.normal : p.color;
            if (which == "normal")
                for (float& v : out) v = 0.5f * v + 0.5f;
            if (p.shownWidth) out = upscale(out, p.width, p.height, p.shownWidth, p.shownHeight);
            ++count_;
            return true;
        }
        auto& engine = p.shownWidth ? half_ : engine_;
        // Upscaled by the denoiser itself: twice the half size each way, cut to the size shown (an odd side's pixel over),
        // where the device that took it has OptiX's upscaling model.
        if (p.shownWidth) out.resize(size_t(p.width) * p.height * 12);
        if (!engine.run(p.color.data(), p.albedo.data(), p.normal.data(), out.data(), p.width, p.height, error_)) return false;
        const bool twice = p.shownWidth && engine.upscaled();
        if (p.shownWidth && !twice) out.resize(n);
        if (twice) out = cut(out, 2 * p.width, p.shownWidth, p.shownHeight);
        if (p.shownWidth && !said_) {
            // Once a session: how realtime's pictures from a quarter of their pixels are made full size.
            said_ = true;
            std::printf("MoonRay XPU2: realtime pictures while moving: %ux%u denoised %s to %ux%u\n", p.width, p.height,
                        twice ? "and upscaled by OptiX" : "and enlarged", p.shownWidth, p.shownHeight);
            std::fflush(stdout);
        }
        else if (p.shownWidth) out = upscale(out, p.width, p.height, p.shownWidth, p.shownHeight);
        ms_.store(std::chrono::duration<double, std::milli>(Clock::now() - began).count());
        ++count_;
        return true;
    }
    // A picture's top left width x height (it is wide pixels a row).
    static std::vector<float> cut(const std::vector<float>& in, U32 wide, U32 width, U32 height) {
        std::vector<float> out(size_t(width) * height * 3);
        for (U32 y = 0; y < height; ++y)
            std::copy(in.begin() + (size_t(y) * wide) * 3, in.begin() + (size_t(y) * wide + width) * 3, out.begin() + size_t(y) * width * 3);
        return out;
    }
    // A half-size picture back at its own size, bilinearly.
    static std::vector<float> upscale(const std::vector<float>& half, U32 w, U32 h, U32 width, U32 height) {
        std::vector<float> out(size_t(width) * height * 3);
        for (U32 y = 0; y < height; ++y) {
            const float fy = std::clamp((y + 0.5f) * 0.5f - 0.5f, 0.0f, float(h - 1));
            const U32 y0 = U32(fy), y1 = std::min(y0 + 1, h - 1);
            const float ty = fy - float(y0);
            for (U32 x = 0; x < width; ++x) {
                const float fx = std::clamp((x + 0.5f) * 0.5f - 0.5f, 0.0f, float(w - 1));
                const U32 x0 = U32(fx), x1 = std::min(x0 + 1, w - 1);
                const float tx = fx - float(x0);
                for (int c = 0; c < 3; ++c) {
                    auto at = [&](U32 xx, U32 yy) { return half[(size_t(yy) * w + xx) * 3 + c]; };
                    const float top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
                    const float bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
                    out[(size_t(y) * width + x) * 3 + c] = top + (bottom - top) * ty;
                }
            }
        }
        return out;
    }

    DenoiseEngine engine_, half_;
    bool said_ = false;
    Publish publish_;
    std::thread thread_;
    std::mutex mutex_, deviceMutex_;
    std::condition_variable wake_, idle_;
    Picture waiting_;
    bool hasWaiting_ = false, busy_ = false, quit_ = false;
    std::string error_;
    std::atomic<double> ms_{0.0};
    std::atomic<unsigned> count_{0};
};

int session(const Args& args, const fs::path& directory) {
    // The host may end without telling the renderer to: the renderer then ends itself.
    if (const char* host = std::getenv("MOONRAY_MODO_HOST")) {
        if (HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, DWORD(std::strtoul(host, nullptr, 10)))) {
            std::thread([process] {
                WaitForSingleObject(process, INFINITE);
                TerminateProcess(GetCurrentProcess(), 0);
            }).detach();
        }
    }
    const fs::path folder = executableFolder();
    const fs::path mailbox = directory / "command.txt";
    ModoSceneCommand command(std::getenv("MOONRAY_MODO_COMMAND"));
    auto waiting = [&] { return command.enabled() ? command.ready() : fs::exists(mailbox); };
    auto event = [](const char* kind, const std::string& id) { modoProtocolLine(std::string("@@MODO_SESSION ") + kind + " " + id); };
    std::string id = std::getenv("MOONRAY_MODO_GENERATION") ? std::getenv("MOONRAY_MODO_GENERATION") : "0";
    const bool useShared = std::getenv("MOONRAY_MODO_SHARED") != nullptr;
    // The investigation switches: CPU only or GPU only (0 or 1, else both), the adaptive pass chain on the GPU
    // (the fastest, its tiles unknown to the host) and the progressive pictures' interval.
    int mode = std::getenv("XPU2_SESSION_MODE") ? std::atoi(std::getenv("XPU2_SESSION_MODE")) : 2;
    // Cards, but none XPU2's programs run on (gpu::supported): both becomes the processor alone; the cards alone cannot be.
    if (mode != 0 && gpu::cardCount() > 0 && !gpu::anySupported()) {
        if (mode == 1) {
            fallback("XPU2 cannot use " + olderCards() + ": it needs an RTX 20 series card or newer. Choose the processor in "
                     "System > Preferences > MoonRay > XPU2 > Device Management");
            return 0;
        }
        std::printf("MoonRay XPU2: %s is older than XPU2's GPU programs run on; the processor renders\n", olderCards().c_str());
        mode = 0;
    }
    const bool deviceChain = envOn("XPU2_SESSION_CHAIN", false);
    // Partial shading (texture misses finished a level up, rendered again in full later; off: they wait for the tile).
    const bool partial = envOn("XPU2_SESSION_PARTIAL", true);
    // Adaptive frames: cellular generations (the default), or MoonRay's error trees (XPU2_SESSION_ADAPTIVE=trees).
    const bool cellular = !(std::getenv("XPU2_SESSION_ADAPTIVE") && std::string(std::getenv("XPU2_SESSION_ADAPTIVE")) == "trees");
    // Frames by sampling generations with a GPU: the CPU lane's workers take chunks too (off: the GPU takes them all).
    const bool generationsCpu = envOn("XPU2_SESSION_ADAPTIVE_CPU", true);
    const double previewSeconds = std::getenv("XPU2_SESSION_PREVIEW_MS") ? std::atof(std::getenv("XPU2_SESSION_PREVIEW_MS")) / 1000.0 : 0.1;
    std::cout << "MoonRay XPU2 preview session: " << (mode == 0 ? "CPU only" : mode == 1 ? "GPU only" : "CPU and GPU")
              << ", adaptive passes " << (deviceChain ? "on the GPU" : "on the host") << std::endl;

    Scene scene;
    // A render on its own (moonray_xpu2 render) has no one to show a coarse first pass to.
    scene.coarseFirst = envOn("XPU2_SESSION_COARSE_FIRST", true) && !standalone().on;
    scene.dso = folder;
    scene.staging = directory / "xpu2";
    std::error_code ignored;
    fs::remove_all(scene.staging, ignored);
    fs::create_directories(scene.staging);
    cpu::sequenceDirectory() = folder;
    std::unique_ptr<async::GpuLane> gpu;
    std::unique_ptr<async::Renderer> renderer;
    double deviceRatio = 0;  // the lanes' measured rate ratio, from one scene's renderer to the next
    cpu::PlanView gpuPlan;
    bool gpuUsable = true;  // the GPU lane renders the scene (cpuOnly empty)
    // Realtime's denoised pictures (RealtimeDenoiser), made once one is asked for. The shared picture is the session's
    // and the denoiser's both, one at a time; the denoiser's goes out only while its frame is the one rendering. (The
    // lock before the picture: its fade's ticker holds it till the picture is gone.)
    std::mutex sharedMutex;
    FadingShared shared;
    Outlines outlines(envOn("MOONRAY_MODO_BUCKETS", false));
    Checkpoints checkpoints;  // Safe Denoising's saves
    std::string liveId;
    const bool realtimeDenoise = envOn("XPU2_SESSION_RT_DENOISE", true);
    // Rhea's completion fade in Denoised Beauty (rhea/DESIGN.md 29): the last denoised picture published, where a fade
    // starts; the fade cross-fades it into the next, denoised once. (Before the denoiser: its callback writes it.)
    struct DenoisedPicture {
        std::vector<float> rgb;
        U32 w = 0, h = 0;
        std::string id;
        bool ready = false;
    };
    std::mutex denoisedMutex;
    DenoisedPicture lastDenoised;
    std::unique_ptr<RealtimeDenoiser> denoiser;
    std::string denoiserError;
    // XPU2 RT (Rhea) (rhea/rhea_realtime.h, rhea/DESIGN.md 21): realtime by persistent probes where the scene lets it
    // (XPU2_SESSION_RT_ENGINE=rhea, the kit's default), XPU2's own realtime frame elsewhere. Its probes live from frame to
    // frame: a moved camera keeps them (their light fades), any other edit forgets them. Where they do not hold, a pixel
    // is XPU2's samples alone, and at rest XPU2's samples pile up until phase 1 weighs nothing: no restart either way.
    const char* rtEngine = std::getenv("XPU2_SESSION_RT_ENGINE");
    const bool rheaWanted = rtEngine && std::string(rtEngine) == "rhea";
    rhea::Realtime rheaView;
    // Rhea's radiance cache (rhea/rhea_cache.h): what the store learned of a scene kept for realtime turned on again on it,
    // in memory or on disk (XPU2_SESSION_RHEA_CACHE), flushed by the kit (flush.stamp).
    rhea::StoreCache rheaCache;
    bool rheaCacheSaid = false;
    std::string rheaRefused = "-";  // why the last realtime scene was XPU2's ("": Rhea's), said when it changes
    const void* rheaGeometry = nullptr;
    // A drag (rheaFrames): when the last camera move came, whether Rhea's frame for it was stopped by the next, and what
    // Rhea's frame last cost.
    std::chrono::steady_clock::time_point rheaLastMove{};
    bool rheaMoveSeen = false, rheaFrameStopped = false;
    // The last frame stopped before XPU2's picture had faded in whole: its warp, or the fade part way, still on screen.
    bool rheaUnfinished = false;
    // Whether the last phase one picture (the drag's, streamed) was drawn to its end, and how many of its pictures were shown.
    bool rheaPhaseOneDone = true;
    unsigned rheaStagesShown = 0;
    double rheaFrameCost = 0;
    // Rhea's phase one shown ahead of the GPU this frame (rheaEarlyPhaseOne): rheaFrames does not make it again.
    bool rheaEarlyDone = false;
    // Phase one's picture faded in over the one on screen (FadingShared, rhea/DESIGN.md 33; the user, 2026-11-26: "have
    // the light cache in rhea fade in as well"): this command's phase one replaces another picture rather than following
    // the camera (the store taken back from the radiance cache, realtime turned on, an edit or its undo), not a camera
    // move nor a drag's step. XPU2_SESSION_RHEA_CACHE_FADE: its seconds (0.4; 0: shown at once, as before).
    bool rheaFadeIn = false;
    const double rheaCacheFade = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_CACHE_FADE");
        return v ? std::clamp(std::atof(v), 0.0, 10.0) : 0.4;
    }();
    // A drag's first picture faded in over the one on screen too (the user, 2026-11-28: "the first pixel image should fade
    // in quickly when the user starts dragging"), quicker: XPU2_SESSION_RHEA_DRAG_FADE_IN seconds (0: at once, the default; the user tried 0.15 and 0.3 and found the fade "too intrusive"). The
    // drag's next steps go on with that fade rather than end it.
    const double rheaDragFadeIn = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_DRAG_FADE_IN");
        return v ? std::clamp(std::atof(v), 0.0, 10.0) : 0.0;
    }();
    double rheaFadeSeconds = rheaCacheFade;  // the fade rheaFadeIn begins: the cache's, or a drag's first step's
    bool rheaWasDragging = false;            // the last command was a drag's step
    // The GPU's launches out (a stopped frame's, abandoned: RenderOptions::abandonOnCancel) finished, every card's.
    auto drainGpu = [&] {
        if (!gpu) return;
        async::Completion c;
        while (gpu->inFlight())
            if (!gpu->poll(c)) std::this_thread::yield();
        for (const auto& f : gpu->followers()) {
            f->use();
            while (f->inFlight())
                if (!f->poll(c)) std::this_thread::yield();
        }
        if (!gpu->followers().empty()) gpu->use();
    };
    // The command now applied is a step of a drag the kit follows (its fifth line "drag": XPU2 RT, the mouse still held). Rhea
    // shows its phase one alone for it and XPU2 waits for the release (the user, 2026-11-22: "if we remove phase 2, and have
    // Rhea phase 1 use both gpu/cpu, i think that's where we need to go": no XPU2 during drags, XPU2 after the release).
    bool rheaDragStep = false;
    // XPU2_SESSION_RHEA_DRAG_ALONE=0: XPU2's frame after each step as before. XPU2_SESSION_RHEA_DRAG_WAIT: the longest a step
    // holds XPU2 back (5 s): the mouse held still that long is a camera at rest, and XPU2's frame begins.
    const bool rheaDragAlone = envOn("XPU2_SESSION_RHEA_DRAG_ALONE", true);
    // A drag's step draws its phase one to the end (about 30 ms) though the next step has come: stopped at its coarse
    // picture, a step slower to come than the next (the user's sea, re-tessellated) showed only that blur, its silhouettes
    // in steps ("a batch of spikes around the dragon"). XPU2_SESSION_RHEA_DRAG_FINISH=0: stopped where the next comes.
    const bool rheaDragFinish = envOn("XPU2_SESSION_RHEA_DRAG_FINISH", true);
    // A drag's view the store hardly knows (the user, 2026-11-22: "when the user spins the camera towards behind the object,
    // Rhea should detect when it gets blotchy and immediately accumulate the cache"): past this share of phase one's rays
    // unknown to the store, the step does not wait for the next with the card idle: XPU2's frame begins at once, its least
    // known regions first, and the store learns from its samples (Realtime::learn) until the next step stops it.
    // XPU2_SESSION_RHEA_FILL_UNKNOWN (0.3; 1: never).
    const double rheaFillUnknown = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_FILL_UNKNOWN");
        return v ? std::clamp(std::atof(v), 0.0, 1.0) : 0.3;
    }();
    bool rheaFilling = false;  // this frame: a drag's step filling the store
    // The plan of the last Rhea frame a command stopped with its GPU launches left out (RenderOptions::abandonOnCancel):
    // they finish behind it and their samples stay in the card's film until its next frame begins. Harvested once the
    // next command's phase one is out and the launches are drained (rheaHarvest): on the user's car a launch outlasted a
    // drag's step, and every fill step's samples were thrown away.
    cpu::PlanView rheaHarvestPlan;
    size_t rheaHarvested = 0;  // pixels learned from harvests, since the session began
    auto rheaHarvest = [&]() -> size_t {
        const cpu::PlanView hp = std::move(rheaHarvestPlan);
        rheaHarvestPlan.reset();
        if (!hp || !gpu || !gpuUsable || !gpu->followers().empty() || gpu->inFlight() || !rheaView.op.learnRaw || !scene.plan ||
            !scene.cpuScene || hp->aovs != scene.plan->aovs || hp->width != scene.plan->width || hp->height != scene.plan->height)
            return 0;
        const aov::Tables& t = scene.cpuScene->aovTables;
        const size_t n = size_t(hp->width) * hp->height;
        gpu->use();
        gpu->downloadFilm();
        while (!gpu->filmReady()) std::this_thread::yield();
        const double* sums = gpu->sums();
        const U32* counts = gpu->counts();
        const float* aovs = gpu->aovs();
        if (!sums || !counts || !aovs || !t.channels) return 0;
        // The film resolved as XPU2's frames resolve it (Renderer::resolveAovValues): the beauty and each output's
        // average over the pixel's samples, the min and max as they are.
        async::RenderResult h;
        h.rgba.assign(n * 4, 0.0f), h.counts.assign(counts, counts + n), h.aov.assign(n * t.channels, 0.0f);
        const unsigned consistent = hp->adaptive ? std::max(2u, hp->minSamples) : hp->spp;
        size_t any = 0;
        for (size_t i = 0; i < n; ++i) {
            const double w = double(counts[i]);
            if (!(w > 0)) continue;
            ++any;
            for (int c = 0; c < 4; ++c) h.rgba[i * 4 + c] = float(sums[i * 4 + c] / w);
            const float* a = aovs + i * t.channels;
            float* o = h.aov.data() + i * t.channels;
            for (U32 k = 0; k < t.count; ++k) {
                const aov::Entry& e = t.entries[k];
                for (U32 c = 0; c < e.channels; ++c) {
                    const double v = a[e.offset + c];
                    double r = v;
                    if (e.type != aov::TypeVisibility && std::isfinite(v)) {
                        if (e.filter == aov::FilterAvg) r = v / w;
                        else if (e.filter == aov::FilterConsistent) r = v / double(consistent);
                    }
                    o[e.offset + c] = float(r);
                }
            }
        }
        if (!any) return 0;
        rheaView.learnBegin();
        const size_t learned = rheaView.learn(*hp, h, scene.cpuScene.get());
        rheaHarvested += learned;
        return learned;
    };
    double rheaKnown = 0;      // the share of the last phase one's rays the store knew
    // Rhea's state for the kit's status line (native.execution_status, in place of XPU2's): how much of the view the store
    // knew, and whether XPU2 is teaching it now. "@@MODO_XPU2 RHEA <known percent> <learning 0|1>".
    auto rheaStatus = [&](double known, bool learning) {
        char line[64];
        std::snprintf(line, sizeof line, "@@MODO_XPU2 RHEA %d %d", int(std::lround(std::clamp(known, 0.0, 1.0) * 100.0)), learning ? 1 : 0);
        modoProtocolLine(line);
    };
    const double rheaDragWait = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_DRAG_WAIT");
        return v ? std::max(0.0, std::atof(v)) : 5.0;
    }();
    // Phase one's first hits on the graphics card (async::GpuLane::firstHits, rhea::ObjectWarp::cardTrace): where the card's
    // scene is the CPU's (the same meshes: a camera move), it renders all of it (nothing left to the CPU alone), and it has
    // nothing of a frame's out; else the CPU traces them. XPU2_SESSION_RHEA_GPU_HITS=0: the CPU always.
    const bool rheaCardHits = envOn("XPU2_SESSION_RHEA_GPU_HITS", true);
    // The store on the card too, its lookups beside the first hits (rhea/DESIGN.md 37). XPU2_SESSION_RHEA_GPU_STORE=0: the
    // CPU's lookups (the fallback, and where the card is not used).
    const bool rheaCardStore = envOn("XPU2_SESSION_RHEA_GPU_STORE", true);
    std::vector<std::pair<size_t, size_t>> rheaCardPages;
    size_t rheaCardSent = 0;          // the bytes of the store last sent to the card
    double rheaCardSyncSeconds = 0;   // and the time that took, with the view's settings
    // Rhea Draft (rhea/DESIGN.md 42): on by the environment or by the kit's Draft (draft.txt in the session's folder: "on",
    // and a region's left, top, right and bottom as fractions where one is drawn, or "off"); its line colour, samples a
    // pixel, crease; whether XPU2's picture fades in.
    bool rheaDraftEnv = false, rheaDraftXpu2 = true, rheaDraftOn = false;
    // The settle into the radiance cache: none (the user, 2026-12-03, of the Hyundai after a drag: the picture between the
    // vector look and the unbiased frame "is awful"; the store's colours, learned from another view of a glossy car,
    // came in as blotches and its cell sizes as arcs on the backdrop). The vector look stays until XPU2's picture fades
    // in over it. XPU2_SESSION_RHEA_DRAFT_SETTLE=3: the 3 s settle of 2026-11-29.
    double rheaDraftSettle = 0.0;
    float rheaDraftLine[3] = {0, 0, 0};
    int rheaDraftSamples = 2;  // 2 x 2: thin lines (one pixel) drawn smooth, not stepped
    double rheaDraftCrease = 0.82;
    double rheaDraftRegion[4] = {0, 0, 1, 1};
    bool rheaDraftRegionOn = false;
    std::string rheaDraftText;
    // draft.txt read again; true where it changed.
    auto rheaReadDraft = [&]() -> bool {
        std::string text;
        {
            std::ifstream f(directory / "draft.txt");
            std::getline(f, text);
        }
        const bool changed = text != rheaDraftText;
        rheaDraftText = text;
        std::istringstream in(text);
        std::string word;
        in >> word;
        rheaDraftOn = rheaDraftEnv || word == "on";
        // Rhea's style after it (Preferences: Rhea style; the user, 2026-12-03): "vector", its vector gradient with the
        // outlines at full strength, or "vanilla", the radiance cache as it is with the outlines greying with distance.
        // None given: the environment's (XPU2_SESSION_RHEA_DRAFT_VECTOR, on unless 0).
        if (in.peek() == ' ') {
            const std::streampos at = in.tellg();
            std::string style;
            in >> style;
            if (style == "vector" || style == "vanilla")
                rheaView.objectWarp.op.vector = style == "vector";
            else
                in.seekg(at);
        }
        double r[4];
        rheaDraftRegionOn = rheaDraftOn && word == "on" && (in >> r[0] >> r[1] >> r[2] >> r[3]) && r[2] > r[0] && r[3] > r[1] &&
                            !(r[0] <= 0 && r[1] <= 0 && r[2] >= 1 && r[3] >= 1);
        if (rheaDraftRegionOn)
            for (int k = 0; k < 4; ++k) rheaDraftRegion[k] = std::clamp(r[k], 0.0, 1.0);
        rhea::ObjectWarp::Options& wo = rheaView.objectWarp.op;
        wo.draft = rheaDraftOn, wo.lineSamples = rheaDraftSamples, wo.lineCrease = rheaDraftCrease;
        for (int k = 0; k < 3; ++k) wo.lineColour[k] = rheaDraftLine[k];
        rheaView.op.draft = rheaDraftOn;
        return changed;
    };
    // Phase one given the card (on, where it may), or not (its view done): its three ways in (rhea::ObjectWarp).
    auto rheaUseCard = [&](bool on) {
        rhea::ObjectWarp& ow = rheaView.objectWarp;
        ow.cardTrace = nullptr, ow.cardBegin = nullptr, ow.cardEnd = nullptr, ow.cardStore = nullptr, ow.cardSmooth = nullptr, ow.cardLines = nullptr;
        if (!on || !rheaCardHits || !gpu || !gpuUsable || !gpuPlan || !scene.plan || !scene.cpuScene || scene.plan->cpuOnlyMeshes != 0 ||
            sceneHasCpuAloneObjects || !async::CpuScene::sameGeometry(*gpuPlan, *scene.plan))
            return;
        ow.cardTrace = [&](const surface::Ray* rays, size_t count, resume::Hit* hits, rheastore::Look* looks) {
            gpu->use();
            return gpu->firstHits(rays, count, hits, looks);
        };
        ow.cardBegin = [&](const surface::Ray* rays, size_t count, bool looks) {
            gpu->use();
            return gpu->firstHitsBegin(rays, count, looks);
        };
        ow.cardEnd = [&](resume::Hit* hits, rheastore::Look* looks) { return gpu->firstHitsEnd(hits, looks); };
        // The store's lookups on the card beside its first hits (rhea/DESIGN.md 37): its copy brought up to date (the
        // pages of cells written since the last sending, or the whole after it grew), then this view's settings.
        // Rhea Draft's lines on the card (launch mode 7), where it takes them.
        ow.cardLines = [&](const surface::Camera& camera, const rheastore::LineSettings& ls, float* out) {
            gpu->use();
            return gpu->rheaLines(camera, ls, out);
        };
        // The smoothing on the card too (launch mode 6), where it takes it. XPU2_SESSION_RHEA_SMOOTH_CARD=0: the CPU's.
        if (envOn("XPU2_SESSION_RHEA_SMOOTH_CARD", true))
            ow.cardSmooth = [&](const rheastore::SmoothNode* nodes, float* light, const rheastore::SmoothParams& sp, int passes) {
                gpu->use();
                return gpu->rheaSmooth(nodes, light, sp, passes);
            };
        if (rheaCardStore)
            ow.cardStore = [&](const rheastore::View& v) {
                const auto began = Clock::now();
                gpu->use();
                const auto& slots = rheaView.store.cardSlots();
                const auto& extras = rheaView.store.cardExtras();
                const auto& grads = rheaView.store.cardGrads();
                const bool whole = rheaView.store.cardChanges(rheaCardPages);
                rheaCardSent = gpu->rheaStoreSync(slots.data(), extras.size() == slots.size() ? extras.data() : nullptr, slots.size(), whole, rheaCardPages,
                                                  rheaView.store.op.sparse && grads.size() == slots.size() ? grads.data() : nullptr);
                const bool ok = gpu->rheaStoreView(v);
                rheaCardSyncSeconds = std::chrono::duration<double>(Clock::now() - began).count();
                return ok;
            };
    };
    // Learning ahead of the camera (rhea/DESIGN.md 36; the user, 2026-11-27: "Rhea only learns what it has shown"; behind
    // the car 55% of a drag's view had never been seen). Once XPU2's frame at rest has ended and no command waits, a few
    // cheap frames of XPU2's (rheaAheadSpp samples a pixel) from views turned about the point the camera looks at, the
    // views the store knows least first (a coarse grid of first hits looked up in it), toward the way the camera last
    // turned, nearer turns before farther; each frame's samples go into the store by Realtime::learn. A command stops one
    // at once (its GPU launches left to finish behind it, as a stopped frame's: drained after the next phase one, their
    // samples harvested); the card's camera is put back before it renders anything else. Once a rest, at most
    // rheaAheadViews frames. XPU2_SESSION_RHEA_LEARN_AHEAD (off), _AHEAD_VIEWS (6), _AHEAD_SPP (1).
    const bool rheaAhead = envOn("XPU2_SESSION_RHEA_LEARN_AHEAD", false);
    const unsigned rheaAheadViews = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_AHEAD_VIEWS");
        return v ? unsigned(std::clamp(std::atoi(v), 0, 32)) : 6u;
    }();
    const unsigned rheaAheadSpp = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_AHEAD_SPP");
        return v ? unsigned(std::clamp(std::atoi(v), 1, 64)) : 1u;
    }();
    // Its frames' fireflies held to this many times the median luminance about them (Realtime::learn's despeckle;
    // XPU2_SESSION_RHEA_AHEAD_DESPECKLE, 0 none): one sample's on a glossy car made the store's cells thousands of times
    // too bright.
    const double rheaAheadDespeckle = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_AHEAD_DESPECKLE");
        return v ? std::max(0.0, std::atof(v)) : 2.0;
    }();
    // And into cells this many sizes coarser than their pixels' (XPU2_SESSION_RHEA_AHEAD_COARSER, 2: four times as wide):
    // a sample a pixel, its noise averaged over sixteen times the pixels a cell.
    const int rheaAheadCoarser = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_AHEAD_COARSER");
        return v ? std::clamp(std::atoi(v), 0, 6) : 2;
    }();
    const void* rheaAheadFor = nullptr;   // the plan whose rest was learned ahead of (once a rest)
    bool rheaAheadCard = false;           // the card's camera an ahead frame's: put back (gpuPlan's) once its launches are in
    std::unique_ptr<async::Renderer> rheaAheadRenderer;  // a stopped ahead frame's, kept until its launches are drained
    // The camera's last move (its origins before and after), for the way it turned.
    surface::V3 rheaMoveFrom{}, rheaMoveTo{};
    bool rheaMoved = false;
    // A plan's camera moved to camera-to-world cm (rows, MoonRay's row vectors), as cpu::updateCamera makes it for a still
    // camera (no motion blur): render space the camera's.
    auto rheaCameraAt = [](surface::Camera& camera, const double cm[4][4]) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                camera.cameraToRender.m[i][j] = float(cm[i][j]);
                camera.render2World.m[i][j] = float(cm[i][j]);
                camera.camera2Render.m[i][j] = camera.render2Camera.m[i][j] = i == j ? 1.0f : 0.0f;
            }
    };
    auto rheaPlaceCamera = [&](cpu::Plan& p, const double cm[4][4]) {
        // The rigid inverse: the rotation's transpose, the translation taken back through it.
        double w[4][4] = {};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) w[i][j] = cm[j][i];
        for (int j = 0; j < 3; ++j) w[3][j] = -(cm[3][0] * w[0][j] + cm[3][1] * w[1][j] + cm[3][2] * w[2][j]);
        w[3][3] = 1;
        const double rows[12] = {w[0][0], w[1][0], w[2][0], w[3][0], w[0][1], w[1][1], w[2][1], w[3][1], w[0][2], w[1][2], w[2][2], w[3][2]};
        for (int i = 0; i < 12; ++i) p.worldToRender[i] = float(rows[i]);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) p.world2render[4 * i + j] = w[i][j];
        rheaCameraAt(p.camera, cm);
        p.renderOrigin = surface::V3{float(cm[3][0]), float(cm[3][1]), float(cm[3][2])};
        // A volume whose settings are mapped holds them as at the render origin (cpu::updateCamera): made again there.
        for (auto& v : p.volumes)
            if (v.mapped) {
                const volume::Mapped m = cpu::mappedAt(p, v, p.renderOrigin);
                v.originAttenuation = (v.flags & volume::MatchAlbedo) ? m.albedoColor : m.attenuationColor;
                v.originIntensity = m.attenuationIntensity, v.originFactor = m.attenuationFactor;
            }
    };
    auto rheaLearnAhead = [&]() {
        if (!rheaAhead || !rheaWanted || !scene.plan || !scene.plan->realtime || !scene.cpuScene || rheaAheadFor == scene.plan.get() ||
            !rheaAheadViews || rheaView.store.empty())
            return;
        rheaAheadFor = scene.plan.get();
        const cpu::Plan& base = *scene.plan;
        // (Geometry tessellated for the camera is kept as it is, as a drag's steps keep it.)
        const char* refused = !rhea::unsupported(base).empty()                 ? "a camera or plan Rhea does not follow"
                              : base.camera.type != surface::CameraPerspective ? "not a perspective camera"
                              : base.motion.on                                 ? "motion blur"
                                                                               : nullptr;
        if (refused) {
            std::printf("MoonRay XPU2: Rhea: no learning ahead of the camera: %s\n", refused);
            std::fflush(stdout);
            return;
        }
        const auto began = Clock::now();
        rhea::View view;
        if (!view.init(base.camera, base.width, base.height) || view.needsDepthScale()) return;
        // The point the camera looks at: the middle ray's first hit (else the nearest of a few about it).
        async::CpuBackend backend{*scene.cpuScene};
        surface::V3 pivot{};
        bool havePivot = false;
        double nearest = 1e300;
        for (int k = 0; k < 9; ++k) {
            surface::Ray ray;
            const double fx = 0.5 + 0.2 * ((k % 3) - 1), fy = 0.5 + 0.2 * ((k / 3) - 1);
            if (!view.ray(fx * base.width, fy * base.height, ray)) continue;
            ray.mask = 1u;
            const resume::Hit h = backend.trace(ray);
            if (h.geom == ~0u) continue;
            const double d = view.depthOf(view.camera(h.point));
            if (k == 4 || d < nearest) pivot = h.point, havePivot = true, nearest = k == 4 ? -1.0 : d;
            if (k == 4) break;
        }
        if (!havePivot) return;
        double cm[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) cm[i][j] = base.camera.cameraToRender.m[i][j];
        // The way the camera last turned about the pivot (the sign of the turn about the vertical), 0 unknown.
        double turned = 0;
        if (rheaMoved) {
            const double ax = rheaMoveFrom.x - pivot.x, az = rheaMoveFrom.z - pivot.z, bx = rheaMoveTo.x - pivot.x, bz = rheaMoveTo.z - pivot.z;
            const double c = az * bx - ax * bz;
            turned = c > 0 ? 1.0 : c < 0 ? -1.0 : 0.0;
        }
        // A view turned by a about the vertical through the pivot: cm * T(-pivot) * Ry(a) * T(pivot) (row vectors).
        auto turnedBy = [&](double a, double out[4][4]) {
            const double c = std::cos(a), s = std::sin(a);
            const double R[3][3] = {{c, 0, -s}, {0, 1, 0}, {s, 0, c}};
            for (int i = 0; i < 4; ++i) {
                double v[3] = {cm[i][0], cm[i][1], cm[i][2]};
                if (i == 3) v[0] -= pivot.x, v[1] -= pivot.y, v[2] -= pivot.z;
                double r[3];
                for (int j = 0; j < 3; ++j) r[j] = v[0] * R[0][j] + v[1] * R[1][j] + v[2] * R[2][j];
                if (i == 3) r[0] += pivot.x, r[1] += pivot.y, r[2] += pivot.z;
                for (int j = 0; j < 3; ++j) out[i][j] = r[j];
                out[i][3] = cm[i][3];
            }
        };
        // Each turn's share of a coarse grid the store does not know (environment rays known), its score.
        struct Candidate {
            double angle, unknown, score;
        };
        std::vector<Candidate> candidates;
        const double pi = 3.14159265358979323846;
        const rhea::ObjectStore& store = rheaView.store;
        for (const double deg : {25.0, -25.0, 50.0, -50.0, 80.0, -80.0, 115.0, -115.0, 150.0, -150.0, 180.0}) {
            const double a = deg * pi / 180.0;
            double m[4][4];
            turnedBy(a, m);
            surface::Camera probe = base.camera;
            rheaCameraAt(probe, m);
            rhea::View pv;
            if (!pv.init(probe, base.width, base.height)) continue;
            const double angle = rhea::ObjectStore::pixelAngle(pv);
            size_t rays = 0, unknown = 0;
            for (unsigned j = 0; j < 18; ++j)
                for (unsigned i = 0; i < 32; ++i) {
                    surface::Ray ray;
                    if (!pv.ray((i + 0.5) * base.width / 32.0, (j + 0.5) * base.height / 18.0, ray)) continue;
                    ray.mask = 1u;
                    const resume::Hit h = backend.trace(ray);
                    ++rays;
                    if (h.geom == ~0u) continue;
                    const double d = pv.depthOf(pv.camera(h.point));
                    const rhea::D3 nn = pv.toward(rhea::D3{h.normal.x, h.normal.y, h.normal.z}, h.point);
                    float rgb[3], conf = 0;
                    int up = 0;
                    const bool found = store.lookup(h.point, nn, rhea::D3{ray.direction.x, ray.direction.y, ray.direction.z},
                                                    rhea::ObjectStore::footprint(pv, angle, d), rgb, conf, &up, 5, h.geom + 1);
                    if (!(found && (up <= 1 || (up <= 3 && conf >= 0.15)))) ++unknown;
                }
            if (!rays) continue;
            const double u = double(unknown) / double(rays);
            const double toward = turned != 0 && (a > 0) == (turned > 0) ? 1.5 : turned != 0 ? 0.75 : 1.0;
            candidates.push_back({a, u, u * toward / (1.0 + std::fabs(a) / pi)});
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& x, const Candidate& y) { return x.score > y.score; });
        const double chosen = std::chrono::duration<double>(Clock::now() - began).count();
        unsigned frames = 0;
        size_t learnedHere = 0;
        double rendered = 0;
        for (const Candidate& c : candidates) {
            if (frames >= rheaAheadViews || c.unknown < 0.05 || waiting()) break;
            double m[4][4];
            turnedBy(c.angle, m);
            auto p = std::make_shared<cpu::Plan>(base);
            rheaPlaceCamera(*p, m);
            p->spp = rheaAheadSpp, p->adaptive = false, p->sampleBudget = 0;
            renderer.reset();  // the session's renderer is made again for its next frame
            auto aheadScene = std::make_unique<async::CpuScene>(p, std::move(*scene.cpuScene));
            const bool card = gpu && gpuUsable && gpuPlan;
            if (card) gpu->updateCamera(p), rheaAheadCard = true;
            async::RenderResult x;
            {
                auto r = std::make_unique<async::Renderer>(p, *aheadScene, card ? gpu.get() : nullptr);
                async::RenderOptions o;
                o.threads = args.threads ? args.threads : multi::logicalProcessors();
                o.mode = card ? mode : 0;
                o.deviceChain = deviceChain, o.cellular = cellular, o.generationsCpu = generationsCpu, o.partial = partial;
                o.abandonOnCancel = true;
                async::Watch w;
                w.stop = waiting;
                w.previewSeconds = 1e9;
                o.watch = &w;
                const auto t = Clock::now();
                x = r->render(o);
                rendered += std::chrono::duration<double>(Clock::now() - t).count();
                if (x.cancelled && card) {
                    rheaAheadRenderer = std::move(r);    // its launches finish behind it (drained after the next phase one)
                    rheaHarvestPlan = p;                 // and their samples harvested
                }
            }
            // A frame of its own: its samples all new (learn counts what it learned of each pixel since learnBegin).
            if (!x.failed) {
                rheaView.learnBegin();
                learnedHere += rheaView.learn(*p, x, aheadScene.get(), rheaAheadDespeckle, rheaAheadCoarser);
            }
            scene.cpuScene = std::make_unique<async::CpuScene>(scene.plan, std::move(*aheadScene));
            if (card && !x.cancelled) gpu->updateCamera(gpuPlan), rheaAheadCard = false;
            ++frames;
            std::printf("MoonRay XPU2: Rhea: learned ahead of the camera: turned %.0f degrees (%.0f%% of it unknown), %u samples a pixel%s\n",
                        c.angle * 180.0 / pi, c.unknown * 100.0, rheaAheadSpp, x.cancelled ? ", stopped by a command" : "");
            if (x.cancelled) break;
        }
        if (frames)
            std::printf("MoonRay XPU2: Rhea: learned ahead: %u frames, %zu pixels, rendered in %.2f s, views chosen in %.1f ms (%zu cells now)\n",
                        frames, learnedHere, rendered, chosen * 1e3, rheaView.store.cells());
        std::fflush(stdout);
    };
    // Rhea learning as the user drags (the user, 2026-11-29: "rhea learn as the user drags around the scene"; "xpu2 could
    // still send out radiance bounces only during drag and rhea will pick that up"). A drag's step, its phase one on
    // screen, holds the card idle until the next command: there, a burst of XPU2's samples from the step's own view (as an
    // ahead frame: rheaAheadSpp a pixel, despeckled, into coarser cells), never shown, for at most rheaDragLearnMs or until
    // the next command, whichever is first. Stopped by a command, its launches finish behind it and are harvested after the
    // next step's phase one (as an ahead frame's); stopped by its budget, they are drained and harvested at once. Once a step:
    // its view again would be the same samples. XPU2_SESSION_RHEA_DRAG_LEARN (on), XPU2_SESSION_RHEA_DRAG_LEARN_MS (40).
    const bool rheaDragLearn = envOn("XPU2_SESSION_RHEA_DRAG_LEARN", true);
    const double rheaDragLearnMs = [] {
        const char* v = std::getenv("XPU2_SESSION_RHEA_DRAG_LEARN_MS");
        return v ? std::clamp(std::atof(v), 1.0, 5000.0) : 40.0;
    }();
    size_t rheaDragLearned = 0;
    unsigned rheaDragBursts = 0;
    // Items moved by their transforms in this command (Scene::placementEdit), drawn as a camera move is: phase one from the
    // store through the CPU's scene as it now stands, ahead of the GPU, and XPU2 held through a drag. The warp alone would
    // leave the item where it was (it moves the last picture for the camera). XPU2_SESSION_RHEA_ITEM_MOVES=0: an edit, as
    // before (the last picture held until XPU2's frame fades in).
    auto rheaItemMoves = [&]() { return scene.placementEdit && envOn("XPU2_SESSION_RHEA_ITEM_MOVES", true); };
    auto rheaLearnDrag = [&]() {
        if (!rheaDragLearn || !rheaWanted || !scene.plan || !scene.plan->realtime || !scene.cpuScene || waiting() ||
            !rheaView.op.learnRaw || !rhea::unsupported(*scene.plan).empty() || scene.plan->motion.on)
            return;
        // Only what the store does not know (the user: "the learning burst must be in areas that are not learned"): the
        // step's picture's unknown and doubted pixels, as a pixel sample map; none: no burst.
        size_t unknown = 0;
        std::vector<unsigned> map = rheaView.unknownSamples(scene.plan->width, scene.plan->height, rheaAheadSpp, unknown);
        if (map.empty() || !unknown) return;
        auto p = std::make_shared<cpu::Plan>(*scene.plan);
        p->spp = rheaAheadSpp, p->adaptive = false, p->sampleBudget = 0;
        p->pixelSamples = std::move(map);
        p->fullSamples.clear();
        renderer.reset();  // the session's renderer is made again for its next frame (the release makes it)
        auto learnScene = std::make_unique<async::CpuScene>(p, std::move(*scene.cpuScene));
        const bool card = gpu && gpuUsable && gpuPlan;
        if (card) gpu->updateCamera(p);
        async::RenderResult x;
        bool byCommand = false;
        {
            auto r = std::make_unique<async::Renderer>(p, *learnScene, card ? gpu.get() : nullptr);
            async::RenderOptions o;
            o.threads = args.threads ? args.threads : multi::logicalProcessors();
            o.mode = card ? mode : 0;
            o.deviceChain = deviceChain, o.cellular = cellular, o.generationsCpu = generationsCpu, o.partial = partial;
            o.abandonOnCancel = true;
            const auto began = Clock::now();
            async::Watch w;
            w.stop = [&] {
                if (waiting()) return byCommand = true;
                return std::chrono::duration<double, std::milli>(Clock::now() - began).count() > rheaDragLearnMs;
            };
            w.previewSeconds = 1e9;
            o.watch = &w;
            x = r->render(o);
            if (x.cancelled && card) {
                rheaHarvestPlan = p;  // the launches' samples, into the store
                if (byCommand) rheaAheadRenderer = std::move(r), rheaAheadCard = true;  // drained after the next phase one
                else drainGpu();                                                       // finished now (r let go below)
            }
        }
        if (!x.failed) {
            rheaView.learnBegin();
            rheaDragLearned += rheaView.learn(*p, x, learnScene.get(), rheaAheadDespeckle, rheaAheadCoarser);
        }
        scene.cpuScene = std::make_unique<async::CpuScene>(scene.plan, std::move(*learnScene));
        if (card && !rheaAheadCard) gpu->updateCamera(gpuPlan);
        if (rheaHarvestPlan && !byCommand) rheaHarvest();
        ++rheaDragBursts;
    };
    // Rhea's phase one for a camera move before any of the GPU's work (the user's car, 2026-11-22: "a camera move in that
    // car scene takes about 2-3 seconds to update": the stopped frame's GPU launches, 0.25 to 1.3 s there, had come first,
    // then the GPU's new camera, and only then the picture). From the CPU's scene and the surfaces' colours alone, in the
    // view the kit shows where it is the beauty or the denoised beauty: shown as it is (the surfaces' colours are smooth;
    // the denoiser is the GPU's), and in the denoised view the picture later fades start from. False: not shown here.
    auto rheaEarlyPhaseOne = [&]() -> bool {
        if (!useShared || !scene.plan || !scene.cpuScene) return false;
        rheaReadDraft();
        std::string key = "beauty", selected;
        {
            std::ifstream view(directory / "view.txt");
            if (std::getline(view, selected) && !selected.empty()) key = selected;
        }
        if (key != "beauty" && key != "denoised_beauty") return false;
        const U32 w = scene.plan->width, h = scene.plan->height;
        const size_t n = size_t(w) * h;
        std::vector<float> rgb;
        auto show = [&](const async::RenderResult& r) {
            if (r.rgba.size() != n * 4) return;
            rgb.resize(n * 3);
            for (size_t i = 0; i < n; ++i)
                for (int c = 0; c < 3; ++c) {
                    const float v = r.rgba[i * 4 + c];
                    rgb[i * 3 + c] = std::isfinite(v) ? v : 0.0f;
                }
            std::lock_guard<std::mutex> lock(sharedMutex);
            if (rheaFadeIn) {  // from the picture on screen, at phase one's first picture
                rheaFadeIn = false;
                if (shared.begin(key, w, h, rheaFadeSeconds, sharedMutex))
                    std::printf("MoonRay XPU2: Rhea: phase one fades in over the picture on screen (%.2f s)\n", rheaFadeSeconds);
            }
            shared.publish(id, key, w, h, [&](size_t i, float* px) {
                px[0] = rgb[i * 3];
                px[1] = rgb[i * 3 + 1];
                px[2] = rgb[i * 3 + 2];
            });
        };
        auto ready = [&] {
            std::lock_guard<std::mutex> lock(sharedMutex);
            return shared.ready();
        };
        const auto began = std::chrono::steady_clock::now();
        rheaView.traceScene = scene.cpuScene.get();
        unsigned stage = 0;
        bool shownStage = false;
        // A drag's step shows its coarse picture and its finished one, not the rings between (each one the kit's to read
        // and draw while the drag goes on). XPU2_SESSION_RHEA_DRAG_RINGS=1: the rings too.
        const bool ringsShown = !rheaDragStep || envOn("XPU2_SESSION_RHEA_DRAG_RINGS", false);
        rheaView.onStage = [&](const async::RenderResult& picture) {
            ++stage;
            if ((stage == 1 || ringsShown) && ready()) {  // a ring's picture the kit has no room for yet is left out
                show(picture);
                rheaView.publishedWarp();
                shownStage = true;
            }
            return (rheaDragStep && rheaDragFinish) || !waiting();  // the next message come: stopped where it is (not a drag's step)
        };
        rheaUseCard(true);
        // Its rings unseen, a drag's step draws the fine grid as one ring: one fill and one picture pass, not three.
        const unsigned ringsWas = rheaView.op.objectRings;
        if (!ringsShown) rheaView.op.objectRings = 1;
        const async::RenderResult* first = rheaView.warpTo(*scene.plan);
        rheaView.op.objectRings = ringsWas;
        rheaView.onStage = nullptr, rheaView.traceScene = nullptr;
        rheaUseCard(false);
        if (!first) return false;
        if (shownStage) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            while (!ready() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        show(*first);
        rheaView.publishedWarp();
        if (key == "denoised_beauty" && rgb.size() == n * 3) {
            std::lock_guard<std::mutex> lock(denoisedMutex);
            lastDenoised.rgb = rgb, lastDenoised.w = w, lastDenoised.h = h, lastDenoised.id = id, lastDenoised.ready = true;
        }
        rheaPhaseOneDone = rheaView.warpComplete();
        rheaStagesShown = rheaPhaseOneDone ? stage + 1 : stage;
        const rhea::ObjectWarp& ow = rheaView.objectWarp;
        std::printf("MoonRay XPU2: Rhea: the camera's picture ahead of the GPU in %.3f s (first picture %.3f s, %u pictures, %zu rays, "
                    "%zu of them on the graphics card in %.1f ms, %.0f%% of them unknown to the store%s; coarse rays %.1f ms, rings' rays %.1f ms; "
                    "rays made %.1f ms, shaded %.1f ms, fills %.1f ms; coarse picture %.1f ms, rings' pictures %.1f ms, FXAA %.1f ms, shown %.1f ms; "
                    "%zu fine nodes interpolated, chosen in %.1f ms)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(), ow.firstSeconds, ow.stages, ow.rays,
                    ow.cardRays, ow.cardSeconds * 1e3, ow.unknown * 100.0, rheaDragStep ? "; a drag's step" : "", ow.coarseRaySeconds * 1e3,
                    ow.ringRaySeconds * 1e3, ow.rowsSeconds * 1e3, ow.shadeSeconds * 1e3, ow.fillSeconds * 1e3, ow.coarsePictureSeconds * 1e3,
                    ow.ringPictureSeconds * 1e3, ow.fxaaSeconds * 1e3, ow.stageSeconds * 1e3, ow.interpolated, ow.adaptSeconds * 1e3);
        // What of the view the store knew (the radiance cache's measure, rhea/rhea_cache.h): its own colours, the first look's
        // (the store empty), and none.
        std::printf("MoonRay XPU2: Rhea: phase one's view: %.1f%% from the store, %.1f%% first look, %.1f%% unknown (%zu cells)\n",
                    std::max(0.0, 1.0 - ow.unknown - ow.firstLooks) * 100.0, ow.firstLooks * 100.0, ow.unknown * 100.0, rheaView.store.cells());
        // (Short, the harness keeps 400 characters a line.)
        std::printf("MoonRay XPU2: Rhea: phase one %.1f ms: coarse picture %.1f ms, %zu rays, %zu fine nodes interpolated (chosen in %.1f ms), "
                    "shaded %.1f ms, fills %.1f ms, finished picture %.1f ms, FXAA %.1f ms, shown %.1f ms\n",
                    ow.seconds * 1e3, ow.coarsePictureSeconds * 1e3, ow.rays, ow.interpolated, ow.adaptSeconds * 1e3, ow.shadeSeconds * 1e3,
                    ow.fillSeconds * 1e3, ow.ringPictureSeconds * 1e3, ow.fxaaSeconds * 1e3, ow.stageSeconds * 1e3);
        if (rheaCardStore)
            std::printf("MoonRay XPU2: Rhea: phase one's lookups on the card: %zu of %zu rays (store sent %.2f MB, %.1f ms with the view)\n",
                        ow.cardLooked, ow.rays, rheaCardSent / 1048576.0, rheaCardSyncSeconds * 1e3);
        if (ow.op.smooth)
            std::printf("MoonRay XPU2: Rhea: phase one's light smoothed in %.2f ms (%s); samples filtered in %.1f ms since the session began\n",
                        ow.smoothSeconds * 1e3, ow.smoothedOnCard ? "on the graphics card" : "on the CPU", rheaView.filterSeconds * 1e3);
        std::fflush(stdout);
        return true;
    };
    // The full plan being made behind a coarse first pass. It outlives a frame: a camera moved meanwhile is followed on the
    // coarse geometry (Scene's camera path) while it goes on, where the view used to stand still until it was done (8 to 15 s
    // on a heavy scene). Anything else that prepares the scene waits for it first (it reads the canonical copy).
    struct RefineJob {
        std::thread thread;
        std::atomic<bool> ready{false};
        std::pair<cpu::PlanView, std::unique_ptr<async::CpuScene>> full;
        std::exception_ptr failed;
        Clock::time_point began = Clock::now();
        // Visibility first (visibility_first.h): the geometries the camera sees (null: the full plan straight away), a
        // plan with them at full detail and the rest stand-ins (stage, taken by takeStage while the full plan is made),
        // and the stand-ins a moved camera came to see (promote, at full detail in the next such plan). Under lock.
        std::mutex lock;
        std::shared_ptr<const std::set<std::string>> fullDetail;
        std::set<std::string> promote;
        std::pair<cpu::PlanView, std::unique_ptr<async::CpuScene>> stage;
        std::atomic<bool> stageReady{false}, fullBegun{false};
        unsigned stages = 0;
        size_t stageStandIns = 0;
        double stageSeconds = 0;
        // Abandoned (the session's quit, a scene loaded anew, a texture overflow's new start): the preparation ends before
        // its next geometry (cpu::Limits::cancel), a tessellation under way on xpu2_geom's thread let finish, so that no
        // MoonRay call is left in the middle; quitting used to wait for the whole full plan (seconds on a heavy scene).
        // takeRefined joins it without this: the full plan is wanted there.
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
        ~RefineJob() {
            if (thread.joinable()) {
                const auto from = Clock::now();
                const bool unfinished = !ready.load();
                cancel->store(true);
                thread.join();
                if (unfinished)
                    std::printf("MoonRay XPU2: the full geometry behind the coarse first pass abandoned (%.0f ms to stop)\n",
                                std::chrono::duration<double>(Clock::now() - from).count() * 1e3);
                std::fflush(stdout);
            }
        }
    };
    std::unique_ptr<RefineJob> refining;
    // A visible-first plan taken in (still the coarse pass's: its samples pictures alone), the view as it now is where the
    // camera moved since the coarse plan's frame (the full plan takes that move too: coarseCamera stays). The renderer
    // holding the plan before's CPU scene is gone by now.
    auto takeStage = [&]() -> bool {
        std::pair<cpu::PlanView, std::unique_ptr<async::CpuScene>> st;
        {
            std::lock_guard<std::mutex> hold(refining->lock);
            st = std::move(refining->stage);
            refining->stageReady = false;
        }
        if (!st.first || !st.second) return false;
        if (scene.coarseCamera) {
            auto moved = std::make_shared<cpu::Plan>(*st.first);
            std::string refused;
            if (cpu::updateCamera(*moved, *scene.source, &refused)) {
                moved->aovs = scene.plan->aovs;
                st.second = std::make_unique<async::CpuScene>(moved, std::move(*st.second));
                st.first = moved;
            } else {
                std::printf("MoonRay XPU2: the visible-first plan cannot take the camera moved meanwhile: %s\n", refused.c_str());
            }
        }
        scene.plan = st.first;
        scene.cpuScene = std::move(st.second);
        scene.prepareDisplayFilters();
        return true;
    };
    // The full plan taken in, the view as it now is where the camera moved since its frame. The renderer holding the coarse
    // CPU scene is gone by now.
    auto takeRefined = [&] {
        refining->thread.join();
        if (refining->failed) {
            auto failed = refining->failed;
            refining.reset();
            scene.coarse = false;
            std::rethrow_exception(failed);
        }
        auto full = std::move(refining->full);
        if (scene.coarseCamera) {
            scene.coarseCamera = false;
            auto moved = std::make_shared<cpu::Plan>(*full.first);
            std::string refused;
            if (cpu::updateCamera(*moved, *scene.source, &refused)) {
                moved->aovs = scene.plan->aovs;  // their files' names as the last edit left them
                full.second = std::make_unique<async::CpuScene>(moved, std::move(*full.second));
                full.first = moved;
            } else {
                std::printf("MoonRay XPU2: the full plan cannot take the camera moved meanwhile: %s\n", refused.c_str());
            }
        }
        refining.reset();
        scene.coarse = false;
        scene.plan = full.first;
        scene.keepBase(scene.plan);
        scene.cpuScene = std::move(full.second);
        scene.prepareDisplayFilters();
    };
    // The full plan begun behind a coarse first pass (RefineJob), as soon as the coarse plan is on screen: its first
    // frame, or a drag's step that holds XPU2 back (the drag used to keep it waiting till the release).
    auto startRefining = [&] {
        refining = std::make_unique<RefineJob>();
        // Visibility first: what the camera sees on the coarse geometry, at full detail before the rest.
        if (visibility::on() && scene.cpuScene && scene.cpuScene->plan) {
            const visibility::Seen seen = visibility::seen(*scene.cpuScene->plan, *scene.cpuScene, &scene.plan->camera);
            std::printf("MoonRay XPU2: visibility first: %zu of %zu stand-in geometries in view (%zu rays, %zu hits, %zu behind see-through surfaces, %.1f ms)%s\n",
                        seen.standInsSeen.size(), seen.standIns.size(), seen.rays, seen.hits, seen.behind, seen.seconds * 1e3,
                        seen.worth() ? "; those at full detail first" : "; the full plan straight away");
            std::fflush(stdout);
            if (seen.worth()) refining->fullDetail = seen.geometries;
        }
        const rdl::SceneContext& replica = scene.canonical->replica();
        refining->thread = std::thread([job = refining.get(), &replica, frame = scene.frameHeld, coarsePlan = scene.plan] {
            try {
                cpu::PlanView from = coarsePlan;
                std::shared_ptr<const std::set<std::string>> detail;
                {
                    std::lock_guard<std::mutex> hold(job->lock);
                    detail = job->fullDetail;
                }
                // The visible geometry's plans (one, and one more for each camera move that came to see more).
                while (detail) {
                    auto made = Scene::refine(replica, frame, from, detail, job->cancel);
                    from = made.first;
                    std::shared_ptr<std::set<std::string>> more;
                    {
                        std::lock_guard<std::mutex> hold(job->lock);
                        job->stageStandIns = made.first->coarsened;
                        job->stageSeconds = std::chrono::duration<double>(Clock::now() - job->began).count();
                        ++job->stages;
                        job->stage = std::move(made);
                        job->stageReady = true;
                        for (const auto& g : job->promote)
                            if (!detail->count(g)) {
                                if (!more) more = std::make_shared<std::set<std::string>>(*detail);
                                more->insert(g);
                            }
                        job->promote.clear();
                    }
                    if (!job->stageStandIns) break;  // nothing left a stand-in: the full plan takes it all over
                    detail = more;
                }
                job->fullBegun = true;
                job->full = Scene::refine(replica, frame, from, nullptr, job->cancel);
            } catch (...) {
                job->failed = std::current_exception();
            }
            job->ready = true;
        });
    };
    // The camera moved since the visible-first plans were begun: the stand-ins it now sees go before the rest (promoted).
    auto promoteSeen = [&] {
        if (!refining || !refining->fullDetail || refining->fullBegun.load() || !scene.coarseCamera || !scene.cpuScene || !scene.cpuScene->plan) return;
        // The camera moved: what it now sees of the stand-ins goes before the rest (promoted).
        const visibility::Seen seen = visibility::seen(*scene.cpuScene->plan, *scene.cpuScene, &scene.plan->camera);
        std::lock_guard<std::mutex> hold(refining->lock);
        size_t added = 0;
        for (const auto& g : seen.standInsSeen)
            if (!refining->fullDetail->count(g) && refining->promote.insert(g).second) ++added;
        if (added)
            std::printf("MoonRay XPU2: visibility first: the moved camera sees %zu more stand-in geometries, next at full detail\n", added);
    };
    scene.beforeFullPreparation = [&] {
        if (refining) takeRefined();
    };
    // The GPU lane, the first chosen graphics card's, then the others' following it (multi_device.h), made by this thread,
    // the one that feeds them. Empty once made; else why it cannot be, nothing made, for the scene to fall back with.
    // Throws where making it failed.
    auto makeLane = [&]() -> std::string {
        const Programs p = programs(folder);
        if (!fs::exists(shaderMark(p)))
            return "XPU2's GPU programs are not compiled yet: System > Preferences > MoonRay > XPU2 > "
                   "Device Management > Compile XPU2 Shaders (about an hour, once)";
        // The chosen cards whose kind the programs were compiled for: one of a kind not compiled for (a card
        // added since) is left out, said, and would otherwise compile for an hour here.
        std::vector<int> cards;
        {
            const std::set<std::string> held = compiledKinds(shaderMark(p));
            std::string left;
            for (int card : multi::cardOrdinals(gpu::cardCount())) {
                if (!gpu::supported(card)) continue;  // too old for XPU2's programs: left out
                if (held.count(cardKind(card))) cards.push_back(card);
                else left += (left.empty() ? "" : ", ") + cardKind(card);
            }
            if (cards.empty())
                return "XPU2's GPU programs are not compiled for " + left + ": System > Preferences > MoonRay > XPU2 > "
                       "Device Management > Compile XPU2 Shaders";
            if (!left.empty())
                std::printf("MoonRay XPU2: left out, its shaders not compiled (Compile XPU2 Shaders): %s\n", left.c_str());
        }
        // Taken from OptiX's cache in a second or two. Its cache emptied (a driver update, its size limit),
        // they would compile for an hour here: past a minute the session leaves the scene to MoonRay.
        const auto made = Clock::now();
        std::atomic<bool> loaded{false};
        std::thread guard([&] {
            for (int i = 0; i < 600 && !loaded.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (loaded.load()) return;
            std::error_code gone;
            fs::remove(shaderMark(p), gone);
            fallback("OptiX's shader cache no longer holds XPU2's GPU programs (a new graphics driver?): "
                     "Compile XPU2 Shaders again");
            std::fflush(stdout);
            TerminateProcess(GetCurrentProcess(), 0);
        });
        try {
            gpu = gpuLane(p, {}, cards[0]);
            for (size_t k = 1; k < cards.size(); ++k) {
                try {
                    gpu->follow(gpuLane(p, {}, cards[k], int(k)));
                    std::printf("MoonRay XPU2: graphics card %d (lane %zu) renders with the first%s\n", cards[k], k,
                                cards[k] == cards[0] ? " (simulated, XPU2_SIMULATE_CARDS)" : "");
                    if (gpu->followers().back()->node() >= 0)
                        std::printf("MoonRay XPU2: graphics card %d (lane %zu) near node %d\n", cards[k], k, gpu->followers().back()->node());
                } catch (const std::exception& e) {
                    gpu->use();
                    std::printf("MoonRay XPU2: graphics card %d left out: %s\n", cards[k], e.what());
                }
            }
            if (multi::spread())
                std::printf("MoonRay XPU2: %zu processor groups, %u logical processors%s\n", multi::groups().size(),
                            multi::logicalProcessors(), multi::simulated("XPU2_SIMULATE_GROUPS") > 1 ? " (simulated, XPU2_SIMULATE_GROUPS)" : "");
            if (multi::numa())
                std::printf("MoonRay XPU2: %zu NUMA nodes, the first graphics card near node %d%s\n", multi::nodes().size(), gpu->node(),
                            multi::simulated("XPU2_SIMULATE_NODES") > 1 ? " (simulated, XPU2_SIMULATE_NODES)" : "");
        } catch (...) {
            loaded.store(true);
            guard.join();
            throw;
        }
        loaded.store(true);
        guard.join();
        std::printf("MoonRay XPU2: GPU programs loaded from the cache in %.2f s\n", std::chrono::duration<double>(Clock::now() - made).count());
        std::printf("MoonRay XPU2: memory with the GPU lane made: %s\n", memoryText().c_str());
        return {};
    };
    try {
        scene.load(args.scenes);
        scene.readTextureNeeds();
    } catch (const std::exception& e) {
        fallback(std::string("the scene did not load: ") + e.what());
        return 0;
    }
    for (;;) {
        event("APPLIED", id);
        bool complete = false;
        bool loaded = false;  // the scene made ready: past here the lanes are at work, and a failure is not one to go on from
    renderFrame:
        if (!waiting()) {
            async::RenderResult result;
            try {
                const auto began = Clock::now();
                const bool fresh = scene.changed;
                // The renderer's workers hold the CPU scene that is about to be made again.
                if (fresh) {
                    outlines.watch(nullptr, id, 0, 0);
                    renderer.reset();
                }
                // The first GPU lane is made while the scene's plan is (Scene::alongside): loading its programs from OptiX's
                // cache took 2.5 to 4.4 s of a preview's start in Modo, after the plan's 3 to 5 s. What becomes of it is
                // answered where it was made before, after the plan: the plan's own refusal first. XPU2_SESSION_LANE_AFTER_PLAN=1
                // makes it after the plan as before (measurements).
                bool laneTried = false;
                std::string laneRefused;
                std::exception_ptr laneFailed;
                struct AlongsideCleared {
                    Scene& scene;
                    ~AlongsideCleared() { scene.alongside = nullptr; }
                } alongsideCleared{scene};
                if (mode != 0 && !gpu && fresh && !envOn("XPU2_SESSION_LANE_AFTER_PLAN", false))
                    scene.alongside = [&] {
                        laneTried = true;
                        try {
                            laneRefused = makeLane();
                        } catch (...) {
                            laneFailed = std::current_exception();
                        }
                    };
                scene.prepare();
                scene.alongside = nullptr;
                // XPU2 RT (Rhea): an edit other than the camera alone forgets the probes (their meshes or light may differ).
                // The camera alone whose plan had to be made again (geometry tessellated for the camera: the user's dragon
                // over a displaced sea, 2026-11-22, "there's no fade"): the probes forgotten, the last picture kept to warp.
                // The kit's flush first (rhea/rhea_cache.h: Flush / Clear Radiance Cache), then the store forgotten at an edit
                // set aside under its scene's key, and a realtime scene's store taken back where its key was kept.
                if (rheaWanted && rheaCache.on() && rheaCache.flushAsked(rheaView.store))
                    std::printf("MoonRay XPU2: Rhea: radiance cache flushed\n");
                if (rheaWanted && fresh && !scene.cameraFrom) {
                    if (scene.cameraEdit) rheaView.resetProbes();
                    else {
                        rheaCache.park(rheaView.store);
                        rheaView.reset();
                        rheaCache.liveKey.clear();
                    }
                    if (rheaCache.on() && scene.plan && scene.plan->realtime && scene.plan->source && scene.plan->source->routing) {
                        if (!rheaCacheSaid) {
                            rheaCacheSaid = true;
                            std::printf("MoonRay XPU2: Rhea: radiance cache %s%s%s\n", rheaCache.modeName(), rheaCache.mode == rhea::StoreCache::Disk ? " in " : "",
                                        rheaCache.mode == rhea::StoreCache::Disk ? rheaCache.folder.u8string().c_str() : "");
                        }
                        const auto keyBegan = Clock::now();
                        const double hashedBefore = rheaCache.keys.hashedBytes;
                        // The canonical copy as last published, and the objects the fast paths edited since read from the scene.
                        const std::string key = rheaCache.keys.of(scene.plan->source->routing->scene, scene.source.get());
                        const double keySeconds = std::chrono::duration<double>(Clock::now() - keyBegan).count();
                        rheaView.storeOptions();
                        const std::string from = rheaCache.restore(key, rheaView.store);
                        rheaCache.liveKey = key;
                        if (!from.empty()) {
                            // Drawn by phase one from the store at the first frame, the camera where it was or not.
                            rheaView.forgetSeen();
                            std::printf("MoonRay XPU2: Rhea: radiance cache taken back from %s: %zu cells (scene key %s in %.3f s, %.0f MB hashed%s)\n",
                                        from.c_str(), rheaView.store.cells(), key.c_str(), keySeconds, (rheaCache.keys.hashedBytes - hashedBefore) / 1048576.0,
                                        from == "disk" ? (", read in " + std::to_string(rheaCache.lastSeconds) + " s").c_str() : "");
                        } else {
                            std::printf("MoonRay XPU2: Rhea: radiance cache has nothing for this scene (scene key %s in %.3f s, %.0f MB hashed)\n", key.c_str(),
                                        keySeconds, (rheaCache.keys.hashedBytes - hashedBefore) / 1048576.0);
                        }
                    }
                }
                // Rhea's phase one for a camera move ahead of the GPU (rheaEarlyPhaseOne), then the stopped frame's GPU
                // launches finished before the GPU takes the new camera (XPU2_SESSION_RHEA_EARLY=0: phase one after them).
                rheaEarlyDone = false;
                // The screen's fade in (FadingShared): begun by this command's phase one where it replaces another picture
                // (an edit, realtime turned on, the store taken back); a camera move or a drag's step ends one under way.
                rheaFadeIn = false;
                const bool dragBegins = rheaDragStep && !rheaWasDragging;
                rheaWasDragging = rheaDragStep;
                if (dragBegins && rheaWanted && rheaDragFadeIn > 0) {
                    rheaFadeIn = true, rheaFadeSeconds = rheaDragFadeIn;
                } else if (rheaDragStep) {
                    // A drag's later step: its first step's fade goes on (it ends by itself within rheaDragFadeIn).
                } else if (fresh && (scene.cameraFrom || scene.cameraEdit)) {
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    shared.end();
                } else if (fresh && rheaWanted && rheaCacheFade > 0) {
                    rheaFadeIn = true, rheaFadeSeconds = rheaCacheFade;
                }
                if (rheaWanted && scene.plan && scene.plan->realtime && envOn("XPU2_SESSION_RHEA_EARLY", true) &&
                    !envOn("XPU2_SESSION_RHEA_PROBES", false) && (rheaView.movedSince(*scene.plan) || rheaItemMoves()) &&
                    rhea::unsupported(*scene.plan).empty())
                    rheaEarlyDone = rheaEarlyPhaseOne();
                drainGpu();
                // The stopped frame's samples the card finished behind it, into the store (rheaHarvest): after this
                // command's first picture, before the card takes anything new.
                if (rheaHarvestPlan) {
                    const auto harvestBegan = Clock::now();
                    const size_t harvested = rheaHarvest();
                    if (harvested)
                        std::printf("MoonRay XPU2: Rhea: the stopped frame's samples from the graphics card learned: %zu pixels in %.1f ms "
                                    "(%zu since the session began)\n",
                                    harvested, std::chrono::duration<double>(Clock::now() - harvestBegan).count() * 1000.0, rheaHarvested);
                }
                // A stopped ahead frame (rheaLearnAhead): its renderer let go, the card's camera put back.
                rheaAheadRenderer.reset();
                if (rheaAheadCard) {
                    if (gpu && gpuUsable && gpuPlan) gpu->updateCamera(gpuPlan);
                    rheaAheadCard = false;
                }
                // The camera's last move, for the way it turned (rheaLearnAhead).
                if (scene.plan && scene.cameraFrom && scene.cameraFrom != scene.plan)
                    rheaMoveFrom = scene.cameraFrom->renderOrigin, rheaMoveTo = scene.plan->renderOrigin, rheaMoved = true;
                // A drag's step (rheaDragStep) with its phase one on screen: nothing of XPU2's made for it. XPU2's renderer,
                // made after phase one and dropped by the next step, took about 20 ms to drop before every step's phase one
                // on the user's car, and more to make after it. The card's camera alone follows (cheap), and the step is
                // held here until the next command, the next step or the release (the renderer made then), or for
                // rheaDragWait: past it, the frame goes on to XPU2's.
                rheaFilling = false;
                if (rheaEarlyDone && rheaView.objectDrawn) rheaKnown = 1.0 - rheaView.objectWarp.unknown;
                // A view the store hardly knows: XPU2's frame at once, the store learning from it (rheaFillUnknown).
                if (rheaEarlyDone && rheaDragStep && rheaView.objectDrawn && rheaView.objectWarp.unknown > rheaFillUnknown) rheaFilling = true;
                if (rheaEarlyDone) rheaStatus(rheaKnown, rheaFilling);
                if (rheaEarlyDone && rheaDragStep && rheaDragAlone && !rheaFilling) {
                    // The full geometry goes on being made behind the drag (visibility first: what the step sees first).
                    if (scene.coarse) {
                        if (!refining) startRefining();
                        else promoteSeen();
                    }
                    if (gpu && gpuUsable && gpuPlan != scene.plan && scene.cameraFrom && gpuPlan == scene.cameraFrom) {
                        gpu->updateCamera(scene.plan);
                        gpuPlan = scene.plan;
                    }
                    if (!gpu || !gpuUsable || gpuPlan == scene.plan) {
                        const auto held = Clock::now();
                        rheaLearnDrag();  // the card's idle time: XPU2's samples of this view into the store (once a step)
                        while (!waiting() && std::chrono::duration<double>(Clock::now() - held).count() < rheaDragWait)
                            std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        if (waiting()) {
                            // What is on screen kept too (before keepLast takes its vectors): a release whose scene is made
                            // again (the dragon's sea, tessellated for the camera) fades in over it, not over the picture at
                            // rest before the drag (another camera: no warp, XPU2's first pictures raw).
                            rheaView.keepScreenPublished(*scene.plan);
                            rheaView.keepLast(*scene.plan);
                            rheaUnfinished = true;  // the drag's picture on screen: the release fades XPU2's frame in over it
                            goto frameEnd;
                        }
                    }
                }
                // Said for every scene sent while it holds, the preview's notices being each scene's.
                if (const std::string overflow = texture::overflowWords(); !overflow.empty())
                    modoProtocolLine("@@MODO_XPU2 NOTICE Texture Overflow: memory ran short, so textures are " + overflow +
                                     ". Free memory, or use fewer or smaller textures, then start the preview again for full detail.");
                if (scene.plan->aovs) checkOutputs(*scene.plan->aovs, mode != 0, !scene.plan->volumes.empty());
                if (laneFailed) std::rethrow_exception(laneFailed);
                if (mode != 0 && !gpu) {
                    const std::string refused = laneTried ? laneRefused : makeLane();
                    if (!refused.empty()) {
                        outlines.watch(nullptr, id, 0, 0);
                        fallback(refused);
                        return 0;
                    }
                }
                // (No renderer: the drag's steps held without one; the release, an edit that changed nothing, makes it.)
                if (fresh || !renderer) {
                    // The card has come to hold less than the fine-detail cache was sized for: made again to fit.
                    if (gpu && gpuUsable && gpuPlan && gpu->fineCacheTooBig()) {
                        std::printf("MoonRay XPU2: the card is fuller than it was: its fine-detail texture cache made again to fit\n");
                        gpuPlan.reset();
                    }
                    // A scene the GPU programs do not render yet (async::GpuLane::cpuOnly) renders on the CPU alone.
                    if (gpu && gpuPlan != scene.plan && scene.cameraFrom && gpuPlan == scene.cameraFrom) {
                        // A camera-only edit: the GPU's scene stays, its configuration (the camera) goes again.
                        if (gpuUsable) gpu->updateCamera(scene.plan);
                        gpuPlan = scene.plan;
                    } else if (gpu && gpuUsable && gpuPlan != scene.plan && scene.placedFrom && gpuPlan == scene.placedFrom &&
                               [&] {
                                   const auto placedBegan = Clock::now();
                                   if (!gpu->updatePlacements(scene.plan)) return false;
                                   std::printf("MoonRay XPU2: GPU scene: %zu instances placed anew in %.1f ms\n", gpu->placementsMoved_,
                                               std::chrono::duration<double>(Clock::now() - placedBegan).count() * 1000.0);
                                   return true;
                               }()) {
                        // A placement-only edit: the card's meshes, buffers and textures stay; the instances and lights go.
                        gpuPlan = scene.plan;
                    } else if (gpu && gpuPlan != scene.plan) {
                        const std::string why = async::GpuLane::cpuOnly(scene.plan);
                        gpuUsable = why.empty();
                        const auto gpuBegan = Clock::now();
                        if (gpuUsable) gpu->prepare(scene.plan);
                        if (gpuUsable) {
                            std::string laps;
                            for (const auto& [what, s] : gpu->prepareLaps_) {
                                char text[120];
                                std::snprintf(text, sizeof text, "%s%s %.2f s", laps.empty() ? "" : ", ", what, s);
                                laps += text;
                            }
                            std::printf("MoonRay XPU2: GPU scene prepared in %.2f s (%s; memory: %s)\n", std::chrono::duration<double>(Clock::now() - gpuBegan).count(),
                                        laps.c_str(), memoryText().c_str());
                        }
                        else std::printf("MoonRay XPU2: the GPU leaves %s to the CPU; rendering on the CPU alone\n", why.c_str());
                        gpuPlan = scene.plan;
                    }
                    renderer = std::make_unique<async::Renderer>(scene.plan, *scene.cpuScene, gpuUsable ? gpu.get() : nullptr);
                    renderer->deviceRatio(deviceRatio);
                    std::printf("MoonRay XPU2: memory with the renderer made: %s\n", memoryText().c_str());
                    logTextures(*scene.plan, gpu && gpuUsable ? gpu.get() : nullptr, true);
                    // Sampling generations: uniform's samples spent where they show, or adaptive's to its target error.
                    std::printf("MoonRay XPU2: scene ready in %.2f s (%ux%u, %s %u)\n", std::chrono::duration<double>(Clock::now() - began).count(),
                                scene.plan->width, scene.plan->height,
                                scene.plan->sampleBudget ? "uniform by sampling generations, on average"
                                : scene.plan->adaptive   ? "adaptive by sampling generations, at most"
                                                         : "uniform,",
                                scene.plan->sampleBudget || !scene.plan->adaptive ? scene.plan->spp : scene.plan->maxSamples);
                    // The kit's low-latency rendering (async::lowLatency): threads at the process's priority, one left free.
                    std::printf("MoonRay XPU2: low-latency rendering %s\n", async::lowLatency() ? "on (threads at the renderer's priority, one free for Modo)" : "off");
                    // The sampling generations' settings (the kit's render settings, cpu_scene.h).
                    if (scene.plan->adaptive)
                        std::printf("MoonRay XPU2: generations: first %u, most %u a pixel; %s; noise target %g; CPU workers %s\n",
                                    scene.plan->minSamples, scene.plan->maxSamples,
                                    !scene.plan->sampleBudget       ? "no budget (the target error ends it)"
                                    : scene.plan->budgetBySamples   ? "exactly the samples"
                                                                    : "as long as uniform would take",
                                    double(scene.plan->sampleBudget ? scene.plan->noiseTarget : scene.plan->targetError) * 10000.0,
                                    scene.plan->generationsCpu ? "on" : "off");
                }
                const U32 width = scene.plan->width, height = scene.plan->height;
                outlines.watch(renderer.get(), id, width, height);
                // The kit's control files: drain.txt and hold.txt name the render they are for.
                auto asked = [&](const char* name, std::vector<std::string>* keys) {
                    std::ifstream f(directory / name);
                    std::string which, key;
                    if (!(f >> which) || which != id) return false;
                    if (keys)
                        while (f >> key && keys->size() < 16) keys->push_back(key);
                    return true;
                };
                std::vector<std::string> holdKeys;
                bool held = false;
                async::Watch watch;
                watch.stop = waiting;
                watch.drain = [&] {
                    if (asked("drain.txt", nullptr)) {
                        fs::remove(directory / "drain.txt", ignored);
                        modoProtocolLine("Modo session: finishing with what is in hand");
                        return true;
                    }
                    if (asked("hold.txt", &holdKeys)) return held = true;
                    return false;
                };
                // Realtime: pictures as they come (the first, a quarter of the pixels, after its pass).
                watch.previewSeconds = scene.plan->realtime ? std::min(previewSeconds, 0.033) : previewSeconds;
                double lastStatus = 0;
                // After a coarse first pass, this frame's pictures are shown from where that pass had come to.
                double hideBelow = 0;
                // The last picture of a pass before this frame's own (the coarse first pass, or the frame before a moved
                // volume's grid), and whether this frame's own have been shown since: a frame stopped while its own are
                // held back keeps that picture, the one shown.
                std::vector<float> heldPicture;
                bool frameShown = false;
                const auto frameStart = Clock::now();
                // The film's rows are in MoonRay's order.
                {
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    liveId = id;
                }
                auto sharedReady = [&] {
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    return shared.ready();
                };
                auto publish = [&](const std::vector<float>& rgb, U32 w, U32 h) {
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    return useShared && shared.publish(id, "beauty", w, h, [&](size_t i, float* out) {
                        out[0] = rgb[i * 3];
                        out[1] = rgb[i * 3 + 1];
                        out[2] = rgb[i * 3 + 2];
                    });
                };
                // An output the kit asks to see (its view.txt, a key of hold.txt): /modo/preview/<key>, of at most three
                // channels, neither Cryptomatte nor deep (as the kit's MoonRay session takes it).
                auto previewOutput = [&](const std::string& key) -> const aov::Output* {
                    if (key == "beauty" || !scene.plan->aovs) return nullptr;
                    for (const aov::Output* out : scene.plan->aovs->all)
                        if (out->name == "/modo/preview/" + key && out->channels.size() <= 3 && out->result != aov::ResultCryptomatte)
                            return out;
                    return nullptr;
                };
                auto viewKey = [&]() {
                    std::string key = "beauty", selected;
                    std::ifstream view(directory / "view.txt");
                    if (std::getline(view, selected) && !selected.empty() && selected.size() <= 64 &&
                        std::all_of(selected.begin(), selected.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }))
                        key = selected;
                    return key;
                };
                // An output's values as a picture (one channel shown grey, two with blue black).
                auto publishOutput = [&](const std::string& key, const aov::Output& out, async::RenderResult& r) {
                    if (out.result == aov::ResultDisplayFilter && !scene.displayFilters.empty() && !r.displayFilters.count(out.name)) {
                        std::vector<std::vector<float>> filtered;
                        scene.displayFilters.run(*scene.plan->aovs, r, filtered);
                        size_t k = 0;
                        for (const aov::Output* o : scene.plan->aovs->all)
                            if (o->result == aov::ResultDisplayFilter && k < filtered.size()) r.displayFilters[o->name] = std::move(filtered[k++]);
                    }
                    const size_t n = out.channels.size();
                    std::vector<float> v(std::max<size_t>(n, 3) + 8);
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    return useShared && shared.publish(id, key, width, height, [&](size_t i, float* px) {
                        aov::outputValues(*scene.plan->aovs, out, r, i, v.data());
                        px[0] = v[0];
                        px[1] = n > 1 ? v[1] : v[0];
                        px[2] = n > 2 ? v[2] : n == 1 ? v[0] : 0.0f;
                    });
                };
                // Realtime with the kit's Denoised Beauty chosen: its pictures are denoised here (RealtimeDenoiser), with
                // the kit's denoiser guides, a preview's outputs, for the first hits' albedo and normal.
                auto guide = [&](const char* key) -> const aov::Output* {
                    if (!scene.plan->aovs) return nullptr;
                    for (const aov::Output* out : scene.plan->aovs->all)
                        if (out->name == std::string("/modo/preview/denoise_") + key && out->channels.size() == 3) return out;
                    return nullptr;
                };
                const aov::Output* rtAlbedo = scene.plan->realtime && realtimeDenoise ? guide("albedo") : nullptr;
                const aov::Output* rtNormal = scene.plan->realtime && realtimeDenoise ? guide("normal") : nullptr;
                auto denoising = [&](const std::string& view) {
                    return rtAlbedo && rtNormal && denoiserError.empty() && view == "denoised_beauty";
                };
                // Lower Resolution While Moving (XPU2_SESSION_RT_UPSCALE, the kit's preference; the kit writes the guides
                // for it): with the beauty shown, a picture made from a quarter of its pixels (the first pass after each
                // edit, a pixel in each two by two) is shown denoised and made full size by OptiX's upscaling model; once
                // every pixel has a sample, the beauty as it is.
                const bool upscaleMoving = envOn("XPU2_SESSION_RT_UPSCALE", true);
                auto moving = [&](const std::string& view) {
                    return upscaleMoving && rtAlbedo && rtNormal && denoiserError.empty() && view == "beauty";
                };
                // A picture for the denoiser: the beauty and its guides, the pixels no sample has reached yet filled from
                // the nearest that have (as the progressive pictures are).
                auto realtimePicture = [&](const async::RenderResult& r) {
                    RealtimeDenoiser::Picture p;
                    p.id = id;
                    p.width = width;
                    p.height = height;
                    const size_t pixels = size_t(width) * height;
                    p.color.assign(pixels * 3, 0.0f);
                    p.albedo.assign(pixels * 3, 0.0f);
                    p.normal.assign(pixels * 3, 0.0f);
                    std::vector<unsigned char> covered(pixels, 0);
                    bool gaps = false;
                    // The normals in camera space, as OptiX's denoiser takes them. The normal output (the state variable
                    // N) is in render space, which is the camera's own space at the first motion step (plan.worldToRender
                    // is the camera's inverse, cpu_scene.h): camera space already, turned to the camera at the shutter's
                    // open by render2Camera's rotation (the identity without motion blur). It was once projected onto the
                    // camera's axes in world space, which turned the guide by the camera's rotation a second time.
                    const auto& toCamera = scene.plan->camera.render2Camera.m;
                    float turn[3][3];
                    for (int a = 0; a < 3; ++a) {
                        const float length = std::sqrt(toCamera[a][0] * toCamera[a][0] + toCamera[a][1] * toCamera[a][1] + toCamera[a][2] * toCamera[a][2]);
                        for (int c = 0; c < 3; ++c) turn[a][c] = length > 0 ? toCamera[a][c] / length : float(a == c);
                    }
                    cpu::parallelRange(pixels, [&](size_t begin, size_t end) {
                        std::vector<float> v(16);
                        for (size_t i = begin; i < end; ++i) {
                            if (i >= r.counts.size() || !r.counts[i]) continue;
                            covered[i] = 1;
                            for (int c = 0; c < 3; ++c) {
                                const float x = r.rgba[i * 4 + c];
                                p.color[i * 3 + c] = std::isfinite(x) ? std::max(0.0f, x) : 0.0f;
                            }
                            aov::outputValues(*scene.plan->aovs, *rtAlbedo, r, i, v.data());
                            for (int c = 0; c < 3; ++c) p.albedo[i * 3 + c] = std::isfinite(v[c]) ? std::clamp(v[c], 0.0f, 1.0f) : 0.0f;
                            aov::outputValues(*scene.plan->aovs, *rtNormal, r, i, v.data());
                            for (int c = 0; c < 3; ++c) v[c] = std::isfinite(v[c]) ? v[c] : 0.0f;
                            for (int c = 0; c < 3; ++c)  // row vectors, as surface::vector: n turn
                                p.normal[i * 3 + c] = std::clamp(v[0] * turn[0][c] + v[1] * turn[1][c] + v[2] * turn[2][c], -1.0f, 1.0f);
                        }
                    });
                    for (unsigned char c : covered)
                        if (!c) {
                            gaps = true;
                            break;
                        }
                    if (gaps) {
                        async::Renderer::fillGaps(p.color, covered, width, height);
                        async::Renderer::fillGaps(p.albedo, covered, width, height);
                        async::Renderer::fillGaps(p.normal, covered, width, height);
                        // Denoised at half its size (RealtimeDenoiser::Picture), each two by two pixels averaged.
                        const U32 hw = (width + 1) / 2, hh = (height + 1) / 2;
                        auto halve = [&](std::vector<float>& v) {
                            std::vector<float> half(size_t(hw) * hh * 3, 0.0f);
                            for (U32 y = 0; y < hh; ++y)
                                for (U32 x = 0; x < hw; ++x) {
                                    float sum[3] = {};
                                    int n = 0;
                                    for (U32 yy = 2 * y; yy < std::min(2 * y + 2, height); ++yy)
                                        for (U32 xx = 2 * x; xx < std::min(2 * x + 2, width); ++xx, ++n)
                                            for (int c = 0; c < 3; ++c) sum[c] += v[(size_t(yy) * width + xx) * 3 + c];
                                    for (int c = 0; c < 3; ++c) half[(size_t(y) * hw + x) * 3 + c] = sum[c] / float(std::max(n, 1));
                                }
                            v.swap(half);
                        };
                        halve(p.color);
                        halve(p.albedo);
                        halve(p.normal);
                        p.shownWidth = width;
                        p.shownHeight = height;
                        p.width = hw;
                        p.height = hh;
                    }
                    return p;
                };
                // On whichever device can denoise (DenoiseEngine): a scene the graphics cards leave to the processor
                // is denoised on a card all the same, and a machine with none, on the processor.
                if (rtAlbedo && rtNormal && !denoiser)
                    denoiser = std::make_unique<RealtimeDenoiser>(gpu.get(), [&](const RealtimeDenoiser::Picture& p, const std::vector<float>& out) {
                        const U32 w = p.shownWidth ? p.shownWidth : p.width, h = p.shownWidth ? p.shownHeight : p.height;
                        std::lock_guard<std::mutex> lock(sharedMutex);
                        if (p.id != liveId || !useShared) return;
                        shared.publish(p.id, p.view, w, h, [&](size_t i, float* px) {
                            px[0] = out[i * 3];
                            px[1] = out[i * 3 + 1];
                            px[2] = out[i * 3 + 2];
                        });
                        if (p.view == "denoised_beauty") {
                            std::lock_guard<std::mutex> held(denoisedMutex);
                            lastDenoised.rgb = out, lastDenoised.w = w, lastDenoised.h = h, lastDenoised.id = p.id, lastDenoised.ready = true;
                        }
                    });
                std::string currentView = "beauty";
                // Rhea's first pictures in the Beauty view (rheaFrames sets it): its frame and XPU2's first pictures folded
                // into it, denoised as the pictures with gaps are (XPU2_SESSION_RHEA_DENOISE; a picture XPU2's samples
                // have mostly made is shown as it is).
                bool rheaDenoiseNow = false;
                watch.previewAov = [&] {
                    currentView = viewKey();
                    if (denoiser && denoiserError.empty()) denoiserError = denoiser->error();
                    return previewOutput(currentView) != nullptr || denoising(currentView) || (moving(currentView) && denoiser);
                };
                watch.previewResult = [&](const async::RenderResult& sofar, double fraction) {
                    if (fraction < hideBelow) return;
                    frameShown = true;
                    if (moving(currentView) && denoiser) {
                        const U32 w = scene.plan->width, h = scene.plan->height;
                        const size_t pixels = size_t(w) * h;
                        bool gaps = sofar.counts.size() < pixels;
                        for (size_t i = 0; !gaps && i < pixels; ++i) gaps = !sofar.counts[i];
                        if (gaps || rheaDenoiseNow) {
                            auto p = realtimePicture(sofar);
                            p.view = "beauty";
                            denoiser->submit(std::move(p));
                        } else {
                            // Every pixel reached: the beauty as it is.
                            std::vector<float> rgb(pixels * 3, 0.0f);
                            for (size_t i = 0; i < pixels; ++i)
                                for (int c = 0; c < 3; ++c) {
                                    const float x = sofar.rgba[i * 4 + c];
                                    rgb[i * 3 + c] = std::isfinite(x) ? x : 0.0f;
                                }
                            publish(rgb, w, h);
                        }
                    } else if (denoising(currentView) && denoiser) denoiser->submit(realtimePicture(sofar));
                    else if (const aov::Output* out = previewOutput(currentView)) {
                        async::RenderResult r = sofar;
                        publishOutput(currentView, *out, r);
                    }
                    std::ostringstream progress;
                    progress << "@@MODO_PROGRESS " << id << " " << fraction;
                    modoProtocolLine(progress.str());
                };
                watch.preview = [&](const std::vector<float>& rgb, U32 w, U32 h, double fraction) {
                    // After a coarse first pass: its pictures stay until this frame's are as far on.
                    if (fraction < hideBelow) return;
                    frameShown = true;
                    publish(rgb, w, h);
                    std::ostringstream progress;
                    progress << "@@MODO_PROGRESS " << id << " " << fraction;
                    modoProtocolLine(progress.str());
                    const double t = std::chrono::duration<double>(Clock::now() - frameStart).count();
                    if (t - lastStatus >= 1.0) {
                        lastStatus = t;
                        std::printf("MoonRay XPU2: %.0f%% in %.1f s\n", fraction * 100.0, t);
                        std::fflush(stdout);
                    }
                };
                async::RenderOptions options;
                options.threads = args.threads ? args.threads : multi::logicalProcessors();  // every processor group's (multi_device.h)
                options.mode = gpu && gpuUsable ? mode : 0;  // a scene the GPU leaves to the CPU (cpuOnly): the CPU alone
                options.deviceChain = deviceChain;
                options.cellular = cellular;
                options.generationsCpu = generationsCpu;
                // Each sampling generation in the MoonRay Terminal: its samples, how much of the picture still samples,
                // and the samples a pixel on average so far.
                watch.generationLog = [](unsigned generation, unsigned long long samples, size_t live, size_t tiles, double perPixel,
                                           double seconds) {
                    std::printf("MoonRay XPU2: generation %u: %llu samples over %zu of %zu tiles (%.0f%% of the picture still sampling); "
                                "%.1f samples a pixel on average; %.2f s\n",
                                generation, samples, live, tiles, tiles ? 100.0 * double(live) / double(tiles) : 0.0, perPixel, seconds);
                    std::fflush(stdout);
                };
                options.partial = partial;
                options.watch = &watch;
                // Safe Denoising's checkpoints: the frame so far saved every checkpoint_interval minutes.
                if (scene.plan->aovs && scene.plan->aovs->checkpoint) {
                    checkpoints.frame(scene.plan->aovs, &scene.displayFilters, width, height);
                    watch.checkpointSeconds = std::max(1.0, scene.plan->aovs->checkpointMinutes * 60.0);
                    watch.checkpoint = [&](async::RenderResult&& sofar) { checkpoints.save(std::move(sofar)); };
                }
                // Every tile let go and RAM short still, the card full too (or no card in this render): textures smaller, as
                // for a failed load.
                if (texture::pressureShort().exchange(false) && texture::pressure(ceilingBytes) && texture::canOverflow() &&
                    (mode == 0 || (gpu && gpuUsable && gpu->cardTight())))
                    throw std::runtime_error("memory is short on the machine and the card (texture overflow)");
                loaded = true;
                // The coarse first pass (coarse_geometry.h): the frame's first samples on lighter geometry, in its pictures
                // and never in its film, while the full geometry is prepared on this thread; then the full plan renders the
                // frame from its start, its pictures shown once they are as far on as the coarse pass's were.
                // A stop by hand (a drain) as the coarse pass renders, or once it is done and waits for the full geometry,
                // ends the frame with the coarse pass's picture, the one shown; the full geometry goes on being prepared
                // behind it for the next frame (refining outlives a frame). The stop used to wait for the full geometry (16 s
                // on the dragon, past the kit's patience, which then killed the process), and the full frame then drained at
                // its start: black but for its first tiles.
                bool stoppedEarly = false;
                if (scene.coarse && !waiting()) {
                    double reached = 0;
                    async::Watch first = watch;
                    const auto shown = watch.preview;
                    // A visible-first plan's pictures (visibility_first.h) are held back as the full frame's are, till they are as
                    // far on as the pass before theirs (hideBelow, which shown reads too).
                    first.preview = [&reached, &heldPicture, &hideBelow, shown](const std::vector<float>& rgb, U32 w, U32 h, double fraction) {
                        if (fraction < hideBelow) return;
                        reached = std::max(reached, fraction);
                        heldPicture = rgb;
                        shown(rgb, w, h, fraction);
                    };
                    // The renderer made again for the plan now held (a visible-first plan's, or the full plan's): the old one,
                    // holding the CPU scene let go, first, the outlines' watch on it before it.
                    auto renderAnew = [&] {
                        if (gpu) {
                            const std::string why = async::GpuLane::cpuOnly(scene.plan);
                            gpuUsable = why.empty();
                            if (gpuUsable) gpu->prepare(scene.plan);
                            gpuPlan = scene.plan;
                        }
                        renderer = std::make_unique<async::Renderer>(scene.plan, *scene.cpuScene, gpuUsable ? gpu.get() : nullptr);
                        renderer->deviceRatio(deviceRatio);
                        outlines.watch(renderer.get(), id, width, height);
                        options.mode = gpu && gpuUsable ? mode : 0;
                        loaded = true;
                    };
                    if (!refining) startRefining();
                    else promoteSeen();
                    first.stop = [&] { return refining->ready.load() || refining->stageReady.load() || waiting(); };
                    first.drain = watch.drain;
                    first.checkpoint = nullptr;
                    first.checkpointSeconds = 0;
                    async::RenderOptions firstOptions = options;
                    firstOptions.watch = &first;
                    bool stopped = false;
                    async::RenderResult coarse;
                    for (;;) {
                        try {
                            coarse = renderer->render(firstOptions);
                        } catch (const std::exception& e) {
                            // The coarse pass is only pictures: the full frame follows whatever became of it.
                            std::printf("MoonRay XPU2: coarse first pass stopped: %s\n", e.what());
                            coarse = {};
                        }
                        // The coarse frame done before the full geometry: its last picture stays meanwhile, unless an edit comes
                        // or the preview is stopped.
                        const bool whole = !coarse.rgba.empty() && !coarse.failed && !coarse.cancelled;
                        stopped = whole && coarse.drained;
                        while (!stopped && !refining->ready.load() && !refining->stageReady.load() && !waiting()) {
                            if (whole && watch.drain && watch.drain()) stopped = true;
                            else std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                        // The visible geometry at full detail (visibility first) before the full plan: rendered as the coarse pass
                        // is, its pictures from where that one came to.
                        if (stopped || waiting() || refining->ready.load() || !refining->stageReady.load()) break;
                        outlines.watch(nullptr, id, 0, 0);
                        renderer.reset();
                        loaded = false;
                        if (!takeStage()) break;
                        renderAnew();
                        hideBelow = std::min(reached, 0.25);
                        std::printf("MoonRay XPU2: visibility first: the camera's geometry at full detail in %.2f s (%zu stand-ins left), "
                                    "the coarse pass rendered to %.0f%%\n",
                                    refining->stageSeconds, refining->stageStandIns, reached * 100.0);
                        std::fflush(stdout);
                    }
                    if (stopped) {
                        stoppedEarly = true;
                        result = std::move(coarse);
                        result.drained = true;
                        std::printf("MoonRay XPU2: stopped in the coarse first pass, its picture kept; the full geometry goes on being prepared\n");
                        std::fflush(stdout);
                    } else if (refining->ready.load()) {
                        const unsigned lighter = scene.plan->coarsened;
                        const double fullSeconds = std::chrono::duration<double>(Clock::now() - refining->began).count();
                        // The coarse renderer holds the coarse CPU scene: let go first, the outlines' watch on it before it.
                        outlines.watch(nullptr, id, 0, 0);
                        renderer.reset();
                        loaded = false;  // nothing renders till the full plan is on the card: as a load, it may overflow
                        takeRefined();
                        renderAnew();
                        // The full frame's pictures from where the coarse pass came to, but no later than a quarter of the way: a
                        // coarse frame done before the full geometry was ready would otherwise stand for the whole render.
                        hideBelow = std::min(reached, 0.25);
                        frameShown = false;
                        std::printf("MoonRay XPU2: coarse first pass: %u meshes lighter, rendered to %.0f%%; the full geometry ready in %.2f s\n", lighter,
                                    reached * 100.0, fullSeconds);
                        std::fflush(stdout);
                    }
                }
                // A moved volume's baked grid made again on a worker (cpu::rebakeVolume) while the frame renders with the old
                // one moved along with it; once made, and nothing newer asked for, it is swapped into a copy of the plan (the
                // CPU's scenes and the card's meshes taken over, the grids sent again) and the frame renders anew, its
                // pictures from where they came to. A car turned whole waited 0.6 s on it before its first picture.
                if (!stoppedEarly && !scene.pendingBakes.empty() && !waiting()) {
                    const auto bakeBegan = Clock::now();
                    std::atomic<bool> bakeReady{false}, bakeCancel{false};
                    double reached = 0;
                    async::Watch first = watch;
                    const auto shown = watch.preview;
                    first.preview = [&reached, &heldPicture, &hideBelow, shown](const std::vector<float>& rgb, U32 w, U32 h, double fraction) {
                        reached = std::max(reached, fraction);
                        if (fraction >= hideBelow) heldPicture = rgb;  // shown (below)
                        shown(rgb, w, h, fraction);
                    };
                    first.stop = [&] { return bakeReady.load() || waiting(); };
                    // A stop by hand meanwhile ends the frame with what it has, the grid let go (made again with the next).
                    first.drain = watch.drain;
                    first.checkpoint = nullptr;
                    first.checkpointSeconds = 0;
                    async::RenderOptions firstOptions = options;
                    firstOptions.watch = &first;
                    const std::vector<unsigned> baking = scene.pendingBakes;
                    scene.pendingBakes.clear();
                    std::vector<std::pair<std::shared_ptr<cpu::VdbGridData>, volume::Grid>> made;
                    std::thread bakeThread([&, bakedFor = scene.plan] {
                        for (unsigned v : baking) made.push_back(cpu::rebakeVolume(*bakedFor, v, &bakeCancel));
                        bakeReady = true;
                    });
                    try {
                        async::RenderResult before = renderer->render(firstOptions);
                        if (before.drained && !before.failed && !before.rgba.empty()) {
                            stoppedEarly = true;
                            result = std::move(before);
                        }
                    } catch (const std::exception& e) {
                        std::printf("MoonRay XPU2: the frame before the volume's grid stopped: %s\n", e.what());
                    }
                    if (waiting() || stoppedEarly) bakeCancel = true;
                    bakeThread.join();
                    if (stoppedEarly) scene.pendingBakes = baking;  // made again with the next frame
                    bool whole = !stoppedEarly && !waiting() && made.size() == baking.size();
                    for (const auto& m : made) whole = whole && m.first != nullptr;
                    if (whole) {
                        auto next = std::make_shared<cpu::Plan>(*scene.plan);
                        for (size_t q = 0; q < baking.size(); ++q) {
                            const unsigned k = next->volumes[baking[q]].densityGrid;
                            next->volumeGrids[k] = made[q].first;
                            next->volumeGridViews[k] = made[q].second;
                        }
                        outlines.watch(nullptr, id, 0, 0);
                        renderer.reset();
                        scene.plan = next;
                        scene.cpuScene = std::make_unique<async::CpuScene>(scene.plan, std::move(*scene.cpuScene));
                        if (gpu && gpuUsable && !gpu->updatePlacements(scene.plan)) gpu->prepare(scene.plan);
                        gpuPlan = scene.plan;
                        renderer = std::make_unique<async::Renderer>(scene.plan, *scene.cpuScene, gpuUsable ? gpu.get() : nullptr);
                        renderer->deviceRatio(deviceRatio);
                        outlines.watch(renderer.get(), id, width, height);
                        hideBelow = std::min(reached, 0.25);
                        frameShown = false;
                        std::printf("MoonRay XPU2: %zu moved volumes' grids made again in %.2f s on a worker; the frame rendered to %.0f%% meanwhile\n",
                                    baking.size(), std::chrono::duration<double>(Clock::now() - bakeBegan).count(), reached * 100.0);
                        std::fflush(stdout);
                    }
                }
                // XPU2 RT (Rhea): whether this realtime frame is Rhea's (said when it changes), and its frames: short frames of
                // persistent probes, each through XPU2's renderer with Rhea's samples a pixel, its picture published as the
                // frame's previews are, until a command comes (a camera move, an edit), a stop, or phase 2's samples reach
                // the frame's samples a pixel (as XPU2's realtime frame ends).
                // The kit's status reads these lines (native.execution_status): "XPU2 Rhea active" while Rhea renders realtime,
                // "XPU2 active" once a frame is XPU2's alone again.
                auto rheaFits = [&] {
                    const std::string why = !scene.plan->realtime ? std::string("not realtime")
                                            : !rheaWanted         ? std::string("XPU2 RT's engine is XPU2")
                                                                  : rhea::unsupported(*scene.plan);
                    if (why != rheaRefused) {
                        rheaRefused = why;
                        if (why.empty())
                            std::printf("MoonRay XPU2: realtime by Rhea (persistent probes; XPU2's samples where they do not hold)\n");
                        else
                            std::printf("MoonRay XPU2: frames by XPU2 alone, not Rhea's: %s\n", why.c_str());
                        std::fflush(stdout);
                    }
                    return why.empty();
                };
                const bool rheaNow = rheaFits();
                auto rheaFrames = [&](const async::RenderOptions& base) {
                    async::RenderResult shown;
                    // Other geometry than the probes were found on (the full plan after a coarse first pass, a camera move that
                    // tessellates camera-dependent geometry again): the probes forgotten, the last picture kept for the warp.
                    const void* geometry = scene.plan->meshes.empty() ? nullptr : static_cast<const void*>(scene.plan->meshes.front().data.get());
                    if (geometry != rheaGeometry) rheaView.resetProbes();
                    rheaGeometry = geometry;
                    rheaView.op.threads = std::max(1u, std::min(8u, unsigned(base.threads)));
                    // Investigation switches: phase 1's weight (XPU2_SESSION_RHEA_M0; 0, Rhea's sample map with XPU2's
                    // samples alone), the coverage rule (XPU2_SESSION_RHEA_COVERAGE=1: on), each frame's reconstruction
                    // and masks written into a folder (XPU2_SESSION_RHEA_DEBUG).
                    if (const char* m0 = std::getenv("XPU2_SESSION_RHEA_M0")) rheaView.op.m0 = rheaView.op.m0Directional = std::atof(m0);
                    rheaView.op.coverage = envOn("XPU2_SESSION_RHEA_COVERAGE", false);
                    rheaView.op.slant = envOn("XPU2_SESSION_RHEA_SLANT", true);
                    rheaView.op.planeLight = envOn("XPU2_SESSION_RHEA_PLANE_LIGHT", true);
                    rheaView.op.residentTextures = envOn("XPU2_SESSION_RHEA_RESIDENT_TEXTURES", true);
                    // The virtual planes past the probes (rhea/planes.h): slanted planes, the back plane, and whether a pixel
                    // either holds still asks for a probe.
                    rheaView.op.planar = envOn("XPU2_SESSION_RHEA_PLANAR", true);
                    rheaView.op.backPlane = envOn("XPU2_SESSION_RHEA_BACK_PLANE", true);
                    rheaView.op.quietNeed = envOn("XPU2_SESSION_RHEA_QUIET_NEED", true);
                    rheaView.op.backDemod = envOn("XPU2_SESSION_RHEA_BACK_DEMOD", false);
                    rheaView.op.backGather = envOn("XPU2_SESSION_RHEA_BACK_GATHER", true);
                    rheaView.op.prune = envOn("XPU2_SESSION_RHEA_PRUNE", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PLANAR_WEIGHT")) rheaView.op.planarWeight = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_BACK_WEIGHT")) rheaView.op.backWeight = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PLANAR_SUPPORT")) rheaView.op.planarSupport = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAG_HOLD")) rheaView.op.dragHold = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_TRUSTED_SPP")) rheaView.op.trustedSpp = unsigned(std::atoi(v));
                    rheaView.op.warp = envOn("XPU2_SESSION_RHEA_WARP", true);
                    // The warp as a mesh gradient (rhea/mesh_warp.h), its cells, depth jump and soft share; whether a warp may
                    // be the next warp's source (it was: a long drag went black).
                    rheaView.op.warpMesh = envOn("XPU2_SESSION_RHEA_WARP_MESH", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_WARP_CELL")) rheaView.op.warpCell = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_WARP_JUMP")) rheaView.op.warpJump = std::atof(v);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_WARP_SOFT")) rheaView.op.warpSoft = std::atof(v);
                    rheaView.op.warpChain = envOn("XPU2_SESSION_RHEA_WARP_CHAIN", false);
                    // The drag's picture from colours kept on the surfaces (rhea/object_warp.h, DESIGN.md 30): on by default;
                    // its rays, rings and the store's cells (pixels a side). Off: the mesh gradient.
                    rheaView.op.objectSpace = envOn("XPU2_SESSION_RHEA_OBJECT_SPACE", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_RAYS")) rheaView.op.objectRays = size_t(std::max(1000.0, std::atof(v)));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_RINGS")) rheaView.op.objectRings = unsigned(std::max(1, std::atoi(v)));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_LOOKUP_UP")) rheaView.op.objectLookupUp = std::max(-1, std::atoi(v));
                    rheaView.op.learnRaw = envOn("XPU2_SESSION_RHEA_LEARN_RAW", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DEPTH_FILL")) rheaView.op.objectFillDepth = std::max(0.0, std::atof(v));
                    rheaView.op.objectAdaptive = envOn("XPU2_SESSION_RHEA_ADAPTIVE", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_ADAPT_COLOUR")) rheaView.op.objectAdaptColour = std::max(0.0, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_STORE_SCALE")) rheaView.op.storeScale = std::max(0.5, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_GRAZING")) rheaView.op.storeGrazing = std::max(1.0, std::atof(v));
                    // The user's composite (2026-11-22): light and albedo apart in the store, the albedo finer.
                    rheaView.op.storeAlbedo = envOn("XPU2_SESSION_RHEA_STORE_ALBEDO", false);
                    // An investigation: each phase one's colour, depth and state written into this folder (phase1-<n>.bin).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PHASE1_DUMP")) rheaView.op.phaseOneDump = v;
                    // View-dependent light (rhea/DESIGN.md 35): a surface's specular light made again for each view from the
                    // light reflected toward it (needs the /rhea_diffuse output). Its reflectance's most and the share of a
                    // cell's samples that must know their reflection.
                    rheaView.op.specular = envOn("XPU2_SESSION_RHEA_SPECULAR", false);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SPEC_MAX")) rheaView.op.specMax = std::max(0.0, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SPEC_SHARE")) rheaView.op.specShare = std::clamp(std::atof(v), 0.0, 1.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SPEC_BLUR")) rheaView.op.specBlur = std::clamp(std::atof(v), 0.0, 3.0);
                    rheaView.op.specTrace = envOn("XPU2_SESSION_RHEA_SPEC_TRACE", false);
                    // Edges by object and crease (rhea/DESIGN.md 38), and cells of one object each.
                    rheaView.op.objectEdges = envOn("XPU2_SESSION_RHEA_OBJECT_EDGES", false);
                    rheaView.op.storeObjects = envOn("XPU2_SESSION_RHEA_STORE_OBJECTS", true);
                    rheaView.op.storeSparse = envOn("XPU2_SESSION_RHEA_SPARSE", true);  // on by default (the user, 2026-11-28: it works, Rhea faster)
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SPARSE_TOLERANCE")) rheaView.op.storeSparseTolerance = std::clamp(std::atof(v), 0.0, 10.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SPARSE_MIN")) rheaView.op.storeSparseMinWeight = std::clamp(std::atof(v), 0.0, 1000.0);
                    // Phase one's light smoothed over its surfaces (rhea/DESIGN.md 39), and its settings.
                    rheaView.op.smooth = envOn("XPU2_SESSION_RHEA_SMOOTH", false);
                    // Rhea Draft (rhea/DESIGN.md 42): black lines over smooth light; on by the kit's Draft (draft.txt) or here.
                    rheaDraftEnv = envOn("XPU2_SESSION_RHEA_DRAFT", false);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_LINE")) {
                        float c[3] = {0, 0, 0};
                        if (std::sscanf(v, "%f,%f,%f", &c[0], &c[1], &c[2]) == 3)
                            for (int k = 0; k < 3; ++k) rheaView.objectWarp.op.lineColour[k] = rheaDraftLine[k] = c[k];
                    }
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_SAMPLES")) rheaDraftSamples = std::clamp(std::atoi(v), 1, 4);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_CREASE")) rheaDraftCrease = std::clamp(std::atof(v), 0.0, 1.0);
                    // The lines' width in pixels (0: one a 1100 pixels of the view's width).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_WIDTH")) rheaView.objectWarp.op.lineApart = std::clamp(std::atof(v), 0.0, 8.0);
                    // The lines faded with distance: none at this many times the view's median depth (object_warp.h; 0: no fade).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_FADE")) rheaView.objectWarp.op.lineFade = std::clamp(std::atof(v), 0.0, 100.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_OPACITY")) rheaView.objectWarp.op.lineOpacity = float(std::clamp(std::atof(v), 0.0, 1.0));
                    // Rhea Draft's vector look (object_warp.h Options::vector): on unless 0; its bands (0 smooth), paper's
                    // light, and the share over the gradient a highlight shows from.
                    rheaView.objectWarp.op.vector = envOn("XPU2_SESSION_RHEA_DRAFT_VECTOR", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_BANDS")) rheaView.objectWarp.op.vectorBands = std::clamp(std::atoi(v), 0, 16);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_PAPER")) rheaView.objectWarp.op.paper = float(std::clamp(std::atof(v), 0.0, 100.0));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_HIGHLIGHT")) rheaView.objectWarp.op.highlightFrom = std::clamp(std::atof(v), 0.01, 4.0);
                    // Its contrast, saturation and the far surfaces' lift toward paper (object_warp.h Options).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_CONTRAST")) rheaView.objectWarp.op.vectorContrast = std::clamp(std::atof(v), 0.25, 4.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_SATURATION")) rheaView.objectWarp.op.vectorSaturation = std::clamp(std::atof(v), 0.0, 3.0);
                    rheaView.objectWarp.op.vectorMaterialAlbedo = envOn("XPU2_SESSION_RHEA_DRAFT_MATERIAL_ALBEDO", true);
                    // Its textures posterized (object_warp.h Options::poster, rhea/posterized.h): on unless 0; the bake's
                    // texels a side and its colours.
                    rheaView.objectWarp.op.poster = envOn("XPU2_SESSION_RHEA_POSTER", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_POSTER_SIZE")) rheaView.objectWarp.op.posterSize = std::clamp(std::atoi(v), 8, 512);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_POSTER_LEVELS")) rheaView.objectWarp.op.posterLevels = std::clamp(std::atoi(v), 1, 4);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_LIFT")) rheaView.objectWarp.op.vectorLift = std::clamp(std::atof(v), 0.0, 1.0);
                    // Its shading and highlights softened: a Gaussian's sigma in fine-grid nodes (0: none).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_VECTOR_BLUR")) rheaView.objectWarp.op.vectorBlur = std::clamp(std::atof(v), 0.0, 32.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_VECTOR_BLUR_CREASE")) rheaView.objectWarp.op.vectorBlurCrease = std::clamp(std::atof(v), -1.0, 1.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_VECTOR_GLASS")) rheaView.objectWarp.op.vectorGlass = std::clamp(std::atof(v), 0.0, 4.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_VECTOR_FLOOR")) rheaView.objectWarp.op.vectorFloor = std::clamp(std::atof(v), 0.0, 1.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_VECTOR_DEBUG")) rheaView.objectWarp.op.vectorDebug = v;
                    rheaView.op.learnSpecular = envOn("XPU2_SESSION_RHEA_LEARN_SPECULAR", false);
                    // The coarse first picture left out of a view the store knows this share of (object_warp.h; 0: always shown).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SKIP_COARSE")) rheaView.objectWarp.op.skipCoarseKnown = std::clamp(std::atof(v), 0.0, 1.0);
                    // XPU2's samples in Rhea Draft: 0 the picture stays drawn (they teach the store, its colours redrawn),
                    // 1 XPU2's picture fades in as it converges (progressive).
                    rheaDraftXpu2 = envOn("XPU2_SESSION_RHEA_DRAFT_XPU2", true);
                    // Rhea Draft at rest: the seconds its vector look takes to give way to the radiance cache's colours, XPU2's
                    // samples fading in over them (object_warp.h Options::vectorMix; 0: the vector look stays under XPU2).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DRAFT_SETTLE")) rheaDraftSettle = std::clamp(std::atof(v), 0.0, 30.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SMOOTH_PASSES")) rheaView.op.smoothPasses = std::clamp(std::atoi(v), 0, 6);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SMOOTH_DEPTH")) rheaView.op.smoothDepth = std::max(1e-4, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SMOOTH_NORMAL")) rheaView.op.smoothNormal = std::max(0.0, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_SMOOTH_LIGHT")) rheaView.op.smoothLight = std::max(1e-3, std::atof(v));
                    // XPU2's samples filtered before they are stored (rhea/DESIGN.md 40), and its settings.
                    rheaView.op.sampleFilter = envOn("XPU2_SESSION_RHEA_SAMPLE_FILTER", true);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_FILTER_RADIUS")) rheaView.op.filterRadius = std::clamp(std::atoi(v), 0, 4);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_FILTER_RANGE")) rheaView.op.filterRange = std::max(0.1, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_FILTER_NOISE")) rheaView.op.filterNoise = std::max(1e-3, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_CREASE_COS")) rheaView.op.creaseCos = std::clamp(std::atof(v), -1.0, 1.0);
                    // Phase one's finished picture through screen-space anti-aliasing (FXAA; the user, 2026-11-22).
                    rheaView.op.objectAntialias = envOn("XPU2_SESSION_RHEA_AA", true);
                    // Its rays four at a time where the scene is triangles alone (Embree's packets).
                    rheaView.op.objectPackets = envOn("XPU2_SESSION_RHEA_PACKETS", true);
                    // Realtime's first frame: a first look from the hits' material colours (the user, 2026-11-22: "when RT
                    // gets turned on first, it doesn't use Rhea, it goes straight to standard RT XPU2").
                    rheaView.op.objectFirstLook = envOn("XPU2_SESSION_RHEA_FIRST_LOOK", true);
                    if (const char* debug = std::getenv("XPU2_SESSION_RHEA_DEBUG")) rheaView.op.debugFolder = debug;
                    const auto began = Clock::now();
                    async::GpuLane* lane = gpu && gpuUsable ? gpu.get() : nullptr;
                    // Rhea renders the camera's moves, XPU2 the camera at rest (rhea/DESIGN.md 24). A camera move with
                    // probes in hand: one frame of Rhea's for where the camera now is, shown as soon as it lands. Else (a
                    // new scene, an edit): the probes placed for the camera, lit by XPU2's frame below once it is done.
                    // Probes off by default (the user tried both in Modo, 2026-11-22: "probes off is better"): the warp and
                    // XPU2 alone - no probes placed, no frame of Rhea's, nothing learnt from XPU2's frames; a move is the
                    // camera's change since the last frame. XPU2_SESSION_RHEA_PROBES=1: the probes, Rhea's frame, the planes.
                    const bool probesOn = envOn("XPU2_SESSION_RHEA_PROBES", false);
                    // An item moved by its transform counts as a move (rheaItemMoves): phase one draws it where it now is.
                    const bool moving = probesOn ? rheaView.hasProbes() && rheaView.cameraChanged(*scene.plan)
                                                 : rheaView.movedSince(*scene.plan) || rheaItemMoves();
                    rheaView.see(*scene.plan);
                    double rheaSeconds = 0;
                    // Rhea's first pictures denoised in the Beauty view (rheaDenoiseNow): its frame, and XPU2's pictures folded
                    // into it or into the warp while XPU2's frame is short of rheaDenoiseBelow; the warp (a mesh gradient,
                    // already smooth) and XPU2's frame at rest as they are.
                    const bool rheaDenoise = envOn("XPU2_SESSION_RHEA_DENOISE", true);
                    double rheaDenoiseBelow = 0.5;
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_DENOISE_BELOW")) rheaDenoiseBelow = std::atof(v);
                    auto publish = [&](const async::RenderResult& r, double fraction, bool denoise) {
                        if (watch.previewAov && watch.previewAov() && watch.previewResult) {
                            rheaDenoiseNow = rheaDenoise && denoise;
                            watch.previewResult(r, fraction);
                            rheaDenoiseNow = false;
                        } else if (watch.preview) {
                            std::vector<float> rgb(size_t(width) * height * 3);
                            for (size_t i = 0; i < size_t(width) * height; ++i)
                                for (int c = 0; c < 3; ++c) {
                                    const float v = r.rgba[i * 4 + c];
                                    rgb[i * 3 + c] = std::isfinite(v) ? v : 0.0f;
                                }
                            watch.preview(rgb, width, height, fraction);
                        }
                    };
                    // A camera move's first picture (rhea/DESIGN.md 26): the last one moved into the new view at once, before
                    // any of the GPU's work, so that a drag follows the mouse step by step whatever a frame costs.
                    bool warpedNow = false;
                    // How long since the last camera move began (each stamped as it begins): a drag's steps come about 60 to
                    // 80 ms apart, the test scene's separate moves 0.33 s.
                    const auto moveBegan = Clock::now();
                    const double sinceLastMove = rheaMoveSeen ? std::chrono::duration<double>(moveBegan - rheaLastMove).count() : 1e9;
                    if (moving) rheaLastMove = moveBegan, rheaMoveSeen = true;
                    // A drag: moves faster than Rhea's frame lands (the last one stopped by this move, or this move sooner
                    // after the last than that frame took) take no frame of Rhea's: XPU2's frame at once, the warp folded in.
                    // It lasts until XPU2's frame ends or runs longer than Rhea's would (rheaFrameStopped cleared below).
                    const bool dragging = moving && (rheaFrameStopped || sinceLastMove < 1.2 * rheaFrameCost);
                    // Phase one for the camera: the drag's picture, streamed (the colours on the surfaces, rhea/object_warp.h:
                    // the coarse grid's picture, then ring by ring), each picture shown as it lands, the next move stopping it.
                    // finishing: the stream the last frame did not finish, for the camera where it stopped (the mouse let go),
                    // its pictures shown only past those already on screen.
                    auto phaseOne = [&](bool finishing) {
                        const auto warpBegan = Clock::now();
                        rheaView.traceScene = scene.cpuScene.get();
                        unsigned stage = 0;
                        const unsigned already = finishing ? rheaStagesShown : 0;
                        // The view the kit shows, looked up once (each lookup reads its view.txt): its outputs, or the beauty.
                        const bool viaResult = watch.previewAov && watch.previewAov() && watch.previewResult;
                        std::vector<float> rgb;
                        auto show = [&](const async::RenderResult& r) {
                            if (viaResult) watch.previewResult(r, 0.0);
                            else if (watch.preview) {
                                rgb.resize(size_t(width) * height * 3);
                                for (size_t i = 0; i < size_t(width) * height; ++i)
                                    for (int c = 0; c < 3; ++c) {
                                        const float v = r.rgba[i * 4 + c];
                                        rgb[i * 3 + c] = std::isfinite(v) ? v : 0.0f;
                                    }
                                watch.preview(rgb, width, height, 0.0);
                            }
                        };
                        bool shownStage = false;
                        // A drag's step: its coarse picture and its finished one alone (rheaEarlyPhaseOne's ringsShown).
                        const bool ringsShown = !rheaDragStep || envOn("XPU2_SESSION_RHEA_DRAG_RINGS", false);
                        rheaView.onStage = [&](const async::RenderResult& picture) {
                            // A ring's picture the kit has no room for yet (it takes one at a time) is left out, not made.
                            if (++stage > already && (stage == 1 || ringsShown) && !(useShared && !sharedReady())) {
                                show(picture);
                                rheaView.publishedWarp();
                                shownStage = true;
                            }
                            return (rheaDragStep && rheaDragFinish) || !(watch.stop && watch.stop());  // (rheaDragFinish)
                        };
                        rheaUseCard(true);
                        const unsigned ringsWas = rheaView.op.objectRings;
                        if (!ringsShown) rheaView.op.objectRings = 1;  // its rings unseen: one ring (rheaEarlyPhaseOne)
                        const async::RenderResult* first = rheaView.warpTo(*scene.plan);
                        rheaView.op.objectRings = ringsWas;
                        // The CPU scene is the session's, made again on edits; the card's hits are for this view alone.
                        rheaView.onStage = nullptr, rheaView.traceScene = nullptr;
                        rheaUseCard(false);
                        if (!first) return false;
                        // The finished picture shown whatever: the kit takes one picture at a time, and one it had not taken yet
                        // kept the next out (a ring's picture stayed on screen in its place). It waits for the kit, 50 ms at most.
                        if (shownStage) {
                            const auto until = Clock::now() + std::chrono::milliseconds(50);
                            while (useShared && !sharedReady() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        show(*first);
                        rheaView.publishedWarp();
                        rheaPhaseOneDone = rheaView.warpComplete();
                        rheaStagesShown = std::max(already, rheaPhaseOneDone ? stage + 1 : stage);
                        const double took = std::chrono::duration<double>(Clock::now() - warpBegan).count();
                        if (rheaView.objectDrawn) {
                            const rhea::ObjectWarp& ow = rheaView.objectWarp;
                            rheaKnown = 1.0 - ow.unknown;
                            rheaStatus(rheaKnown, false);
                            std::printf("MoonRay XPU2: Rhea: %s from the surfaces' colours in %.3f s (first picture %.3f s, %u pictures%s; %zu rays, "
                                        "%zu of them at edges, every %u pixels%s, %zu on the graphics card in %.1f ms; %.0f%% of rays unknown to the store, "
                                        "%zu cells in it; coarse rays %.1f ms, "
                                        "coarse picture %.1f ms, rings' rays %.1f ms, rings' pictures %.1f ms, FXAA %.1f ms, shown %.1f ms)\n",
                                        finishing ? "the stopped picture finished" : "the camera's picture", took, ow.firstSeconds, ow.stages,
                                        rheaPhaseOneDone ? "" : ", stopped by the next move", ow.rays, ow.edgeRays, ow.stride,
                                        ow.packetsUsed ? ", four at a time" : "", ow.cardRays, ow.cardSeconds * 1e3, ow.unknown * 100.0, rheaView.store.cells(),
                                        ow.coarseRaySeconds * 1e3, ow.coarsePictureSeconds * 1e3, ow.ringRaySeconds * 1e3, ow.ringPictureSeconds * 1e3,
                                        ow.fxaaSeconds * 1e3, ow.stageSeconds * 1e3);
                            std::printf("MoonRay XPU2: Rhea: phase one's view: %.1f%% from the store, %.1f%% first look, %.1f%% unknown (%zu cells)\n",
                                        std::max(0.0, 1.0 - ow.unknown - ow.firstLooks) * 100.0, ow.firstLooks * 100.0, ow.unknown * 100.0,
                                        rheaView.store.cells());
                        } else {
                            const rhea::MeshWarp& mw = rheaView.warpMeshInfo();
                            std::printf("MoonRay XPU2: Rhea: the last picture moved to the camera in %.3f s (%.0f%% of it landed; mesh %zu points, "
                                        "%zu triangles, cells of %u, built in %.3f s)\n",
                                        took, rheaView.warpShare * 100.0, mw.valid() ? mw.vertexCount : size_t(0),
                                        mw.valid() ? mw.triangleCount : size_t(0), mw.cellSize, mw.buildSeconds);
                        }
                        std::fflush(stdout);
                        return true;
                    };
                    if (moving) {
                        if (rheaEarlyDone) warpedNow = rheaView.hasWarp();  // shown ahead of the GPU
                        else if (phaseOne(false)) warpedNow = true;
                        // In a drag (dragging, or this move within 0.15 s of the last), the next step looked for a moment before
                        // any of the GPU's work: it comes about 60 ms after this one, and a GPU frame begun takes longer to stop
                        // than the warp takes (0.2 s at 720p). A move on its own goes to the GPU at once: held, the test
                        // scene's moves 0.3 s apart lost a quarter of XPU2's time and doubled their error.
                        // A step of a drag the kit follows (rheaDragStep): phase one alone, XPU2 held until the next command, the
                        // next step or the release (the user, 2026-11-22: no XPU2 during drags), the card left to phase one's
                        // first hits. Held XPU2_SESSION_RHEA_DRAG_WAIT seconds at most (5): the mouse held still that long is a
                        // camera at rest, and XPU2's frame begins.
                        // (Not where the store is filling: XPU2's frame begins at once, rheaFillUnknown.)
                        const bool dragAlone = warpedNow && rheaDragStep && !probesOn && rheaDragAlone && !rheaFilling;
                        if (dragAlone || (!rheaFilling && warpedNow && rheaView.op.dragHold > 0 && (dragging || sinceLastMove < 0.15))) {
                            const double holdFor = dragAlone ? rheaDragWait : rheaView.op.dragHold;
                            const auto held = Clock::now();
                            while (std::chrono::duration<double>(Clock::now() - held).count() < holdFor) {
                                if (watch.stop && watch.stop()) {
                                    rheaView.keepScreenPublished(*scene.plan);
                                    rheaView.keepLast(*scene.plan);
                                    rheaUnfinished = true;  // the warp on screen
                                    shown.cancelled = true;
                                    return shown;
                                }
                                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                            }
                        }
                    }
                    bool rheaFramed = false;
                    if (moving && !dragging && probesOn) {
                        const auto frameBegan = Clock::now();
                        auto plan = rheaView.prepare(scene.plan, *scene.cpuScene);
                        if (lane) lane->updateCamera(plan);
                        const auto prepared = Clock::now();
                        async::RenderOptions o = base;
                        async::Watch inner;
                        inner.stop = watch.stop;
                        o.watch = &inner;
                        async::RenderResult r;
                        {
                            async::Renderer frame(plan, *scene.cpuScene, lane);
                            r = frame.render(o);
                        }
                        const auto rendered = Clock::now();
                        // The GPU's configuration back to the scene's own plan (no sample map) for XPU2's frame.
                        if (lane) lane->updateCamera(scene.plan);
                        if (r.failed) return r;
                        if (r.cancelled) {
                            // Stopped by the next move: the moves come faster than this frame lands (a drag).
                            rheaFrameStopped = true;
                            rheaFrameCost = std::max(rheaFrameCost, std::chrono::duration<double>(Clock::now() - frameBegan).count());
                            shown.cancelled = true;
                            return shown;
                        }
                        rheaView.finish(r, shown);
                        rheaFramed = true;
                        rheaView.publishedCopy(shown);
                        rheaSeconds = std::chrono::duration<double>(Clock::now() - frameBegan).count();
                        rheaFrameStopped = false, rheaFrameCost = rheaSeconds;
                        std::printf("MoonRay XPU2: Rhea frame: probes %.3f s (%zu, %zu new), render %.3f s (%llu GPU samples, %llu CPU), finish %.3f s; "
                                    "%.0f%% of the picture verified, phase 1 in %.0f%% (probes %.0f%%, slanted planes %.0f%% of %zu, back plane %.0f%%; "
                                    "planes %.3f s, back plane kept %.3f s); probes made dormant %zu, woken %zu, dormant in view %zu\n",
                                    std::chrono::duration<double>(prepared - frameBegan).count(), rheaView.probes, rheaView.spawned,
                                    std::chrono::duration<double>(rendered - prepared).count(), (unsigned long long)r.gpuSamples,
                                    (unsigned long long)r.cpuSamples, std::chrono::duration<double>(Clock::now() - rendered).count(),
                                    rheaView.verified * 100.0, rheaView.trusted * 100.0, rheaView.shareFront * 100.0, rheaView.sharePlanar * 100.0,
                                    rheaView.regions, rheaView.shareBack * 100.0, rheaView.planesSeconds, rheaView.storeSeconds, rheaView.pruned,
                                    rheaView.woken, rheaView.dormant);
                        std::fflush(stdout);
                        publish(shown, 0.0, true);
                        if (watch.stop && watch.stop()) {
                            shown.cancelled = true;
                            return shown;
                        }
                    } else {
                        // The probes placed for the camera (a drag's step, a new scene, an edit), lit by XPU2's frame.
                        if (probesOn) rheaView.place(scene.plan, *scene.cpuScene);
                        // No move, while the last frame stopped short with its warp (or its fade) on screen for this camera:
                        // the mouse let go, Modo telling of the camera once more where the drag left it (the user,
                        // 2026-11-22, "the fade should also occur on mouse release as well when XPU2 realtime takes over").
                        // XPU2's frame fades in over what is on screen, as after a move; else it is XPU2's own.
                        if (!moving) {
                            rheaFrameStopped = false;
                            const bool release = rheaUnfinished && !probesOn && rheaView.hasWarp();
                            if (!release) {
                                rheaView.dropWarp();
                                // Nothing to warp (an edit, the scene told again): XPU2's frame fades in over what is on screen
                                // for this camera, as after a move, not its first pictures black where its samples have not
                                // reached (the user, 2026-11-22: "there are moments when black blocks start generating from
                                // xpu2, which shouldn't occur").
                                if (!probesOn && envOn("XPU2_SESSION_RHEA_EDIT_FADE", true)) rheaView.screenWarp(*scene.plan);
                            }
                            // Phase one stopped part way by the release: it finishes first (the user, 2026-11-22: "rhea should
                            // finish its phase one then have xpu2 gracefully follow"), then XPU2's frame fades in over it.
                            else if (!rheaPhaseOneDone && phaseOne(true)) warpedNow = true;
                        }
                    }
                    rheaUnfinished = false;
                    // The pictures of XPU2's frame: with Rhea's frame folded in where there was one, else the warp.
                    const bool warpOnly = !rheaFramed && rheaView.hasWarp();
                    // The completion fade (rhea/DESIGN.md 29, the user's design, 2026-11-22): after a move XPU2's frame
                    // finishes its seed region by region, the regions where the warp is likely worst first
                    // (RenderOptions::regionalBatch, Realtime::warpRegions); a region shows only once finished (every sample of
                    // its seed in), fading in over fadeSeconds, feathered inward from its edges; XPU2's samples short of
                    // that never show (no squares of the devices' progress). The frame ends as XPU2's own picture.
                    // XPU2_SESSION_RHEA_COMPLETION=0: XPU2's samples blended into the warp as they come (mergeWarp).
                    // XPU2's light as it comes (rhea/DESIGN.md 41; the user, 2026-11-27: "Rhea takes too long to show all of
                    // its light samples, the older progressive/incremental way was better"): every picture each pixel's
                    // samples so far over phase one counted as prior samples (Realtime::progressive), no region waiting for
                    // its seed; the frame ends on XPU2's own picture. XPU2_SESSION_RHEA_PROGRESSIVE=0: the regions' fade
                    // below. XPU2_SESSION_RHEA_PROGRESSIVE_PRIOR: phase one's samples (8).
                    rheaReadDraft();
                    // Rhea Draft with no region, XPU2's picture not wanted: the drawing stays, redrawn from the store as XPU2
                    // teaches it (twice a second, and at the frame's end); with a region, XPU2 renders inside it alone
                    // (RenderOptions::share), the drawing outside (Realtime::progressive shows phase one where XPU2 has no
                    // samples).
                    const bool draftDrawn = rheaDraftOn && warpOnly && !rheaDraftRegionOn && !rheaDraftXpu2;
                    const bool draftRegion = rheaDraftOn && warpOnly && rheaDraftRegionOn;
                    auto lastDraftDrawn = Clock::now();
                    std::function<void(async::RenderResult&, double)> showDraft;  // showPicture, once it is made
                    auto redrawDraft = [&](double fraction) {
                        async::RenderResult d;
                        rheaView.traceScene = scene.cpuScene.get();
                        const bool made = rheaView.warpInto(*scene.plan, d);
                        rheaView.traceScene = nullptr;
                        if (made && showDraft) showDraft(d, fraction);
                        lastDraftDrawn = Clock::now();
                    };
                    const bool progressive = warpOnly && envOn("XPU2_SESSION_RHEA_PROGRESSIVE", true);
                    double progressivePrior = 8.0;
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_PRIOR")) progressivePrior = std::max(0.0, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_PART")) rheaView.op.progressivePart = std::max(0.1, std::atof(v));
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_KEEP")) rheaView.op.progressiveKeep = std::clamp(std::atof(v), 0.0, 1.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_SPREAD")) rheaView.op.progressiveSpread = std::max(0.0, std::atof(v));
                    // The fade by coverage (rhea_realtime.h progressiveCover): its reach in pixels at 1280 wide (0: off) and hold.
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_COVER")) rheaView.op.progressiveCover = std::clamp(std::atof(v), 0.0, 128.0);
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_PROGRESSIVE_COVER_HOLD")) rheaView.op.progressiveCoverHold = std::clamp(std::atof(v), 0.0, 1000.0);
                    const bool completion = warpOnly && !progressive && envOn("XPU2_SESSION_RHEA_COMPLETION", true);
                    const auto lightBegan = Clock::now();
                    double lastLightSaid = -1;
                    // How much of the view shows XPU2's light (a line every 0.25 s; measured, rhea/DESIGN.md 41).
                    auto sayLight = [&](double share) {
                        const double t = std::chrono::duration<double>(Clock::now() - lightBegan).count();
                        if (lastLightSaid >= 0 && t - lastLightSaid < 0.25 && share < 1.0) return;
                        lastLightSaid = t;
                        std::printf("MoonRay XPU2: Rhea: XPU2's light on %.1f%% of the view at %.2f s\n", share * 100.0, t);
                        std::fflush(stdout);
                    };
                    double fadeSeconds = 0.2;
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_FADE_SECONDS")) fadeSeconds = std::max(0.0, std::atof(v));
                    // Each region as it finishes, feathered, blended with phase one by the head start (Realtime::headStart):
                    // the user, 2026-11-22, "the fade in should be smarter, filling in batches of areas instead of waiting
                    // for the buckets to refine" (the car's whole seed took 29 s). XPU2_SESSION_RHEA_FADE_WHOLE=1: the fade
                    // once XPU2's whole grid is in, the picture all at once (earlier: "the fade in should know when XPU2's
                    // grid has been fully loaded so the fade is seamless", when the regions came in raw and noisy).
                    const bool fadeWhole = envOn("XPU2_SESSION_RHEA_FADE_WHOLE", false);
                    struct Fade {
                        std::vector<std::uint16_t> tileBatch;  // each 8-pixel tile's region
                        unsigned regions = 0, tilesX = 0, tilesY = 0;
                        std::vector<double> doneAt;            // when each region was first seen finished (-1: not yet)
                        std::vector<float> tileAlpha, blurred, alpha;
                    } fade;
                    const auto fadeBegan = Clock::now();
                    auto fadeNow = [&] { return std::chrono::duration<double>(Clock::now() - fadeBegan).count(); };
                    if (completion) {
                        const unsigned cells = ((width + 63) / 64) * ((height + 63) / 64);
                        unsigned want = std::clamp(cells / 6, 4u, 16u);
                        if (const char* v = std::getenv("XPU2_SESSION_RHEA_REGIONS")) want = unsigned(std::max(1, std::atoi(v)));
                        if (rheaView.warpRegions(want, 64, fade.tileBatch)) {
                            for (std::uint16_t b : fade.tileBatch) fade.regions = std::max<unsigned>(fade.regions, b + 1u);
                            fade.tilesX = (width + 7) / 8, fade.tilesY = (height + 7) / 8;
                            fade.doneAt.assign(fade.regions, -1.0);
                        }
                    }
                    // Each pixel's alpha now: a region finished (XPU2 past its pass, or the frame ended) fades in smoothly
                    // over fadeSeconds; the tiles' alphas blurred twice by [1 2 1] each way and spread bilinearly over the
                    // pixels, an unfinished tile's pixels kept at 0 (the feather goes inward). Whether a fade is under way.
                    auto fadeAlpha = [&](bool ended) -> bool {
                        const double now = fadeNow();
                        const unsigned passed = ended ? fade.regions : std::min<unsigned>(renderer->retiredPasses(), fade.regions);
                        if (fadeWhole) {
                            // Every region finished: one fade over the whole picture, from the moment the last one did.
                            const size_t pixels = size_t(width) * height;
                            fade.alpha.resize(pixels);
                            if (passed < fade.regions) {
                                std::fill(fade.alpha.begin(), fade.alpha.end(), 0.0f);
                                return true;
                            }
                            if (fade.doneAt[0] < 0) std::fill(fade.doneAt.begin(), fade.doneAt.end(), now);
                            const double t = fadeSeconds > 0 ? std::clamp((now - fade.doneAt[0]) / fadeSeconds, 0.0, 1.0) : 1.0;
                            std::fill(fade.alpha.begin(), fade.alpha.end(), float(t * t * (3 - 2 * t)));
                            return t < 1;
                        }
                        bool going = false;
                        std::vector<float> regionAlpha(fade.regions, 0.0f);
                        for (unsigned b = 0; b < fade.regions; ++b) {
                            if (b < passed && fade.doneAt[b] < 0) fade.doneAt[b] = now;
                            if (fade.doneAt[b] < 0) {
                                going = true;
                                continue;
                            }
                            const double t = fadeSeconds > 0 ? std::clamp((now - fade.doneAt[b]) / fadeSeconds, 0.0, 1.0) : 1.0;
                            regionAlpha[b] = float(t * t * (3 - 2 * t));
                            going = going || t < 1;
                        }
                        const unsigned tx = fade.tilesX, ty = fade.tilesY;
                        const size_t tiles = size_t(tx) * ty;
                        fade.tileAlpha.resize(tiles), fade.blurred.resize(tiles);
                        for (size_t t = 0; t < tiles; ++t) fade.tileAlpha[t] = regionAlpha[fade.tileBatch[t]];
                        for (int pass = 0; pass < 2; ++pass) {
                            for (unsigned j = 0; j < ty; ++j)
                                for (unsigned i = 0; i < tx; ++i) {
                                    const size_t c = size_t(j) * tx + i;
                                    fade.blurred[c] = 0.25f * fade.tileAlpha[i > 0 ? c - 1 : c] + 0.5f * fade.tileAlpha[c] + 0.25f * fade.tileAlpha[i + 1 < tx ? c + 1 : c];
                                }
                            for (unsigned j = 0; j < ty; ++j)
                                for (unsigned i = 0; i < tx; ++i) {
                                    const size_t c = size_t(j) * tx + i;
                                    fade.tileAlpha[c] = 0.25f * fade.blurred[j > 0 ? c - tx : c] + 0.5f * fade.blurred[c] + 0.25f * fade.blurred[j + 1 < ty ? c + tx : c];
                                }
                        }
                        const size_t pixels = size_t(width) * height;
                        fade.alpha.resize(pixels);
                        for (U32 y = 0; y < height; ++y) {
                            const double v = (double(y) + 0.5 - 4.0) / 8.0;
                            const int j0 = std::clamp(int(std::floor(v)), 0, int(ty) - 1), j1 = std::min(j0 + 1, int(ty) - 1);
                            const float fy = float(std::clamp(v - j0, 0.0, 1.0));
                            for (U32 x = 0; x < width; ++x) {
                                const size_t own = size_t(y / 8) * tx + x / 8;
                                if (regionAlpha[fade.tileBatch[own]] <= 0) {
                                    fade.alpha[size_t(y) * width + x] = 0;
                                    continue;
                                }
                                const double u = (double(x) + 0.5 - 4.0) / 8.0;
                                const int i0 = std::clamp(int(std::floor(u)), 0, int(tx) - 1), i1 = std::min(i0 + 1, int(tx) - 1);
                                const float fx = float(std::clamp(u - i0, 0.0, 1.0));
                                const float* a = fade.tileAlpha.data();
                                const float top = (1 - fx) * a[size_t(j0) * tx + i0] + fx * a[size_t(j0) * tx + i1];
                                const float bot = (1 - fx) * a[size_t(j1) * tx + i0] + fx * a[size_t(j1) * tx + i1];
                                fade.alpha[size_t(y) * width + x] = (1 - fy) * top + fy * bot;
                            }
                        }
                        return going;
                    };
                    // The camera at rest: XPU2's own frame (its sampling generations, its samples where the noise is),
                    // each of its pictures folded into Rhea's sums as it comes, phase 1 fading out as the frame goes on.
                    async::Watch rest = watch;
                    if (completion && fade.regions) rest.previewSeconds = std::min(rest.previewSeconds, 0.04);  // the fades' pace
                    bool wanted = false;  // the session's previews want the outputs (a denoised or other view)
                    double lastFraction = 0;
                    rest.previewAov = [&] {
                        wanted = watch.previewAov && watch.previewAov();
                        return true;  // the outputs resolved in every picture: Rhea's direct light is among them
                    };
                    // A picture to the view the kit shows (the session's own path: denoised, an output, or the beauty).
                    auto showPicture = [&](async::RenderResult& merged, double fraction) {
                        if (wanted && watch.previewResult) {
                            // Under the completion fade, the Beauty view shows XPU2's finished regions as XPU2 RT does (raw):
                            // denoised while they fade in and raw after, they would pop noisy; Denoised Beauty denoises it all.
                            rheaDenoiseNow = rheaDenoise && !completion && (rheaFramed || warpOnly) && fraction < rheaDenoiseBelow;
                            watch.previewResult(merged, fraction);
                            rheaDenoiseNow = false;
                        } else if (watch.preview) {
                            const size_t pixels = size_t(width) * height;
                            std::vector<float> rgb(pixels * 3);
                            std::vector<unsigned char> covered(pixels, 1);
                            bool gaps = false;
                            for (size_t i = 0; i < pixels; ++i) {
                                for (int c = 0; c < 3; ++c) {
                                    const float x = merged.rgba[i * 4 + c];
                                    rgb[i * 3 + c] = std::isfinite(x) ? x : 0.0f;
                                }
                                if (merged.counts.size() == pixels && !merged.counts[i]) covered[i] = 0, gaps = true;
                            }
                            // Pixels no sample has reached, from those that have (as XPU2 RT's own pictures): never black.
                            if (gaps) async::Renderer::fillGaps(rgb, covered, width, height);
                            watch.preview(rgb, width, height, fraction);
                        }
                    };
                    showDraft = showPicture;
                    // Pictures of whole passes alone (async::RenderOptions::passPictures; the user, 2026-11-22: "there
                    // shouldn't be black grid XPU2 iterations, that should be hidden until they're done and there's another
                    // fade"): XPU2 hands over a picture only once every pass sent out has completed (the seed's regions, then
                    // each of its generations), none part way. The first fades in over the warp, each after it over the one
                    // before. The fades run on a thread of their own, a picture every 30 ms: XPU2 hands one over every 0.25
                    // to 0.4 s on a heavy scene (the user's dragon), and a 0.2 s fade on its pictures went from one to the
                    // next in a step ("there's no fade"). XPU2_SESSION_RHEA_PASS_PICTURES=0: its pictures as they come.
                    const bool passMode = completion && fade.regions && fadeWhole && envOn("XPU2_SESSION_RHEA_PASS_PICTURES", true);
                    enum : int { FadeIdle, FadeRunning, FadeDone };
                    std::atomic<int> fadeState{FadeIdle};
                    std::atomic<bool> fadeQuit{false};
                    std::mutex fadeMutex;
                    // A picture to fade to: shown (with the head start, Realtime::headStart), and XPU2's own (raw), which the
                    // store learns from (the same where no head start): phase one's colours never fed back into it.
                    struct FadePicture {
                        std::shared_ptr<const async::RenderResult> shown, raw;
                    };
                    FadePicture fadeNext;                                     // the next picture to fade to (fadeMutex)
                    std::shared_ptr<const async::RenderResult> fadeBase;     // the picture the last fade ended on (null: the warp)
                    std::shared_ptr<const async::RenderResult> fadeBaseRaw;  // and its XPU2's own
                    // XPU2_SESSION_RHEA_HEAD_START: phase one's colour counted as so many samples (8; 0: no head start).
                    if (const char* v = std::getenv("XPU2_SESSION_RHEA_HEAD_START")) rheaView.op.headStart = std::max(0.0, std::atof(v));
                    unsigned headStarted = 0;  // pictures shown with the head start this frame
                    auto withHeadStart = [&](const async::RenderResult& r, bool last) {
                        FadePicture p;
                        p.raw = std::make_shared<const async::RenderResult>(r);
                        p.shown = p.raw;
                        if (!last) {
                            auto h = std::make_shared<async::RenderResult>();
                            if (rheaView.headStart(r, *h)) p.shown = std::move(h), ++headStarted;
                        }
                        return p;
                    };
                    std::thread fadeThread;
                    U32 shownPasses = 0;  // the passes of the last picture handed to the fades
                    unsigned fades = 0;   // the fades this frame
                    struct FadeJoin {
                        std::atomic<bool>& quit;
                        std::thread& thread;
                        ~FadeJoin() {
                            if (thread.joinable()) {
                                quit = true;
                                thread.join();
                            }
                        }
                    } fadeJoin{fadeQuit, fadeThread};
                    // While the fades' thread shows pictures, the view the kit shows is not looked up again (the session's
                    // previewAov writes what its previewResult, on that thread, reads).
                    rest.previewAov = [&] {
                        if (fadeState.load() != FadeRunning) wanted = watch.previewAov && watch.previewAov();
                        return true;  // the outputs resolved in every picture: Rhea's direct light is among them
                    };
                    // One picture faded into another by a: top's pixels where it has samples, else base's (no pixel without one).
                    auto crossFade = [&](const async::RenderResult& from, const async::RenderResult& top, float a, async::RenderResult& out) {
                        out = top;
                        const size_t n = size_t(width) * height;
                        if (from.rgba.size() != n * 4 || top.rgba.size() != n * 4) return;
                        const size_t stride = n ? top.aov.size() / n : 0;
                        const bool aovs = stride && from.aov.size() == top.aov.size();
                        out.counts.resize(n);
                        cpu::parallelRange(n, [&](size_t begin, size_t end) {
                            for (size_t i = begin; i < end; ++i) {
                                const bool sampled = i < top.counts.size() && top.counts[i] > 0;
                                const float k = sampled ? a : 0.0f;
                                if (k >= 1.0f) continue;
                                for (int c = 0; c < 4; ++c) out.rgba[i * 4 + c] = from.rgba[i * 4 + c] + k * (top.rgba[i * 4 + c] - from.rgba[i * 4 + c]);
                                if (k < 0.5f && aovs) std::copy_n(&from.aov[i * stride], stride, &out.aov[i * stride]);
                                out.counts[i] = std::max<std::uint32_t>(sampled ? top.counts[i] : 0u, 1u);
                            }
                        });
                    };
                    // One fade, from the picture the last ended on (or the warp) to top, over fadeSeconds.
                    auto fadeTo = [&](const FadePicture& picture) {
                        const async::RenderResult& top = *picture.shown;
                        const double began = fadeNow();
                        const std::vector<float> ones(size_t(width) * height, 1.0f);
                        // The picture it ends on, raw: kept for the next fade and the next move's warp.
                        async::RenderResult end;
                        double endCoverage = 1.0;
                        if (fadeBase) crossFade(*fadeBase, top, 1.0f, end);
                        else endCoverage = rheaView.completeWarp(top, ones, end);
                        // Denoised Beauty: the picture it ends on denoised once, the denoised picture on screen cross-faded
                        // into it (through the denoiser at each step, a fade got one picture between).
                        std::vector<float> clean;
                        DenoisedPicture from;
                        bool denoised = false;
                        if (wanted && denoiser && denoising(currentView)) {
                            {
                                std::lock_guard<std::mutex> lock(denoisedMutex);
                                from = lastDenoised;
                            }
                            denoised = denoiser->denoise(realtimePicture(end), clean) && clean.size() == size_t(width) * height * 3;
                        }
                        float shownA = 0;  // how far the fade on screen has come
                        for (;;) {
                            const double t = fadeSeconds > 0 ? std::clamp((fadeNow() - began) / fadeSeconds, 0.0, 1.0) : 1.0;
                            const float a = float(t * t * (3 - 2 * t));
                            shownA = t >= 1 ? 1.0f : a;
                            if (denoised) {
                                const bool blend = from.ready && from.w == width && from.h == height && from.rgb.size() == clean.size();
                                std::lock_guard<std::mutex> lock(sharedMutex);
                                if (id == liveId && useShared)
                                    shared.publish(id, "denoised_beauty", width, height, [&](size_t i, float* px) {
                                        for (int c = 0; c < 3; ++c)
                                            px[c] = blend ? from.rgb[i * 3 + c] + a * (clean[i * 3 + c] - from.rgb[i * 3 + c]) : clean[i * 3 + c];
                                    });
                            } else if (t < 1) {
                                async::RenderResult merged;
                                if (fadeBase) crossFade(*fadeBase, top, a, merged);
                                else rheaView.completeWarp(top, std::vector<float>(size_t(width) * height, a), merged);
                                showPicture(merged, lastFraction);
                            } else {
                                showPicture(end, lastFraction);
                            }
                            if (t >= 1 || fadeQuit) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(30));
                        }
                        if (denoised) {
                            std::lock_guard<std::mutex> lock(denoisedMutex);
                            lastDenoised.rgb = clean, lastDenoised.w = width, lastDenoised.h = height, lastDenoised.id = id, lastDenoised.ready = true;
                        }
                        if (shownA >= 1) {
                            auto kept = std::make_shared<const async::RenderResult>(end);
                            if (picture.raw != picture.shown) {
                                // The store's source: XPU2's own picture as it would have ended the fade.
                                async::RenderResult endRaw;
                                double rawCoverage = 1.0;
                                if (fadeBaseRaw) crossFade(*fadeBaseRaw, *picture.raw, 1.0f, endRaw);
                                else rawCoverage = rheaView.completeWarp(*picture.raw, ones, endRaw);
                                fadeBaseRaw = std::make_shared<const async::RenderResult>(endRaw);
                                rheaView.published(std::move(endRaw), rawCoverage);
                            } else {
                                fadeBaseRaw = kept;
                                rheaView.published(std::move(end), endCoverage);
                            }
                            fadeBase = std::move(kept);
                            return;
                        }
                        // Stopped part way by a move: the picture as on screen, between the two (Realtime::screenAsWarp reads
                        // it). Between two of XPU2's it is XPU2's; from the warp, no source for the next move's warp.
                        async::RenderResult now;
                        if (fadeBase) crossFade(*fadeBase, top, shownA, now);
                        else rheaView.completeWarp(top, std::vector<float>(size_t(width) * height, shownA), now);
                        rheaView.published(std::move(now), fadeBase ? 1.0 : 0.0);
                    };
                    // The fades' thread: each picture handed to it faded to in turn, the newest where several came meanwhile.
                    auto runFades = [&] {
                        for (;;) {
                            FadePicture top;
                            {
                                std::lock_guard<std::mutex> lock(fadeMutex);
                                if (!fadeNext.shown || fadeQuit) {
                                    fadeState = FadeDone;
                                    return;
                                }
                                top = std::move(fadeNext);
                                fadeNext = FadePicture{};
                            }
                            fadeTo(top);
                        }
                    };
                    // A picture to fade to: to the fades' thread, started where it is not running.
                    auto handToFades = [&](FadePicture top) {
                        std::lock_guard<std::mutex> lock(fadeMutex);
                        fadeNext = std::move(top);
                        if (fadeState.load() == FadeRunning) return;
                        if (fadeThread.joinable()) fadeThread.join();  // done: it set FadeDone under this lock and returned
                        fadeState = FadeRunning;
                        fadeThread = std::thread(runFades);
                    };
                    // The store learns from XPU2's samples as they come (Realtime::learn): at each pass's end, twice a second
                    // meanwhile, and as the frame ends or stops (below).
                    U32 learnedPasses = 0;
                    auto lastLearn = Clock::now();
                    size_t learnedPixels = 0;
                    rheaView.learnBegin();
                    // Rhea Draft's vector look settling into the radiance cache's colours as the frame goes (vectorMix),
                    // phase one drawn again at each tenth of the way, XPU2's samples fading in over it (progressive).
                    const auto settleBegan = Clock::now();
                    const bool vectorSettles = rheaView.objectWarp.op.vector && progressive && !draftDrawn && !draftRegion;
                    rheaView.objectWarp.op.vectorMix = 0;
                    // XPU2's picture all at once (the user, 2026-11-29: "since rhea has that 1 second radiance cache
                    // overlay, we can have the unbiased render come all at once instead of progressive"; at its first
                    // whole pass): Rhea's picture is shown, settling, until every pixel has XPU2's samples; then XPU2's
                    // crossfades in over it in one go (XPU2_SESSION_RHEA_WHOLE_FADE seconds, 0.3) and refines in place.
                    // XPU2_SESSION_RHEA_WHOLE=0: XPU2's samples blended in as they come, as before (progressive).
                    const bool rheaWhole = progressive && envOn("XPU2_SESSION_RHEA_WHOLE", true);
                    const double rheaWholeFade = [] {
                        const char* v = std::getenv("XPU2_SESSION_RHEA_WHOLE_FADE");
                        return v ? std::clamp(std::atof(v), 0.0, 10.0) : 0.3;
                    }();
                    bool wholeIn = false;
                    auto wholeAt = Clock::now();
                    auto settleVector = [&] {
                        if (!vectorSettles || wholeIn) return;  // XPU2's picture in: Rhea's settle is no longer seen
                        const double since = std::chrono::duration<double>(Clock::now() - settleBegan).count();
                        const float k = rheaDraftSettle > 0 ? float(std::clamp(since / rheaDraftSettle, 0.0, 1.0)) : 0.0f;
                        float& mix = rheaView.objectWarp.op.vectorMix;
                        if (!(k >= 1.0f && mix < 1.0f) && k - mix < 0.1f) return;
                        mix = k;
                        async::RenderResult d;
                        rheaView.traceScene = scene.cpuScene.get();
                        rheaView.warpInto(*scene.plan, d);
                        rheaView.traceScene = nullptr;
                    };
                    // Off XPU2's path after a release (the user, 2026-12-01: XPU2 RT alone reached its last picture
                    // sooner, "the timing into unbiased would be as fast as normal xpu2 rt"): with XPU2's picture all at
                    // once, the store learns once, from what XPU2 rendered when the frame ends or is stopped (below), not
                    // at each pass between XPU2's launches. XPU2_SESSION_RHEA_LEARN_DURING=1: at each pass, as before.
                    const bool learnDuring = envOn("XPU2_SESSION_RHEA_LEARN_DURING", !rheaWhole);
                    rest.previewResult = [&](const async::RenderResult& sofar, double fraction) {
                        lastFraction = fraction;
                        if (rheaView.op.learnRaw && learnDuring) {
                            const U32 retired = renderer->retiredPasses();
                            if (retired > learnedPasses || std::chrono::duration<double>(Clock::now() - lastLearn).count() > 0.5) {
                                learnedPasses = retired, lastLearn = Clock::now();
                                learnedPixels += rheaView.learn(*scene.plan, sofar, scene.cpuScene.get());
                            }
                        }
                        if (passMode) {
                            // Only pictures of whole passes, the seed's first (every region of it in): XPU2's grid whole.
                            const U32 passes = renderer->picturedPasses();
                            if (passes == async::Renderer::NotPictured || passes < fade.regions || passes <= shownPasses) return;
                            shownPasses = passes;
                            if (!fades++) std::fill(fade.doneAt.begin(), fade.doneAt.end(), fadeNow());
                            handToFades(withHeadStart(sofar, false));
                            return;
                        }
                        settleVector();
                        if (draftDrawn) {
                            if (fraction >= 1.0 || std::chrono::duration<double>(Clock::now() - lastDraftDrawn).count() > 0.5) redrawDraft(fraction);
                            return;
                        }
                        async::RenderResult merged, source;
                        bool started = false;   // merged has the head start; source is the same picture without it
                        double coverage = 1.0;  // the share of pixels XPU2's samples reached (a picture mostly a warp is no source)
                        if (completion && fade.regions) {
                            fadeAlpha(false);
                            // The regions finished, with phase one's head start; the store's source without it.
                            async::RenderResult withStart;
                            started = rheaView.headStart(sofar, withStart);
                            if (started) {
                                ++headStarted;
                                rheaView.completeWarp(withStart, fade.alpha, merged);
                                coverage = rheaView.completeWarp(sofar, fade.alpha, source);
                            } else
                                coverage = rheaView.completeWarp(sofar, fade.alpha, merged);  // the share wholly XPU2's
                            size_t lit = 0;
                            for (float a : fade.alpha) lit += a >= 0.5f;
                            sayLight(fade.alpha.empty() ? 0.0 : double(lit) / double(fade.alpha.size()));
                        } else if (rheaWhole && fraction < 1.0) {
                            // Rhea's picture until XPU2's first whole pass, then XPU2's crossfading in over it at once.
                            if (!wholeIn) {
                                size_t reached = 0;
                                for (const auto c : sofar.counts) reached += c > 0;
                                // Whenever XPU2's picture is able, during Rhea's settle into the radiance cache too (the user,
                                // 2026-11-29: "during the 3 seconds when xpu2's picture is able"): XPU2 renders from the
                                // camera's rest on, and a heavy scene's first whole pass may take longer than the settle.
                                if (!sofar.counts.empty() && reached == sofar.counts.size()) wholeIn = true, wholeAt = Clock::now();
                            }
                            const double sinceWhole = wholeIn ? std::chrono::duration<double>(Clock::now() - wholeAt).count() : 0.0;
                            const bool rheaShown = !wholeIn || (rheaWholeFade > 0 && sinceWhole < rheaWholeFade);
                            // Rhea's picture only while it is on screen: past the crossfade, XPU2's alone (not made again
                            // at each of XPU2's pictures, between its launches).
                            async::RenderResult rhea;
                            const bool haveRhea = rheaShown && rheaView.progressive(sofar, rhea, 1e9) && rhea.rgba.size() == sofar.rgba.size();
                            if (!wholeIn) {
                                merged = haveRhea ? rhea : sofar;
                                coverage = haveRhea ? 0.0 : 1.0;
                                sayLight(0.0);
                            } else {
                                const double since = std::chrono::duration<double>(Clock::now() - wholeAt).count();
                                const double t = rheaWholeFade > 0 ? std::clamp(since / rheaWholeFade, 0.0, 1.0) : 1.0;
                                merged = sofar;
                                if (t < 1.0 && haveRhea)
                                    for (size_t i = 0; i < merged.rgba.size(); ++i)
                                        merged.rgba[i] = float(rhea.rgba[i] + t * (double(sofar.rgba[i]) - rhea.rgba[i]));
                                coverage = t;
                                sayLight(t);
                            }
                        } else if (progressive && fraction >= 1.0) {
                            merged = sofar;  // the frame's last picture: XPU2's own, bit for bit
                            sayLight(1.0);
                        } else if (progressive && rheaView.progressive(sofar, merged, progressivePrior)) {
                            // The next move's warp source only once XPU2's samples outweigh phase one almost everywhere.
                            coverage = rheaView.lastShown;
                            sayLight(rheaView.lastShown);
                        } else if (warpOnly) coverage = rheaView.mergeWarp(sofar, fraction, merged);
                        else rheaView.merge(sofar, fraction, merged);
                        struct Kept {
                            rhea::Realtime& view;
                            async::RenderResult& from;
                            double coverage;
                            ~Kept() { view.published(std::move(from), coverage); }  // after it is shown: kept for the next move's warp
                        } kept{rheaView, started ? source : merged, coverage};
                        showPicture(merged, fraction);
                    };
                    async::RenderOptions o = base;
                    o.watch = &rest;
                    // A drag's frame on the GPU alone, where the GPU renders the whole scene (no mesh left to the CPU lane,
                    // no object the routing left to the CPU alone): in Modo, its CPU lane on (the kit's Auto), XPU2's frame
                    // took 0.5 to 2.4 s to stop for the next step, waiting for the CPU's chunks; a launch of the GPU's stops
                    // in its window. At rest the frame is XPU2's own, both devices.
                    const bool gpuDrag = dragging && lane && o.mode == 2 && scene.plan->cpuOnlyMeshes == 0 && !sceneHasCpuAloneObjects &&
                                         envOn("XPU2_SESSION_RHEA_DRAG_GPU_ONLY", true);
                    if (gpuDrag) o.mode = 1;
                    if (completion && fade.regions) o.regionalBatch = fade.tileBatch, o.regionalCount = fade.regions;
                    o.passPictures = passMode;
                    if (draftRegion) {
                        o.share = true;
                        o.region[0] = int(std::floor(rheaDraftRegion[0] * width)), o.region[1] = int(std::floor(rheaDraftRegion[1] * height));
                        o.region[2] = int(std::ceil(rheaDraftRegion[2] * width)), o.region[3] = int(std::ceil(rheaDraftRegion[3] * height));
                    }
                    // A stop leaves the GPU's launches out behind it: the next move's phase one comes first (drainGpu after).
                    o.abandonOnCancel = envOn("XPU2_SESSION_RHEA_EARLY", true);
                    const auto restBegan = Clock::now();
                    rheaStatus(rheaKnown, true);  // XPU2 teaching the store
                    const async::RenderResult x = renderer->render(o);
                    const size_t pixels = size_t(width) * height;
                    // What XPU2 rendered, to its end or its stop (a drag's next step: whatever its samples reached).
                    if (rheaView.op.learnRaw && !x.failed) learnedPixels += rheaView.learn(*scene.plan, x, scene.cpuScene.get());
                    // Stopped with its GPU launches left out: their samples harvested by the next command (rheaHarvest).
                    if (x.cancelled && o.abandonOnCancel && lane && envOn("XPU2_SESSION_RHEA_HARVEST", true)) rheaHarvestPlan = scene.plan;
                    if (!x.cancelled && !x.failed) {
                        size_t reached = 0;
                        for (size_t i = 0; i < x.counts.size(); ++i) reached += x.counts[i] > 0;
                        rheaKnown = std::max(rheaKnown, pixels ? double(reached) / double(pixels) : 0.0);
                        rheaStatus(rheaKnown, false);
                    }
                    if (passMode && !x.cancelled && !x.failed && x.rgba.size() == pixels * 4 && (!fades || shownPasses < renderer->retiredPasses())) {
                        // The frame's end: its picture (its last passes, which ended it before a picture of them) faded to too,
                        // XPU2's own (no head start: the frame ends as XPU2's picture).
                        shownPasses = renderer->retiredPasses();
                        if (!fades++) std::fill(fade.doneAt.begin(), fade.doneAt.end(), fadeNow());
                        handToFades(withHeadStart(x, true));
                    }
                    // The fades' thread: let finish where the frame ended (a fade or two more), stopped by a move.
                    if (fadeThread.joinable()) {
                        if (x.cancelled || x.failed) fadeQuit = true;
                        while (passMode && fadeState.load() == FadeRunning && !fadeQuit) {
                            if (watch.stop && watch.stop()) fadeQuit = true;
                            else std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                        fadeThread.join();
                    }
                    if (x.failed) return x;
                    // The drag over: XPU2's frame ended, or ran longer than Rhea's frame takes (the moves have paused).
                    if (!x.cancelled || std::chrono::duration<double>(Clock::now() - restBegan).count() > 1.2 * rheaFrameCost) rheaFrameStopped = false;
                    double coverage = 1.0;
                    // Stopped before XPU2's picture had faded in whole: what is on screen, for a frame with no move after it.
                    const bool cut = completion && (x.cancelled || fadeQuit);
                    if (cut) rheaView.screenAsWarp();
                    rheaUnfinished = cut;
                    if (passMode) {
                        const std::vector<float> ones(pixels, 1.0f);
                        coverage = rheaView.completeWarp(x, ones, shown);
                        std::printf("MoonRay XPU2: Rhea: pass pictures, %u fades (the first at %.2f s), %u of them with phase one's head start%s\n",
                                    fades, fades ? fade.doneAt[0] : -1.0, headStarted, cut ? ", stopped" : "");
                        std::fflush(stdout);
                    } else if (completion && fade.regions && !x.cancelled && x.rgba.size() == size_t(width) * height * 4) {
                        // The regions the frame's end finished, faded in after it (pictures every 30 ms until each is whole,
                        // unless a move comes): the last picture is XPU2's own.
                        // With the head start while they fade in (the store's source without it), then phase one's share let
                        // go over fadeSeconds: the frame's last picture is XPU2's own, reached without a jump.
                        async::RenderResult xs;
                        const bool xStarted = rheaView.headStart(x, xs);
                        auto showEnd = [&](async::RenderResult& merged) {
                            if (wanted && watch.previewResult) watch.previewResult(merged, 1.0);
                            else if (watch.preview) {
                                std::vector<float> rgb(size_t(width) * height * 3);
                                for (size_t i = 0; i < size_t(width) * height; ++i)
                                    for (int c = 0; c < 3; ++c) {
                                        const float v = merged.rgba[i * 4 + c];
                                        rgb[i * 3 + c] = std::isfinite(v) ? v : 0.0f;
                                    }
                                watch.preview(rgb, width, height, 1.0);
                            }
                        };
                        while (fadeAlpha(true) && !(watch.stop && watch.stop())) {
                            async::RenderResult merged, raw;
                            const double whole = rheaView.completeWarp(x, fade.alpha, raw);
                            if (xStarted) rheaView.completeWarp(xs, fade.alpha, merged);
                            showEnd(xStarted ? merged : raw);
                            rheaView.published(std::move(raw), whole);
                            std::this_thread::sleep_for(std::chrono::milliseconds(30));
                        }
                        fadeAlpha(true);
                        if (xStarted) {
                            const auto letGo = Clock::now();
                            while (!(watch.stop && watch.stop())) {
                                const double t = fadeSeconds > 0 ? std::clamp(std::chrono::duration<double>(Clock::now() - letGo).count() / fadeSeconds, 0.0, 1.0) : 1.0;
                                // XPU2's own picture with the head start's share let go by a: its samples' counts kept (an
                                // unsampled pixel stays unsampled, the warp's: crossFade's counts of 1 showed them black).
                                const float a = float(t * t * (3 - 2 * t));
                                async::RenderResult blend = x, merged;
                                for (size_t i = 0; i < pixels && blend.rgba.size() == pixels * 4 && xs.rgba.size() == pixels * 4; ++i)
                                    if (i < x.counts.size() && x.counts[i] > 0)
                                        for (int c = 0; c < 3; ++c) blend.rgba[i * 4 + c] = xs.rgba[i * 4 + c] + a * (x.rgba[i * 4 + c] - xs.rgba[i * 4 + c]);
                                rheaView.completeWarp(blend, fade.alpha, merged);
                                showEnd(merged);
                                if (t >= 1) break;
                                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                            }
                        }
                        coverage = rheaView.completeWarp(x, fade.alpha, shown);
                        std::string when;
                        for (unsigned b = 0; b < fade.regions; ++b) {
                            char s[24];
                            std::snprintf(s, sizeof s, "%s%.2f", b ? " " : "", fade.doneAt[b]);
                            when += s;
                        }
                        std::printf("MoonRay XPU2: Rhea: completion fade, %u regions finished at %s s; %u pictures with phase one's head start\n",
                                    fade.regions, when.c_str(), headStarted);
                        std::fflush(stdout);
                    } else if (completion && fade.regions) coverage = rheaView.completeWarp(x, fade.alpha, shown);
                    else if (draftDrawn && !x.cancelled && !x.drained) {
                        redrawDraft(1.0);
                        shown = x, coverage = 0.0;
                    } else if (draftRegion && rheaView.progressive(x, shown, 0.0)) coverage = 0.0;  // XPU2's own inside, the drawing outside
                    else if (progressive && !x.cancelled && !x.drained) {
                        shown = x, coverage = 1.0;  // the frame's end: XPU2's own picture
                        sayLight(1.0);
                    } else if (progressive && rheaView.progressive(x, shown, progressivePrior)) coverage = rheaView.lastShown;
                    else if (warpOnly) coverage = rheaView.mergeWarp(x, x.cancelled || x.drained ? lastFraction : 1.0, shown);
                    else rheaView.merge(x, x.cancelled || x.drained ? lastFraction : 1.0, shown);
                    shown.cancelled = x.cancelled, shown.drained = x.drained;
                    rheaView.objectWarp.op.vectorMix = 0;  // the next move's picture: the vector look again
                    // The picture as shown, for the next move's warp: the frame's own, or the last it published (a frame of
                    // whole passes' pictures stopped: the last it showed, not its film part way through a pass).
                    // What is on screen, kept through an edit's reset (Realtime::screenWarp).
                    if (cut) rheaView.keepScreenPublished(*scene.plan);
                    else if (shown.rgba.size() == size_t(width) * height * 4) rheaView.keepScreen(*scene.plan, shown);
                    // A frame stopped before its film had a picture (a drag's step: phase one on screen): what was published.
                    else rheaView.keepScreenPublished(*scene.plan);
                    if (passMode && cut) rheaView.keepLast(*scene.plan);
                    else if (shown.rgba.size() == size_t(width) * height * 4) rheaView.keepShown(*scene.plan, shown, coverage);
                    else rheaView.keepLast(*scene.plan);
                    // The probes learn from XPU2's frame, as far as it came (a move stopped it, or it ended): on a heavy
                    // scene the first frame at rest may never end before a drag.
                    if (probesOn) rheaView.absorbRest(x);
                    if (!rheaView.op.debugFolder.empty()) {
                        // An investigation: the camera, its name and node transform, for scripted moves.
                        const rdl::SceneObject* cam = scene.source ? scene.source->getSceneVariables().get(rdl::SceneVariables::sCamera) : nullptr;
                        if (std::FILE* fh = std::fopen((rheaView.op.debugFolder + "/camera.txt").c_str(), "w")) {
                            std::fprintf(fh, "%s\n", cam ? cam->getName().c_str() : "");
                            for (int i = 0; i < 4; ++i)
                                for (int j = 0; j < 4; ++j) std::fprintf(fh, "%.9g%s", double(scene.plan->camera.cameraToRender.m[i][j]), i == 3 && j == 3 ? "\n" : " ");
                            std::fprintf(fh, "probe weight %.6g\n", rheaView.fieldWeight());
                            std::fclose(fh);
                        }
                    }
                    shown.seconds = std::chrono::duration<double>(Clock::now() - began).count();
                    if (x.cancelled)
                        std::printf("MoonRay XPU2: Rhea: XPU2's frame stopped in %.3f s (the CPU's workers %.3f s, the GPU's launches out %.3f s)\n",
                                    x.stopCpuSeconds + x.stopGpuSeconds, x.stopCpuSeconds, x.stopGpuSeconds);
                    std::printf("MoonRay XPU2: realtime by Rhea: %s, then XPU2's frame at rest %s in %.2f s; %zu probes, back plane %.0f%% (kept in %.3f s); "
                                "the store learned from %zu pixels' new samples%s (%zu cells, %.3f s learning so far)\n",
                                rheaFramed ? "a frame for the camera's move" : moving ? (warpedNow ? "a move (the last picture moved)" : "a move (no picture to move)") : probesOn ? "the probes placed" : "the camera at rest",
                                x.cancelled ? "stopped" : x.drained ? "drained" : "done",
                                shown.seconds - rheaSeconds, rheaView.probes, rheaView.backShare() * 100.0, rheaView.restStoreSeconds, learnedPixels,
                                rheaFilling ? ", a drag's step filling it" : "", rheaView.store.cells(), rheaView.learnSeconds);
                    std::fflush(stdout);
                    return shown;
                };
                // The checkpoints write the outputs of the plan that renders now: the full plan, where a coarse first pass's
                // (given them above) has made way for it.
                if (scene.plan->aovs && scene.plan->aovs->checkpoint) checkpoints.frame(scene.plan->aovs, &scene.displayFilters, width, height);
                // A checkpoint render, or one taken up from a save (Safe Denoising, Continue): every save can be taken up. A
                // frame by sampling generations saves between two of them, its sampling as any frame's (saveGenerations); a
                // uniform frame goes in stages of samples (stagedFrame). A deep render's saves are the frame so far.
                const bool checkpointed = scene.plan->aovs && (scene.plan->aovs->checkpoint || scene.plan->aovs->resume) &&
                                          !scene.plan->realtime && !scene.plan->aovs->deep;
                const bool generations = scene.plan->adaptive && (options.cellular || scene.plan->sampleBudget);
                if (stoppedEarly) {
                    // Stopped in the coarse first pass: its picture is the frame's (above).
                } else if (checkpointed && generations) {
                    const aov::Plan& outputs = *scene.plan->aovs;
                    const GenerationsHeader header = GenerationsHeader::of(*scene.plan, renderer->aovTables());
                    if (outputs.resume) {
                        const std::string path = stagedResumePath(outputs);
                        std::string why;
                        if (auto saved = loadGenerations(path, header, outputs.cryptoMultiPresence, why)) {
                            std::printf("MoonRay XPU2: the render taken up from %s: %u generations done\n", path.c_str(), saved->generated);
                            options.resumeFrom = std::move(saved);
                        } else {
                            std::printf("MoonRay XPU2: the render begun anew (%s)\n", why.c_str());
                        }
                        std::fflush(stdout);
                    }
                    if (outputs.checkpoint) {
                        const std::string savePath = stagedSavePath(outputs);
                        watch.checkpoint = nullptr;
                        watch.resumableSeconds = std::max(1.0, outputs.checkpointMinutes * 60.0);
                        watch.resumable = [&checkpoints, header, savePath](std::shared_ptr<async::ResumeState> state, async::RenderResult&& sofar) {
                            const U32 done = state->generated;
                            checkpoints.wait();  // a save under way first: a stop's save is never let go
                            checkpoints.save(std::move(sofar), [state, header, savePath, done] {
                                std::string error;
                                if (saveGenerations(savePath, header, *state, error))
                                    std::printf("MoonRay XPU2: checkpoint: %u generations, saved to %s\n", done, savePath.c_str());
                                else
                                    std::printf("MoonRay XPU2: checkpoint not saved: %s\n", error.c_str());
                                std::fflush(stdout);
                            });
                        };
                    }
                    result = renderer->render(options);
                    options.resumeFrom.reset();
                } else if (checkpointed)
                    result = stagedFrame(*renderer, options, watch, *scene.plan, checkpoints);
                else if (rheaNow)
                    result = rheaFrames(options);
                else
                    result = renderer->render(options);
                // Stopped while this frame's own pictures were still held back behind an earlier pass's (the coarse first
                // pass's): that pass's last picture was the one shown, and is the one kept below; the frame's few samples
                // would show as flat blocks in its place.
                const bool keepHeld = result.drained && !stoppedEarly && hideBelow > 0 && !frameShown &&
                                      heldPicture.size() == size_t(width) * height * 3 && result.rgba.size() == size_t(width) * height * 4;
                hideBelow = 0;
                checkpoints.wait();  // a save under way is whole before the frame's own files, or another scene
                if (renderer->deviceRatio() > 0) deviceRatio = renderer->deviceRatio();
                if (result.seededCells)
                    std::printf("MoonRay XPU2: cells by suitability: %u of %u the CPU's (%u the GPU would defer), GPU/CPU rate %.2f, probed in %.1f ms\n",
                                result.seededCpuCells, result.seededCells, result.seededDeferCells, result.seededRatio, result.seedSeconds * 1e3);
                if (result.deferred) std::printf("MoonRay XPU2: %llu samples deferred to the CPU\n", (unsigned long long)result.deferred);
                // Where a frame's time went: when the grid ran out of chunks, the GPU's launches and their rate, the parked
                // samples it ran again, and the fine-detail cache's loads and evictions.
                if (result.launches)
                    std::printf("MoonRay XPU2: grid empty at %.2f s of %.2f s; %llu GPU launches at %.0f samples a second; %llu parked samples run again; "
                                "fine-detail tiles loaded %llu, evicted %llu\n",
                                result.timeline.gridEmpty, result.seconds, (unsigned long long)result.launches, result.gpuItemsPerSecond,
                                (unsigned long long)result.parkedRun, (unsigned long long)result.fineLoaded, (unsigned long long)result.fineEvicted);
                if (result.gpuProfile[async::ProfileSample]) {
                    // The GPU profile (XPU2_PROFILE): each stage's share of the samples' time on the GPU.
                    const double all = double(result.gpuProfile[async::ProfileSample]);
                    const unsigned long long inStages = result.gpuProfile[async::ProfileTrace] + result.gpuProfile[async::ProfileShadow] +
                                         result.gpuProfile[async::ProfileShade] + result.gpuProfile[async::ProfilePresence] +
                                         result.gpuProfile[async::ProfileVolumes];
                    std::printf("MoonRay XPU2 profile: rays %.1f%%, shadow rays %.1f%%, materials %.1f%%, presence %.1f%%, volume crossings %.1f%%, "
                                "the rest (lights, lobes, AOVs, the path tracer) %.1f%%\n",
                                100 * result.gpuProfile[async::ProfileTrace] / all, 100 * result.gpuProfile[async::ProfileShadow] / all,
                                100 * result.gpuProfile[async::ProfileShade] / all, 100 * result.gpuProfile[async::ProfilePresence] / all,
                                100 * result.gpuProfile[async::ProfileVolumes] / all, 100 * (all - double(inStages)) / all);
                }
                if (result.gpuProfile[async::ProfileCountTrace] && result.gpuSamples) {
                    // The GPU profile's rays a sample: shadow rays (light samples', BSDF samples', the rest: subsurface,
                    // volumes), those a bounce stood for, and rays traced for hits.
                    const double n = double(result.gpuSamples);
                    const auto& g = result.gpuProfile;
                    std::printf("MoonRay XPU2 profile: a sample's rays: %.2f shadow (%.2f light samples', %.2f BSDF samples', %.2f others), %.2f stood for "
                                "by bounces, %.2f for hits\n",
                                g[async::ProfileCountShadow] / n, g[async::ProfileCountNee] / n, g[async::ProfileCountBsdf] / n,
                                (double(g[async::ProfileCountShadow]) - g[async::ProfileCountNee] - g[async::ProfileCountBsdf]) / n,
                                g[async::ProfileCountHeld] / n, g[async::ProfileCountTrace] / n);
                }
                if (result.provisional)
                    std::printf("MoonRay XPU2: %llu provisional samples (textures read a level up while their tiles landed), rendered again in full: "
                                "%llu on the GPU, %llu on the CPU\n",
                                (unsigned long long)result.provisional, (unsigned long long)result.refinedGpu, (unsigned long long)result.refinedCpu);
                if (result.failed) {
                    outlines.watch(nullptr, id, 0, 0);
                    fallback(result.error);
                    return 0;
                }
                // Realtime's denoised pictures: the one waiting is of this frame, which is over; the frame's last is
                // denoised below, once the one in hand is out.
                if (denoiser) {
                    if (result.cancelled) denoiser->drop();
                    else denoiser->flush();
                    if (const unsigned n = denoiser->taken())
                        std::printf("MoonRay XPU2: realtime: %u pictures denoised, the last in %.1f ms (OptiX)\n", n,
                                    denoiser->milliseconds());
                    const std::string error = denoiser->error();
                    if (!error.empty() && denoiserError.empty()) {
                        denoiserError = error;
                        std::printf("MoonRay XPU2: realtime pictures are not denoised: %s\n", error.c_str());
                    }
                }
                // Stopped by hand: the picture as its previews showed it, no black where the frame had not come to yet.
                if (result.drained && !result.cancelled) fillDrained(result, *scene.plan, renderer->aovTables().channels);
                if (keepHeld) {
                    for (size_t i = 0; i < size_t(width) * height; ++i)
                        for (int c = 0; c < 3; ++c) result.rgba[i * 4 + c] = heldPicture[i * 3 + c];
                    std::printf("MoonRay XPU2: stopped before this frame's pictures came as far as the coarse first pass's: its picture kept\n");
                }
                if (!result.cancelled) {
                    std::vector<float> rgb(size_t(width) * height * 3);
                    for (size_t i = 0; i < size_t(width) * height; ++i)
                        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = result.rgba[i * 4 + c];
                    // The last picture waits a moment for the host to have taken the one before it.
                    const auto until = Clock::now() + std::chrono::milliseconds(held ? 3000 : 300);
                    while (useShared && !sharedReady() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    if (held) {
                        // The keys asked for at a stop, each when the host has taken the one before.
                        for (const auto& key : holdKeys) {
                            const auto wait = Clock::now() + std::chrono::milliseconds(3000);
                            while (useShared && !sharedReady() && Clock::now() < wait) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            if (key == "beauty") publish(rgb, width, height);
                            else if (const aov::Output* out = previewOutput(key)) publishOutput(key, *out, result);
                        }
                        fs::remove(directory / "hold.txt", ignored);
                    } else {
                        const std::string view = viewKey();
                        std::vector<float> clean;
                        if (const aov::Output* out = previewOutput(view)) publishOutput(view, *out, result);
                        else if (denoising(view) && denoiser && denoiser->denoise(realtimePicture(result), clean)) {
                            std::lock_guard<std::mutex> lock(sharedMutex);
                            if (useShared)
                                shared.publish(id, "denoised_beauty", width, height, [&](size_t i, float* px) {
                                    px[0] = clean[i * 3];
                                    px[1] = clean[i * 3 + 1];
                                    px[2] = clean[i * 3 + 2];
                                });
                        } else publish(rgb, width, height);
                        if (scene.plan->aovs) {
                            const auto writing = Clock::now();
                            std::vector<std::string> warnings;
                            if (!scene.displayFilters.empty()) {
                                std::vector<std::vector<float>> filtered;
                                scene.displayFilters.run(*scene.plan->aovs, result, filtered);
                                size_t k = 0;
                                for (const aov::Output* out : scene.plan->aovs->all)
                                    if (out->result == aov::ResultDisplayFilter && k < filtered.size())
                                        result.displayFilters[out->name] = std::move(filtered[k++]);
                            }
                            const std::string error = aov::writeOutputs(*scene.plan->aovs, result, width, height, warnings);
                            for (const auto& w : warnings) std::puts(("MoonRay XPU2: " + w).c_str());
                            cpu::need(error.empty(), error);
                            // What a stop or a frame's end waits on before the kit has its files.
                            std::printf("MoonRay XPU2: %zu output files written in %.2f s\n", scene.plan->aovs->files.size(),
                                        std::chrono::duration<double>(Clock::now() - writing).count());
                            // Deep files (aov_deep_write.h), "Wrote deep:" as MoonRay says it.
                            if (scene.plan->aovs->deep && result.deep)
                                for (const aov::File& f : scene.plan->aovs->files) {
                                    bool mixed = false;
                                    if (!aov::deepFile(f, mixed)) continue;
                                    const std::string deepError = aov::writeDeepFile(f.name, f, *scene.plan->aovs, *result.deep, result.counts);
                                    cpu::need(deepError.empty(), deepError);
                                    std::printf("Wrote deep: %s\n", f.name.c_str());
                                }
                        }
                        if (standalone().on && !standalone().beauty.empty()) writeBeauty(standalone().beauty, result, width, height);
                        complete = true;
                        std::printf("MoonRay XPU2: %s in %.2f s (CPU %llu samples, GPU %llu)\n", result.drained ? "drained" : "finished",
                                    result.seconds, (unsigned long long)result.cpuSamples, (unsigned long long)result.gpuSamples);
                        std::printf("MoonRay XPU2: memory: %s; GPU lane %s\n", memoryText().c_str(), gpu ? gpu->memoryText().c_str() : "none");
                        logTextures(*scene.plan, gpu && gpuUsable ? gpu.get() : nullptr, false);
                    }
                }
                outlines.watch(nullptr, id, 0, 0);
            } catch (const std::exception& e) {
                outlines.watch(nullptr, id, 0, 0);
                // Out of memory on the machine or the card as the scene is made ready, with textures that could be smaller:
                // texture overflow mode, the frame again with them halved, before the scene is given up to MoonRay XPU.
                const std::string why = e.what();
                const bool memory = dynamic_cast<const std::bad_alloc*>(&e) || why.find("texture overflow") != std::string::npos ||
                                    why.find("Decoded texture budget") != std::string::npos || why.find("Aggregate host texture budget") != std::string::npos ||
                                    why.find("residency budget") != std::string::npos || why == "CUDA error 2" ||  // CUDA_ERROR_OUT_OF_MEMORY
                                    why == "OptiX error 7002";  // OPTIX_ERROR_HOST_OUT_OF_MEMORY
                if (memory && !loaded && texture::nextOverflowSide()) {
                    std::printf("MoonRay XPU2: %s: textures %s\n", why.c_str(), texture::overflowWords().c_str());
                    std::fflush(stdout);
                    denoiser.reset();
                    renderer.reset();
                    refining.reset();
                    scene.dropForOverflow();
                    gpuPlan.reset();
                    if (gpu) gpu->dropScene();  // what it holds of the scene gone before the scene is made again, not after
                    // Where realtime's textures are capped (Pyramid::realtimeSide), steps above the cap would free nothing there.
                    while (scene.realtimeAsked() && texture::Pyramid::realtimeSide() &&
                           texture::overflowSide().load() > texture::Pyramid::realtimeSide() && texture::nextOverflowSide()) {}
                    goto renderFrame;
                }
                fallback(e.what());
                return 0;
            }
        }
    frameEnd:
        // Rhea's fade in (FadingShared) finished before the frame says it is done: the kit ends the frame on DONE, and the
        // fade's ticker published up to its length after it. A command come meanwhile ends the fade at once.
        if (complete) {
            const double waited = shared.settle(sharedMutex, [&] { return waiting(); });
            if (waited >= 0) {
                std::printf("MoonRay XPU2: Rhea: the frame's end waited %.0f ms for the fade in to end\n", waited * 1e3);
                std::fflush(stdout);
            }
        }
        shared.sayHashes(id);
        event(complete ? "DONE" : "CANCELED", id);
        // Rhea's radiance cache on disk: the store written as a realtime frame ends, at most every 30 s while it learns.
        if (complete && rheaWanted) rheaCache.saveLive(rheaView.store, 30.0);
        // The camera at rest, the frame ended: views about it learned ahead (rheaLearnAhead) while no command waits.
        if (complete && rheaWanted && !standalone().on) rheaLearnAhead();
        // A render on its own ends with its frame.
        if (standalone().on) return complete ? 0 : 1;
        for (int tick = 0; !waiting(); ++tick) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            // The kit's Draft switched (draft.txt) with nothing else changed: phase one drawn again, with or without its
            // lines (XPU2's picture comes again with the next command).
            if (rheaWanted && tick % 5 == 0 && scene.plan && scene.plan->realtime && rheaReadDraft()) {
                rheaFadeIn = false;
                rheaEarlyPhaseOne();
            }
        }
        std::string mode_, delta, full;
        {
            std::ifstream file;
            std::istringstream memory;
            if (command.enabled()) memory.str(command.receive());
            else file.open(mailbox);
            std::istream& input = command.enabled() ? static_cast<std::istream&>(memory) : static_cast<std::istream&>(file);
            if (!std::getline(input, id) || !std::getline(input, mode_) || !std::getline(input, delta) || !std::getline(input, full)) {
                fallback("an incomplete Modo session command");
                return 1;
            }
            // A fifth line, "drag": a step of a drag the kit follows (rheaDragStep); none (older kits, the release): not one.
            std::string more;
            rheaDragStep = std::getline(input, more) && (more == "drag" || more == "drag\r");
        }
        // A drag's step under Rhea keeps geometry tessellated for the camera (Scene::keepCameraGeometry); the release, any
        // other command, tessellates it again. XPU2_SESSION_RHEA_DRAG_KEEP_TESSELLATION=0: each step tessellates it.
        scene.keepCameraGeometry = rheaDragStep && rheaWanted && envOn("XPU2_SESSION_RHEA_DRAG_KEEP_TESSELLATION", true);
        if (!command.enabled()) fs::remove(mailbox, ignored);
        if (mode_ == "quit") {
            // Rhea's radiance cache: a flush the kit asked for first (Clear Radiance Cache leaves nothing to write), then
            // on disk what is not written yet (rhea/rhea_cache.h).
            if (rheaWanted && rheaCache.on()) {
                if (rheaCache.flushAsked(rheaView.store)) std::printf("MoonRay XPU2: Rhea: radiance cache flushed\n");
                rheaCache.saveAll(rheaView.store);
                std::fflush(stdout);
            }
            return 0;
        }
        try {
            if (mode_ == "full") {
                std::vector<std::string> list;
                for (size_t at = 0;;) {
                    const size_t bar = full.find('|', at);
                    list.push_back(full.substr(at, bar == std::string::npos ? std::string::npos : bar - at));
                    if (bar == std::string::npos) break;
                    at = bar + 1;
                }
                refining.reset();
                scene.coarse = scene.coarseCamera = false;
                texture::resetOverflow();  // a scene loaded anew may fit: it steps down again if not
                if (gpu) gpu->dropScene();
                gpuPlan.reset();
                scene.load(list);
                scene.readTextureNeeds();
                event("RELOADED", id);
            } else if (mode_ == "delta") {
                scene.apply(delta);
            } else {
                fallback("an unknown Modo session command");
                return 1;
            }
        } catch (const std::exception& e) {
            fallback(std::string("the scene did not load: ") + e.what());
            return 0;
        }
    }
}

// moonray_xpu2 render -in <scene> [-in <more>] [-out <beauty>] [-threads <n>] [--mode 0|1|2]: the scene rendered by XPU2
// on this machine without Modo, as one frame of a preview session started with Render (its full samples, no coarse first
// pass), its render outputs written as the scene names them, and the beauty to -out where given. What XPU2 gives up is
// rendered by MoonRay from the same files, as a preview's is (MOONRAY_XPU2_MOONRAY, else runtime\moonray.exe beside
// runtime-xpu2). Exit code 0 when the picture is written, 1 otherwise.
int standaloneRender(int argc, char** argv, const fs::path& folder) {
    std::vector<char*> rest{argv[0]};
    std::string mode;
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--help" || k == "-h") {
            std::puts("moonray_xpu2 render -in <scene.rdla|.rdlb> [-in <more>] [-out <beauty.exr>] [-threads <n>] [--mode 0|1|2]\n"
                      "  Renders the scene with XPU2 on this machine, without Modo, and writes its render outputs as the scene\n"
                      "  names them; -out writes the beauty (with alpha) too. --mode: 0 the processor alone, 1 the graphics\n"
                      "  cards alone, 2 both (the default). A scene XPU2 cannot render is rendered by MoonRay instead.");
            return 0;
        }
        if (k == "--mode" && i + 1 < argc) {
            mode = argv[++i];
            continue;
        }
        rest.push_back(argv[i]);
    }
    Args args = parse(int(rest.size()), rest.data());
    if (args.scenes.empty()) {
        std::fprintf(stderr, "MoonRay XPU2 render: give the scene with -in (moonray_xpu2 render --help)\n");
        return 1;
    }
    // What the kit gives XPU2 when it starts it, where the shell has not: its own libraries and scene classes.
    auto setDefault = [](const char* name, const std::string& value) {
        if (!std::getenv(name)) _putenv_s(name, value.c_str());
    };
    const char* dso = std::getenv("RDL2_DSO_PATH");
    const char* root = std::getenv("REZ_MOONRAY_ROOT");
    const std::string heldDso = dso ? dso : "", heldRoot = root ? root : "";
    setDefault("RDL2_DSO_PATH", folder.u8string());
    setDefault("REZ_MOONRAY_ROOT", folder.u8string());
    const fs::path moonray = folder.parent_path() / "runtime" / "moonray.exe";
    if (fs::exists(moonray)) setDefault("MOONRAY_XPU2_MOONRAY", moonray.u8string());
    if (!mode.empty()) _putenv_s("XPU2_SESSION_MODE", mode.c_str());
    standalone().on = true;
    standalone().beauty = args.out;
    // A folder of its own for what the session stages, gone when it ends.
    const fs::path work = fs::temp_directory_path() / ("moonray_xpu2_render_" + std::to_string(GetCurrentProcessId()));
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    setDefault("TMPDIR", work.u8string());
    memoryCeiling();
    if (ceilingBytes) texture::textureBudget().store(std::max<uint64_t>(4ull << 30, uint64_t(ceilingBytes) / 2));
    texture::watchPressure(ceilingBytes);
    int code = 1;
    try {
        code = session(args, work);
        cpu::finishGeometryCache();
    } catch (const std::bad_alloc&) {
        fallback("MoonRay XPU2 ran out of the memory it may use (" + memoryText() + ")");
    } catch (const std::exception& e) {
        fallback(e.what());
    }
    fs::remove_all(work, ignored);
    if (!standalone().fellBack) return code;
    // MoonRay finds its own libraries beside it unless these name others: back as the shell had them.
    _putenv_s("RDL2_DSO_PATH", heldDso.c_str());
    _putenv_s("REZ_MOONRAY_ROOT", heldRoot.c_str());
    std::fprintf(stderr, "MoonRay XPU2 render: MoonRay renders the scene instead\n");
    return passThrough(int(rest.size()), rest.data());
}

// A crash said in the Render Log as the process ends (0xC0000005 alone said nothing of where): the exception and the
// faulting thread's stack, each frame as module+offset (for this program, addr2line -f -C -e moonray_xpu2.exe with
// 0x140000000 + the offset names the function). Written straight to the handle: a thread holding stdout's lock as
// another crashed would leave the report waiting for ever.
LONG WINAPI reportCrash(EXCEPTION_POINTERS* e) {
    static std::atomic<bool> once{false};
    if (once.exchange(true)) return EXCEPTION_CONTINUE_SEARCH;
    char text[6144];
    size_t n = 0;
    auto say = [&](const char* format, auto... values) {
        if (n >= sizeof text) return;
        const int k = std::snprintf(text + n, sizeof text - n, format, values...);
        if (k > 0) n = std::min(sizeof text, n + size_t(k));
    };
    const EXCEPTION_RECORD& r = *e->ExceptionRecord;
    say("\nMoonRay XPU2: ended by exception 0x%08lX", (unsigned long)r.ExceptionCode);
    if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2)
        say(" (%s 0x%llx)", r.ExceptionInformation[0] == 1 ? "writing" : r.ExceptionInformation[0] == 8 ? "running" : "reading",
            (unsigned long long)r.ExceptionInformation[1]);
    say(" on thread %lu, at:\n", (unsigned long)GetCurrentThreadId());
    CONTEXT c = *e->ContextRecord;
    for (int depth = 0; depth < 48 && c.Rsp; ++depth) {
        HMODULE m = nullptr;
        char path[MAX_PATH] = "?";
        if (c.Rip && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                        reinterpret_cast<LPCSTR>(c.Rip), &m))
            GetModuleFileNameA(m, path, MAX_PATH);
        const char* leaf = std::strrchr(path, '\\');
        say("  %s+0x%llx\n", leaf ? leaf + 1 : path, (unsigned long long)(c.Rip - reinterpret_cast<DWORD64>(m)));
        DWORD64 base = 0;
        PRUNTIME_FUNCTION f = c.Rip ? RtlLookupFunctionEntry(c.Rip, &base, nullptr) : nullptr;
        if (!f) {
            // A leaf function, or a call to nowhere: the return address is where the stack points.
            if (depth && !m) break;
            c.Rip = *reinterpret_cast<const DWORD64*>(c.Rsp);
            c.Rsp += 8;
        } else {
            void* data = nullptr;
            DWORD64 frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, f, &c, &data, &frame, nullptr);
        }
        if (!c.Rip) break;
    }
    DWORD wrote = 0;
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), text, DWORD(n), &wrote, nullptr);
    return EXCEPTION_CONTINUE_SEARCH;
}

}  // namespace

#include "rhizome_session.inc"

int main(int argc, char** argv) {
    SetUnhandledExceptionFilter(reportCrash);
    const fs::path folder = executableFolder();
    if (argc >= 2 && (std::string(argv[1]) == "rhizome" || std::string(argv[1]) == "--rhizome-master" || std::string(argv[1]) == "--rhizome-node")) {
        // A node or master renders: its memory ceiling and the texture watch, as a session's. The identity verbs print
        // their answer alone (a script reads the hash rhizome id prints).
        const std::string verb = argc >= 3 ? argv[2] : "";
        if (std::string(argv[1]) != "rhizome" || verb == "node" || verb == "master") {
            memoryCeiling();
            texture::watchPressure(ceilingBytes);
        }
        try {
            return rhizomesession::run(argc, argv);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "MoonRay XPU2 Rhizome: %s\n", e.what());
            return 1;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "render") return standaloneRender(argc, argv, folder);
    if (argc == 2 && std::string(argv[1]) == "--compile-shaders") return compileShaders(folder);
    if (argc == 2 && std::string(argv[1]) == "--shaders-compiled") return shadersCompiled(folder);
    if (argc == 2 && std::string(argv[1]) == "--list-devices") return listDevices();
    const char* directory = std::getenv("MOONRAY_MODO_SESSION");
    if (!directory) return passThrough(argc, argv);
    memoryCeiling();
    // Textures as decoded may take half of it (texture::textureBudget), 4 GB at least.
    if (ceilingBytes) texture::textureBudget().store(std::max<uint64_t>(4ull << 30, uint64_t(ceilingBytes) / 2));
    texture::watchPressure(ceilingBytes);
    try {
        const int code = session(parse(argc, argv), fs::u8path(directory));
        cpu::finishGeometryCache();  // the tessellations being written to the cache, whole
        return code;
    } catch (const std::bad_alloc&) {
        // Its memory ceiling (memoryCeiling) refused it more: the scene goes to XPU, the machine is left alone.
        fallback("MoonRay XPU2 ran out of the memory it may use (" + memoryText() + ")");
        return 0;
    } catch (const std::exception& e) {
        fallback(e.what());
        return 0;
    }
}
