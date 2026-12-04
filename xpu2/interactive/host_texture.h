// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// Private Windows host-only ImageMap subset. No GPU level-0 copy or hardware filtering.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <OpenImageIO/texture.h>
#include <OpenImageIO/imageio.h>
#include <filesystem>
#include <memory>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cctype>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#include <string>
#include <deque>
#include <thread>
#include <chrono>
#include <cstdio>
#include <psapi.h>
#include <OpenImageIO/imagecache.h>
#include <stdexcept>
#include "surface_core.h"
#include "texture_core.h"
#include "multi_device.h"
#include "remote_files.h"
#include <vector>
// ISPC Texture Compressor's BC6H encoder (xpu2_bc6h.cc), weak: a program built without it just does not compress.
extern "C" {
struct rgba_surface;
struct bc6h_enc_settings;
void CompressBlocksBC6H(const rgba_surface* src,uint8_t* dst,bc6h_enc_settings* settings) __attribute__((weak));
void GetProfile_bc6h_fast(bc6h_enc_settings* settings) __attribute__((weak));
}
namespace xpu2::interactive::texture {
inline void need(bool v,const char* s){if(!v)throw std::runtime_error(s);}
inline std::shared_ptr<OIIO::TextureSystem> system(){
 auto s=OIIO::TextureSystem::create(false);need(bool(s),"OIIO texture system unavailable");
 for(auto n:{"automip","autotile","accept_untiled","accept_unmipped"})need(s->attribute(n,0),"OIIO option");
 need(s->attribute("gray_to_rgb",1)&&s->attribute("max_memory_MB",1024.0f),"OIIO budget option");return s;
}
inline void admittedPath(const std::filesystem::path& path,const std::filesystem::path& root){
 need(path.is_absolute()&&root.is_absolute()&&path.extension()==".tx","Frozen absolute TX required");
 auto rel=std::filesystem::weakly_canonical(path).lexically_relative(std::filesystem::canonical(root));
 need(!rel.empty()&&!rel.is_absolute()&&*rel.begin()!="..","Texture outside frozen asset root");
}
// MOONRAY_MODO_OPAQUE_ALPHA (BasicTexture, UdimTexture): a missing channel is filled with one (opaque), else with
// OpenImageIO's fill, zero. Read once, as MoonRay reads it: on unless the variable is 0 (unset, as the kit's preference).
inline bool modoOpaqueAlpha(){static const bool on=[]{const char* v=std::getenv("MOONRAY_MODO_OPAQUE_ALPHA");return !v||v[0]!='0';}();return on;}
// A texel as MoonRay's TextureSampler looks up four channels (gray_to_rgb): a grey image's channel in red, green and
// blue, a grey and alpha image's (alpha channel 1) grey in all three and its alpha fourth, and any channel the file
// lacks the fill.
inline void texelChannels(const float* d,int n,int alphaChannel,surface::V3& c,float& a){
 const float fill=modoOpaqueAlpha()?1.0f:0.0f;
 if(n==1){c={d[0],d[0],d[0]};a=fill;}
 else if(n==2){if(alphaChannel==1){c={d[0],d[0],d[0]};a=d[1];}else{c={d[0],d[1],fill};a=fill;}}
 else{c={d[0],d[1],d[2]};a=n>3?d[3]:fill;}}
// alpha: the texture's alpha as each texel's three channels (ImageMap's alpha_only; texelChannels' where the file has
// none).
// Whether an 8-bit value can be kept as its byte: OpenImageIO's conversion of each of the 256 to float is the byte times
// 1/255 (tex::texel's decoding), and 0 and 1 (a missing channel's fill) are bytes 0 and 255. Checked once.
inline bool bytesExact(){static const bool exact=[]{unsigned char in[256];float out[256];for(int i=0;i<256;++i)in[i]=(unsigned char)i;
  if(!OIIO::convert_pixel_values(OIIO::TypeDesc::UINT8,in,OIIO::TypeDesc::FLOAT,out,256))return false;
  for(int i=0;i<256;++i)if(out[i]!=float(i)*(1.0f/255.0f))return false;return 255.0f*(1.0f/255.0f)==1.0f;}();return exact;}
// A value as a half float, rounded to the nearest (ties to even), where it is within their range (halfFits).
inline bool halfFits(float v){return surface::finite(v)&&std::fabs(v)<=65504.0f;}
inline uint16_t halfRounded(float v){uint32_t u;std::memcpy(&u,&v,4);const uint16_t sign=uint16_t((u>>16)&0x8000u);u&=0x7FFFFFFFu;
 if(u>=0x38800000u)return uint16_t(sign|((u+0x0FFFu+((u>>13)&1u)-0x38000000u)>>13));
 return uint16_t(sign|unsigned(std::nearbyint(std::fabs(v)*16777216.0f)));}
// Where it is one exactly (a half-float file's values, decoded by OpenImageIO, are).
inline bool halfExactly(float v,uint16_t& h){if(!halfFits(v))return false;h=halfRounded(v);return tex::halfValue(h)==v;}
// One texel as a level of this format holds it (tex::texel decodes it again to the same values), checked so: a value a format
// cannot hold exactly is an error, never a rounding, but for a float file's values in half floats (round).
inline void storeTexel(const surface::V3& c,unsigned format,unsigned char* to,bool round=false){
 if(tex::oneChannel(format))need(c.x==c.y&&c.y==c.z,"Grey texel not grey");
 const float v[3]={c.x,c.y,c.z};const int n=tex::oneChannel(format)?1:3;
 if(format==1||format==5){for(int k=0;k<n;++k){const long b=std::lround(v[k]*255.0f);need(b>=0&&b<=255&&float(b)*(1.0f/255.0f)==v[k],"8-bit texel not its byte");to[k]=(unsigned char)b;}}
 else if(format==3||format==6){for(int k=0;k<n;++k){uint16_t h=0;
   if(round){need(halfFits(v[k]),"Texel past half floats' range");h=halfRounded(v[k]);}else need(halfExactly(v[k],h),"Half-float texel not a half float");
   std::memcpy(to+2*k,&h,2);}}
 else{need(surface::finite(c),"Invalid TX sample");std::memcpy(to,v,size_t(n)*4);}}
// A texel as it reads back from half floats rounded so.
inline surface::V3 halfRoundedTexel(const surface::V3& c){return {tex::halfValue(halfRounded(c.x)),tex::halfValue(halfRounded(c.y)),tex::halfValue(halfRounded(c.z))};}
// The image cache the finest levels' tiles are read through (thread-safe; half a gigabyte of the files' own tiles).
inline std::shared_ptr<OIIO::ImageCache> lazyCache(){static std::shared_ptr<OIIO::ImageCache> c=[]{auto s=OIIO::ImageCache::create(true);
  s->attribute("max_memory_MB",512.0f);return s;}();return c;}
// Whether the finest level is read when first used (XPU2_SESSION_EAGER_TEXTURES=1: every level decoded at once).
inline bool lazyTextures(){static const bool on=[]{const char* v=std::getenv("XPU2_SESSION_EAGER_TEXTURES");return !(v&&v[0]=='1');}();return on;}
// The largest side a texture's level has that is decoded whole and held for the session, on the processor and on the card
// (XPU2_SESSION_RESIDENT_TEXTURE_SIDE, default 128): every larger level, not the finest alone, is read a tile at a time
// as renders sample it (Pyramid::loadTile), and the card loads those tiles on demand (async_gpu.h), so a texture seen
// only from afar or not at all takes next to nothing. A very large value keeps every level but the finest whole, as
// before (65536).
inline unsigned residentSide(){static const unsigned side=[]{const char* v=std::getenv("XPU2_SESSION_RESIDENT_TEXTURE_SIDE");
  return v?unsigned(std::max(0,std::atoi(v))):128u;}();return side;}
// Texture overflow mode: the largest side a texture has for the rest of the session (0: as stored), where a scene's load ran
// out of memory on the machine or the card: finer levels are neither decoded nor sent. The session halves it until the
// scene loads (nextOverflowSide) and says so in the preview.
inline std::atomic<unsigned>& overflowSide(){static std::atomic<unsigned> side{0};return side;}
// The most decoded texture a scene may ask for, one texture's levels and all its textures together: half the session's memory
// ceiling, 4 GB at least (the session sets it, xpu2_session.cc), or 2 GB and 4 GB where no ceiling was set. It was 2 and 4 GB
// on every machine: a tester's 16K float diffuse map (3.2 GB as decoded) on a card of 32 GB and 85 GB of RAM free went to
// texture overflow at 8K and to MoonRay XPU at 16K. Tiles are decoded as they are read and let go under memory pressure;
// what does not fit on the card steps into texture overflow mode there (async_gpu.h).
inline std::atomic<uint64_t>& textureBudget(){static std::atomic<uint64_t> bytes{0};return bytes;}
inline uint64_t fileTextureBudget(){const uint64_t b=textureBudget().load();return b?b:(2ull<<30);}
inline uint64_t sceneTextureBudget(){const uint64_t b=textureBudget().load();return b?b:(4ull<<30);}
inline std::atomic<unsigned>& largestTexture(){static std::atomic<unsigned> side{0};return side;}
constexpr unsigned SmallestOverflowSide=256;
// Its first step, where the encoder is there: every texture as BC6H, a byte a texel, at the size it has: lossy, but the detail stays.
inline std::atomic<bool>& overflowCompress(){static std::atomic<bool> on{false};return on;}
inline bool compressorThere(){return CompressBlocksBC6H&&GetProfile_bc6h_fast;}
// How many texels across each texture its meshes can show on screen, as the kit works it out (texture_density.py, the scene's
// /modo/xpu2/texture_density): texture overflow mode's first step fits each texture to it (overflowFitted), losing nothing
// the frame shows; each halving after compression halves a texture from it, so that every texture keeps its share of
// detail by the size of its meshes on screen. A texture the kit names none for (a light's, the environment's) steps down
// by overflowSide as before. Keyed by the path folded to lower case with backslashes.
inline std::string neededKey(std::string path){for(char& c:path){c=char(std::tolower((unsigned char)c));if(c=='/')c='\\';}return path;}
inline std::mutex& needsLock(){static std::mutex m;return m;}
inline std::unordered_map<std::string,unsigned>& needsTable(){static std::unordered_map<std::string,unsigned> t;return t;}
inline void setNeeds(const std::vector<std::string>& paths,const std::vector<int>& sides){std::lock_guard<std::mutex> l(needsLock());
 needsTable().clear();for(size_t i=0;i<paths.size()&&i<sides.size();++i)if(sides[i]>0)needsTable()[neededKey(paths[i])]=unsigned(sides[i]);}
inline unsigned needed(const std::string& path){std::lock_guard<std::mutex> l(needsLock());
 const auto found=needsTable().find(neededKey(path));return found==needsTable().end()?0u:found->second;}
inline bool anyNeeds(){std::lock_guard<std::mutex> l(needsLock());return !needsTable().empty();}
inline std::atomic<bool>& overflowFitted(){static std::atomic<bool> on{false};return on;}
inline std::atomic<unsigned>& overflowHalvings(){static std::atomic<unsigned> n{0};return n;}
// The largest side a texture keeps in texture overflow mode (0: as stored): fitted to its need, then halved from it with
// each step; one with no need, overflowSide.
inline unsigned sideFor(const std::string& path){
 const unsigned need=overflowFitted().load()?needed(path):0u;
 if(!need)return overflowSide().load();
 unsigned side=need;for(unsigned k=overflowHalvings().load();k&&side>SmallestOverflowSide;--k)side/=2;
 return std::max(side,SmallestOverflowSide);}
inline void resetOverflow(){overflowSide().store(0);overflowCompress().store(false);overflowFitted().store(false);overflowHalvings().store(0);}
inline bool nextOverflowSide(){
 // First each texture fitted to what its meshes show, then compression, then halving: what is not seen goes first.
 if(!overflowFitted().load()&&anyNeeds()){overflowFitted().store(true);return true;}
 if(!overflowCompress().load()&&compressorThere()&&largestTexture().load()){overflowCompress().store(true);return true;}
 const unsigned now=overflowSide().load(),from=now?now:largestTexture().load();
 bool fitted=false;
 if(overflowFitted().load()){std::lock_guard<std::mutex> l(needsLock());unsigned k=overflowHalvings().load();
  for(const auto& entry:needsTable())if((entry.second>>k)>SmallestOverflowSide){fitted=true;break;}}
 if(from<=SmallestOverflowSide&&!fitted)return false;
 if(from>SmallestOverflowSide){unsigned next=SmallestOverflowSide;while(next*2<from)next*=2;overflowSide().store(next);}
 if(fitted)overflowHalvings().fetch_add(1);
 return true;}
inline bool canOverflow(){const unsigned now=overflowSide().load();
 return (!overflowFitted().load()&&anyNeeds())||(!overflowCompress().load()&&compressorThere()&&largestTexture().load())||
        (now?now:largestTexture().load())>SmallestOverflowSide;}
inline std::string overflowWords(){const unsigned side=overflowSide().load();std::string words;
 if(overflowFitted().load())words="fitted to their meshes on screen";
 if(overflowCompress().load())words+=(words.empty()?"":", ")+std::string("compressed");
 if(const unsigned k=overflowHalvings().load())words+=(words.empty()?"":", ")+std::string("then halved ")+std::to_string(k)+(k==1?" time":" times");
 if(side)words+=(words.empty()?"limited to ":" and the others limited to ")+std::to_string(side)+" pixels a side";
 return words;}
// A tile's texels (tw x th, any size up to a tile) as BC6H blocks, padded to a whole tile by its edge. Unsigned: negative values come
// out as 0 (a map with them stays as it is: Pyramid::compressed).
inline void encodeTile(const surface::V3* rgb,unsigned tw,unsigned th,unsigned char* out){
 struct Surface{uint8_t* ptr;uint32_t width,height,stride;};
 struct Settings{bool slow_mode,fast_mode;int refineIterations_1p,refineIterations_2p,fastSkipTreshold;};
 auto half=[](float f)->uint16_t{if(!(f>0))return 0;uint32_t u;std::memcpy(&u,&f,4);const int e=int((u>>23)&255)-112;const uint32_t m=(u>>13)&1023;
  if(e>=31)return 0x7BFF;if(e<=0)return uint16_t(f*16777216.0f);return uint16_t((uint32_t(e)<<10)|m);};
 uint16_t texels[tex::Tile*tex::Tile*4];
 for(unsigned y=0;y<tex::Tile;++y)for(unsigned x=0;x<tex::Tile;++x){const surface::V3& c=rgb[size_t(std::min(y,th-1))*tw+std::min(x,tw-1)];
  uint16_t* to=&texels[(y*tex::Tile+x)*4];to[0]=half(c.x);to[1]=half(c.y);to[2]=half(c.z);to[3]=half(1.0f);}
 Settings settings;GetProfile_bc6h_fast(reinterpret_cast<bc6h_enc_settings*>(&settings));
 Surface surface{reinterpret_cast<uint8_t*>(texels),tex::Tile,tex::Tile,tex::Tile*8};
 CompressBlocksBC6H(reinterpret_cast<const rgba_surface*>(&surface),out,reinterpret_cast<bc6h_enc_settings*>(&settings));
}
// A decoded tile's block, in the heap of the node that decoded it (multi_device.h): each node's tiles in its own memory,
// read there by its workers without crossing to the other socket. With one node, the process's heap, as before.
struct NodeFree {HANDLE heap=nullptr;void operator()(unsigned char* p)const{if(p)HeapFree(heap,0,p);}};
using Block=std::unique_ptr<unsigned char[],NodeFree>;
constexpr unsigned MaxNodes=64;
inline HANDLE nodeHeap(unsigned node){
 if(!multi::numa()||node>=MaxNodes)return GetProcessHeap();
 static std::atomic<HANDLE> heaps[MaxNodes]{};
 HANDLE h=heaps[node].load(std::memory_order_acquire);if(h)return h;
 HANDLE made=HeapCreate(0,0,0);if(!made)return GetProcessHeap();
 HANDLE none=nullptr;if(!heaps[node].compare_exchange_strong(none,made)){HeapDestroy(made);return none;}
 return made;}
inline Block nodeBlock(size_t size,unsigned node){HANDLE h=nodeHeap(node);auto* p=static_cast<unsigned char*>(HeapAlloc(h,0,size));if(!p)throw std::bad_alloc();return Block(p,NodeFree{h});}
// The decoded tiles each node holds, in bytes.
inline std::atomic<size_t>& nodeTileBytes(unsigned node){static std::atomic<size_t> held[MaxNodes]{};return held[std::min(node,MaxNodes-1)];}
// Set by the pressure watch where tiles were let go, all of them, and memory did not come back (RAM still short).
inline std::atomic<bool>& pressureShort(){static std::atomic<bool> s{false};return s;}
struct Pyramid;
// Every texture whose tiles can be let go; a list never freed, as the pressure watch outlives what ends at exit.
inline std::mutex& spillLock(){static auto* m=new std::mutex;return *m;}
inline std::vector<Pyramid*>& spillList(){static auto* l=new std::vector<Pyramid*>;return *l;}
struct Pyramid {
 tex::Image image;
 // Its tiles, each in the pyramid's format (tex::Mip::format): an 8-bit file's in bytes, a half-float file's in half floats, a
 // grey one's in one channel (format below); XPU2_SESSION_FLOAT_TEXTURES=1 keeps every file in three floats.
 std::vector<std::vector<unsigned char>> byteTiles;unsigned format=0;
 std::vector<std::vector<const surface::V3*>> pages;std::atomic<uint64_t> bytes{0};
 // Levels on demand (lazyTextures): the finest, and each larger than residentSide(), their tiles decoded when first read
 // (loadTile), each into a block of its own. Each such level's loader names its pyramid and its level, whatever view
 // (realtime's starts further down) a reader reaches it through.
 struct LevelLoader {Pyramid* pyramid=nullptr;unsigned level=0;};LevelLoader loaders[tex::MaxLevels];
 std::string file;int channels=0,alphaChannel=-1,fileBase=0;bool alphaOnly=false;std::mutex lazyLock;
 // Each level on demand's tiles as the file stores them (a .tx's 64 x 64): a read decodes the file's tiles that hold the
 // one asked for, and keeps every tile of ours in them (region). One at a time, each file tile was decoded again for each
 // of our four in it, through an OpenImageIO cache too small to keep it in between: Sponza (2026-11-18) read 19 GB from
 // its 8.8 GB of files, a few thousand tiles a second, while the card waited for 1.65 million of them.
 unsigned fileTileWidth[tex::MaxLevels]{},fileTileHeight[tex::MaxLevels]{};
 // The regions being read now (regionKey), and the wait of whoever asks for a tile in one meanwhile, so that each is
 // decoded once; and the regions read so far.
 std::vector<uint64_t> reading;std::condition_variable regionRead;std::atomic<unsigned> regionsRead{0};
 // Loaded tiles, oldest first: under memory pressure the oldest are let go (letGo), and read again if asked for again.
 struct LazyTile {Block block;unsigned level,tile;size_t size;unsigned node;};
 std::deque<LazyTile> lazyTiles;size_t lazyBytes=0;std::atomic<unsigned> lazyLoaded{0},lazyFlat{0},lazyWide{0};
 // One texel of the file as kept: channels mapped, alpha as colour.
 surface::V3 kept(const float* d)const{surface::V3 c;float a;texelChannels(d,channels,alphaChannel,c,a);if(alphaOnly)c={a,a,a};return c;}
 // The tiles of ours [x0, x1) x [y0, y1) a read of tile (tx, ty) of a level on demand decodes: those inside the file's own
 // tiles that hold it (four of ours in a .tx's 64 x 64), at most four a side. The same for every tile in it.
 void region(unsigned level,unsigned tx,unsigned ty,unsigned& x0,unsigned& x1,unsigned& y0,unsigned& y1)const{
  const tex::Mip& m=image.levels[level];
  auto span=[](unsigned t,unsigned size,unsigned file,unsigned& a,unsigned& b){
   const unsigned count=(size+tex::Tile-1)/tex::Tile,f=std::max(file,1u),from=t*tex::Tile,to=std::min(size,from+tex::Tile);
   const unsigned fileFrom=from/f*f,fileTo=std::min(size,(to+f-1)/f*f);
   a=(fileFrom+tex::Tile-1)/tex::Tile;b=fileTo==size?count:fileTo/tex::Tile;
   if(b-a>4){a+=(t-a)/4*4;b=std::min(b,a+4);}};
  span(tx,m.width,fileTileWidth[level],x0,x1);span(ty,m.height,fileTileHeight[level],y0,y1);}
 // A region's name among a pyramid's: its level and first tile.
 uint64_t regionKey(unsigned level,unsigned tile)const{const unsigned nx=(image.levels[level].width+tex::Tile-1)/tex::Tile;
  unsigned x0,x1,y0,y1;region(level,tile%nx,tile/nx,x0,x1,y0,y1);return (uint64_t(level)<<40)|(uint64_t(y0)*nx+x0);}
 // The region of a tile a loader's level reads with it (the GPU lane reads each region of a commit's tiles once).
 static uint64_t regionOf(const void* loader,unsigned tile){const auto* at=static_cast<const LevelLoader*>(loader);return at->pyramid->regionKey(at->level,tile);}
 // The pyramid a loader's level is of (its file).
 static const void* of(const void* loader){return static_cast<const LevelLoader*>(loader)->pyramid;}
 // A tile of a level on demand decoded now (tex::Mip::load), with the others of its region: the same values the whole level
 // gave, through OIIO's conversion. self is the level's loader; the level passed is the reader's, which may count from
 // another view, and is not used.
 static void loadTile(const void* self,unsigned,unsigned tile){const auto* at=static_cast<const LevelLoader*>(self);
  Pyramid* p=at->pyramid;const unsigned level=at->level;
  auto& page=p->pages[level][tile];if(page)return;
  // XPU2_SESSION_FAIL_TILE=N: the Nth tile read fails, to test what follows one.
  static std::atomic<long long> untilFailure{[]{const char* v=std::getenv("XPU2_SESSION_FAIL_TILE");return v?std::atoll(v):0ll;}()};
  if(untilFailure.load(std::memory_order_relaxed)>0&&untilFailure.fetch_sub(1)==1)throw std::runtime_error("Texture tile read: "+p->file+", tile "+std::to_string(tile)+": failed for a test (XPU2_SESSION_FAIL_TILE)");
  const tex::Mip& m=p->image.levels[level];const unsigned nx=(m.width+tex::Tile-1)/tex::Tile;
  unsigned x0,x1,y0,y1;p->region(level,tile%nx,tile/nx,x0,x1,y0,y1);
  // One reader a region: whoever asks for a tile in it meanwhile waits for that read (its tile is there after), and reads
  // it again only where it is not (let go since, or the read failed). Regions of a texture decode side by side.
  const uint64_t key=(uint64_t(level)<<40)|(uint64_t(y0)*nx+x0);
  {std::unique_lock<std::mutex> g(p->lazyLock);
   for(;;){if(page)return;if(std::find(p->reading.begin(),p->reading.end(),key)==p->reading.end())break;p->regionRead.wait(g);}
   p->reading.push_back(key);}
  struct Leave{Pyramid* p;uint64_t key;
   ~Leave(){{std::lock_guard<std::mutex> g(p->lazyLock);p->reading.erase(std::find(p->reading.begin(),p->reading.end(),key));}p->regionRead.notify_all();}} leave{p,key};
  const unsigned px0=x0*tex::Tile,px1=std::min(m.width,x1*tex::Tile),py0=y0*tex::Tile,py1=std::min(m.height,y1*tex::Tile),rw=px1-px0;
  thread_local std::vector<float> decoded;thread_local std::vector<surface::V3> held;
  decoded.resize(size_t(rw)*(py1-py0)*p->channels);
  if(!lazyCache()->get_pixels(OIIO::ustring(p->file),0,int(level)+p->fileBase,int(px0),int(px1),int(py0),int(py1),0,1,OIIO::TypeDesc::FLOAT,decoded.data()))
   throw std::runtime_error("Texture tile read: "+p->file+", tile "+std::to_string(tile)+": "+lazyCache()->geterror());
  p->regionsRead++;
  struct Made {Block block;unsigned tile;size_t size;bool flat,wide;};std::vector<Made> made;
  const unsigned node=multi::currentNode();
  for(unsigned uy=y0;uy<y1;++uy)for(unsigned ux=x0;ux<x1;++ux){const unsigned id=uy*nx+ux;if(p->pages[level][id])continue;
   const unsigned tw=std::min(tex::Tile,m.width-ux*tex::Tile),th=std::min(tex::Tile,m.height-uy*tex::Tile);
   held.resize(size_t(tw)*th);bool flat=true,fits=true;
   for(unsigned j=0;j<th;++j)for(unsigned i=0;i<tw;++i){const size_t k=size_t(j)*tw+i;
    held[k]=p->kept(&decoded[(size_t(uy*tex::Tile+j-py0)*rw+(ux*tex::Tile+i-px0))*p->channels]);const surface::V3& c=held[k];
    flat=flat&&c.x==held[0].x&&c.y==held[0].y&&c.z==held[0].z;if(p->rounds)fits=fits&&halfFits(c.x)&&halfFits(c.y)&&halfFits(c.z);}
   // A tile with a value past half floats' range held in floats (tex::widePage), the level's other tiles in half floats.
   const bool wide=p->rounds&&!fits;const unsigned format=wide?tex::wideFormat(p->format):p->format;
   // A flat tile, all its texels one value (a mask's black, a normal map's untouched blue): that value alone, its page marked so
   // (tex::flatPage), on the card too. Its value is the one its texels would read: checked to be one its format holds, or rounded
   // as they would be.
   surface::V3 value=held[0];
   if(flat&&!p->compressed){unsigned char check[12];storeTexel(value,format,check,p->rounds);if(p->rounds&&!wide)value=halfRoundedTexel(value);}
   const size_t size=flat?sizeof(surface::V3):p->compressed?size_t(tex::tileBytes(2,0)):size_t(tw)*th*tex::texelBytes(format);
   Block block=nodeBlock(size,node);
   if(flat)std::memcpy(block.get(),&value,sizeof(surface::V3));
   else if(p->compressed)encodeTile(held.data(),tw,th,block.get());
   else for(size_t k=0;k<held.size();++k)storeTexel(held[k],format,block.get()+k*tex::texelBytes(format),p->rounds);
   made.push_back({std::move(block),id,size,flat,wide});}
  std::lock_guard<std::mutex> g(p->lazyLock);
  for(auto& t:made){auto& to=p->pages[level][t.tile];if(to)continue;
   std::atomic_thread_fence(std::memory_order_release);
   to=reinterpret_cast<const surface::V3*>(reinterpret_cast<uintptr_t>(t.block.get())|(t.flat?1u:t.wide?2u:0u));
   p->lazyTiles.push_back({std::move(t.block),level,t.tile,t.size,node});nodeTileBytes(node)+=t.size;p->lazyBytes+=t.size;p->bytes+=t.size;p->lazyLoaded++;
   if(t.flat)p->lazyFlat++;else if(t.wide)p->lazyWide++;}}
 // The decoded tiles it holds, in bytes: all, or those on one node.
 size_t lazyHeld(int node=-1){std::lock_guard<std::mutex> g(lazyLock);if(node<0)return lazyBytes;size_t n=0;for(const auto& t:lazyTiles)if(int(t.node)==node)n+=t.size;return n;}
 // The oldest tiles (of one node, or of any), up to want bytes: their pages cleared, their blocks handed over to free once
 // no reader has them.
 size_t letGo(size_t want,std::vector<Block>& out,int node=-1){
  std::lock_guard<std::mutex> g(lazyLock);size_t freed=0;
  for(auto it=lazyTiles.begin();freed<want&&it!=lazyTiles.end();){if(node>=0&&int(it->node)!=node){++it;continue;}auto& t=*it;
   if(tex::flatPage(pages[t.level][t.tile]))lazyFlat--;else if(tex::widePage(pages[t.level][t.tile]))lazyWide--;pages[t.level][t.tile]=nullptr;freed+=t.size;
   nodeTileBytes(t.node)-=t.size;out.push_back(std::move(t.block));it=lazyTiles.erase(it);lazyLoaded--;}
  lazyBytes-=freed;bytes-=freed;return freed;}
 // The oldest tiles of node from, up to want bytes, copied into node to's memory (the calling thread on to: multi::OnNode),
 // their pages pointed at the copies and the old blocks handed over to free once no reader has them. A reader holding a
 // page reads the same texels in either.
 size_t moveTo(unsigned from,unsigned to,size_t want,std::vector<Block>& out){
  std::lock_guard<std::mutex> g(lazyLock);size_t moved=0;
  for(auto& t:lazyTiles){if(moved>=want)break;if(t.node!=from)continue;
   auto& page=pages[t.level][t.tile];const uintptr_t tag=reinterpret_cast<uintptr_t>(page)&3u;
   Block copy=nodeBlock(t.size,to);std::memcpy(copy.get(),t.block.get(),t.size);
   std::atomic_thread_fence(std::memory_order_release);
   page=reinterpret_cast<const surface::V3*>(reinterpret_cast<uintptr_t>(copy.get())|tag);
   out.push_back(std::move(t.block));t.block=std::move(copy);nodeTileBytes(from)-=t.size;nodeTileBytes(to)+=t.size;t.node=to;moved+=t.size;}
  return moved;}
 ~Pyramid();
 // Texture overflow mode: this pyramid's levels as BC6H (tex::Mip format 2). Not a map with negative values, BC6H's unsigned.
 bool compressed=false;
 // What the file holds (reportTextures): 0 8-bit, 1 half, 2 float, 3 another; and, read once from a decoded level, whether its
 // three channels are one and how much of it is flat.
 unsigned sourceFormat=3;mutable bool scanned=false,grey=false;mutable double flatShare=0;
 // A float file held in half floats, each value rounded to the nearest: a relative error of at most 1/2048, a twentieth of an
 // 8-bit image's step; tiles or coarser levels with a value past their range stay in floats. XPU2_SESSION_FLOAT_TEXTURES=1
 // keeps every file in floats, as MoonRay reads them.
 bool rounds=false;
 Pyramid(const Pyramid&)=delete;
 explicit Pyramid(const std::string& name,bool alpha=false):file(name),alphaOnly(alpha){
  // A file from elsewhere (remote_files.h: a Rhizome node's texture from the swarm's memory) read through its source.
  std::unique_ptr<remote::Proxy> proxy;auto in=remote::open(name,proxy);need(bool(in),"Pyramid read");pages.reserve(tex::MaxLevels);
  // Whether it is to be compressed, by a small level's values.
  if(overflowCompress().load()&&compressorThere()){compressed=true;
   for(int l=0;in->seek_subimage(0,l);++l){const auto small=in->spec();if(std::max(small.width,small.height)>64)continue;
    std::vector<float> values(size_t(small.width)*small.height*small.nchannels);
    if(in->read_image(0,l,0,small.nchannels,OIIO::TypeDesc::FLOAT,values.data()))for(float v:values)if(v<0){compressed=false;break;}
    break;}
   need(in->seek_subimage(0,0),"Pyramid read");}
  for(unsigned level=0;level<tex::MaxLevels&&in->seek_subimage(0,level);++level){auto spec=in->spec();need(spec.get_int_attribute("sampleborder",0)==0&&spec.get_int_attribute("oiio:sampleborder",0)==0,"Border-sampled TX unsupported");
   unsigned w=spec.width,h=spec.height,nx=(w+tex::Tile-1)/tex::Tile,ny=(h+tex::Tile-1)/tex::Tile;
   // Texture overflow mode: the levels over its side left out, the first one under it this pyramid's finest.
   if(const unsigned side=sideFor(file);side&&std::max(w,h)>side&&!image.count){fileBase=int(level)+1;continue;}
   static const bool floats=[]{const char* v=std::getenv("XPU2_SESSION_FLOAT_TEXTURES");return v&&v[0]=='1';}();
   channels=spec.nchannels;alphaChannel=spec.alpha_channel;
   sourceFormat=spec.format==OIIO::TypeDesc::UINT8?0u:spec.format==OIIO::TypeDesc::HALF?1u:spec.format==OIIO::TypeDesc::FLOAT?2u:3u;
   // Held as the file holds it: bytes, half floats or floats, one channel where it is grey (texelChannels gives grey to all three:
   // one channel, grey and alpha, or the alpha alone), each read back as the same value (storeTexel's check).
   const bool grey=channels==1||(channels==2&&alphaChannel==1)||alpha;
   format=floats?0u:compressed?2u:sourceFormat==0&&bytesExact()?(grey?5u:1u):sourceFormat==1||sourceFormat==2?(grey?6u:3u):grey?4u:0u;
   rounds=sourceFormat==2&&(format==3||format==6);
   if(lazyTextures()&&spec.tile_width>0&&(!image.count||std::max(w,h)>residentSide())){
    // A level read when first used (loadTile): its pages empty for now.
    if(!image.count)remote::addToCache(*lazyCache(),name);
    pages.emplace_back(size_t(nx)*ny,nullptr);loaders[image.count]={this,image.count};
    fileTileWidth[image.count]=unsigned(spec.tile_width);fileTileHeight[image.count]=unsigned(std::max(spec.tile_height,1));
    image.levels[image.count]={w,h,pages.back().data(),0,format,&Pyramid::loadTile,&loaders[image.count]};++image.count;continue;}
   std::vector<float> decoded(size_t(w)*h*spec.nchannels);
   need(in->read_image(0,int(level),0,spec.nchannels,OIIO::TypeDesc::FLOAT,decoded.data()),"Stored mip decode");pages.emplace_back(nx*ny,nullptr);auto& page=pages.back();
   if(compressed){
    // Its tiles side by side: a level of some thousands of tiles, as the scene is made ready.
    const size_t base=byteTiles.size();byteTiles.resize(base+size_t(nx)*ny);for(size_t k=base;k<byteTiles.size();++k)byteTiles[k].resize(tex::tileBytes(2,0));
    std::atomic<unsigned> next{0};const int nc=spec.nchannels,ac=spec.alpha_channel;const bool onlyAlpha=alpha;
    std::mutex failing;std::exception_ptr failed;
    auto work=[&]{try{std::vector<surface::V3> held;for(unsigned i;(i=next++)<nx*ny;){const unsigned x=i%nx,y=i/nx,tw=std::min(tex::Tile,w-x*tex::Tile),th=std::min(tex::Tile,h-y*tex::Tile);
      held.resize(size_t(tw)*th);
      for(unsigned j=0;j<th;++j)for(unsigned q=0;q<tw;++q){size_t idx=(size_t(y*tex::Tile+j)*w+x*tex::Tile+q)*nc;surface::V3 c;float a;texelChannels(&decoded[idx],nc,ac,c,a);if(onlyAlpha)c={a,a,a};held[size_t(j)*tw+q]=c;}
      encodeTile(held.data(),tw,th,byteTiles[base+i].data());}}
     catch(...){std::lock_guard<std::mutex> lock(failing);if(!failed)failed=std::current_exception();next=nx*ny;}};
    const unsigned threads=std::max(1u,std::thread::hardware_concurrency()/2);std::vector<std::thread> pool;
    try{if(size_t(nx)*ny>64)for(unsigned k=1;k<threads;++k)pool.emplace_back(work);}catch(const std::system_error&){}
    work();for(auto& t:pool)t.join();if(failed)std::rethrow_exception(failed);
    for(unsigned i=0;i<nx*ny;++i){page[i]=reinterpret_cast<const surface::V3*>(byteTiles[base+i].data());bytes+=byteTiles[base+i].size();}
    image.levels[image.count]={w,h,page.data(),0,2u};++image.count;continue;}
   // A coarser level of a float file with a value past half floats' range stays in floats.
   bool fits=true;if(rounds)for(float v:decoded)if(!halfFits(v)){fits=false;break;}
   const unsigned levelFormat=fits?format:tex::wideFormat(format),size=tex::texelBytes(levelFormat);
   for(unsigned y=0;y<ny;++y)for(unsigned x=0;x<nx;++x){unsigned tw=std::min(tex::Tile,w-x*tex::Tile),th=std::min(tex::Tile,h-y*tex::Tile);
    // Each texel in the pyramid's format (an 8-bit file's values are its bytes times 1/255, its fill 0 or 1). Negative values are
    // kept, as MoonRay's texture sampler keeps them (a signed displacement or vector map).
    byteTiles.emplace_back(size_t(tw)*th*size);auto& tile=byteTiles.back();
    for(unsigned j=0;j<th;++j)for(unsigned i=0;i<tw;++i){size_t idx=(size_t(y*tex::Tile+j)*w+x*tex::Tile+i)*spec.nchannels;
     storeTexel(kept(&decoded[idx]),levelFormat,&tile[size_t(j*tw+i)*size],rounds);}
    page[y*nx+x]=reinterpret_cast<const surface::V3*>(tile.data());bytes+=tile.size();
   }image.levels[image.count]={w,h,page.data(),0,levelFormat};++image.count;
  }need(image.count&&image.levels[image.count-1].width==1&&image.levels[image.count-1].height==1,"Software mip level bound");
  // Realtime's view: the pyramid from its first level no wider or taller than realtimeSide() on.
  const unsigned side=realtimeSide();
  while(side&&realtimeFrom+1<image.count&&std::max(image.levels[realtimeFrom].width,image.levels[realtimeFrom].height)>side)++realtimeFrom;
  realtimeImage.count=image.count-realtimeFrom;
  for(unsigned k=0;k<realtimeImage.count;++k)realtimeImage.levels[k]=image.levels[realtimeFrom+k];
  std::lock_guard<std::mutex> listed(spillLock());spillList().push_back(this);
 }
 // The largest side a texture has in realtime's frames (XPU2_SESSION_RT_TEXTURE_SIDE, default 1024, was 1280; 0: as rendered).
 // Perceptually enough at realtime's sizes, and its finer levels are then never decoded nor sent to the card. Without it
 // (0), realtime reads every level on demand, close-up normal and bump detail included, at a cost on the first frame
 // (Grass, 2026-11-14: done 42.2 -> 58.1 s, 768 MB more of the card).
 static unsigned realtimeSide(){static const unsigned side=[]{const char* v=std::getenv("XPU2_SESSION_RT_TEXTURE_SIDE");
   return v?unsigned(std::max(0,std::atoi(v))):1024u;}();return side;}
 tex::Image realtimeImage;unsigned realtimeFrom=0;
 // The pyramid a plan reads: realtime's from its first level of realtimeSide() or less, else the whole.
 const tex::Image& view(bool realtime)const{return realtime&&realtimeFrom?realtimeImage:image;}
};
inline Pyramid::~Pyramid(){std::lock_guard<std::mutex> listed(spillLock());auto& l=spillList();l.erase(std::remove(l.begin(),l.end(),this),l.end());}
// The decoded tiles held now, in bytes.
inline size_t tilesHeld(){std::lock_guard<std::mutex> listed(spillLock());size_t n=0;for(auto* p:spillList())n+=p->lazyHeld();return n;}
// Lets go of up to want bytes of decoded tiles, each texture's oldest, in proportion to what it holds, and returns what
// went. A tile asked for again is decoded again from its file (the disk is its record; the card's copy, where it has
// one, stays). Freed once every reader that may have seen one has left it (tex::spill).
// Blocks freed once every reader that may have seen one has left it (tex::spill).
inline void bury(std::vector<Block>& grave){
 if(grave.empty())return;
 std::atomic_thread_fence(std::memory_order_seq_cst);
 const unsigned long long stamp=tex::spill::epoch.fetch_add(1,std::memory_order_seq_cst);
 for(auto& r:tex::spill::readers){for(;;std::this_thread::yield()){const auto in=r.in.load(std::memory_order_seq_cst);if(!in||in>stamp)break;}}
 grave.clear();
}
inline size_t relieve(size_t want,int node=-1){
 std::vector<Block> grave;size_t freed=0;
 {std::lock_guard<std::mutex> listed(spillLock());size_t held=0;for(auto* p:spillList())held+=p->lazyHeld(node);if(!held)return 0;
  for(auto* p:spillList()){const size_t mine=p->lazyHeld(node);if(mine)freed+=p->letGo(size_t(double(want)*double(mine)/double(held))+1,grave,node);}}
 if(grave.empty())return 0;
 bury(grave);HeapCompact(node<0?GetProcessHeap():nodeHeap(unsigned(node)),0);return freed;
}
// NUMA (multi_device.h): a node short of memory first moves its oldest tiles to the node with the most room, read from
// there across the sockets, far quicker than decoding them again from their files; only what no node has room for is
// let go. A node's reserve is a tenth of its share of the machine's RAM, 1 GB at least; XPU2_SIMULATE_NODE_MB=a,b,...
// holds each node's tiles to that many MB instead (0: no limit).
inline size_t migrate(unsigned from,unsigned to,size_t want){
 std::vector<Block> grave;size_t moved=0;
 {multi::OnNode there(int(to));
  std::lock_guard<std::mutex> listed(spillLock());size_t held=0;for(auto* p:spillList())held+=p->lazyHeld(int(from));if(!held)return 0;
  for(auto* p:spillList()){const size_t mine=p->lazyHeld(int(from));if(mine)moved+=p->moveTo(from,to,size_t(double(want)*double(mine)/double(held))+1,grave);}}
 bury(grave);if(moved)HeapCompact(nodeHeap(from),0);return moved;
}
inline size_t nodeCap(unsigned node){return size_t(multi::simulatedEntry("XPU2_SIMULATE_NODE_MB",node))<<20;}
inline size_t nodeReserve(){MEMORYSTATUSEX s{};s.dwLength=sizeof s;GlobalMemoryStatusEx(&s);
 return std::max<size_t>(size_t(s.ullTotalPhys/std::max<size_t>(1,multi::nodes().size())/10),1ull<<30);}
// What a node asks to be let go of or moved now, in bytes.
inline size_t nodePressure(unsigned node){
 if(std::getenv("XPU2_SIMULATE_NODE_MB")){const size_t cap=nodeCap(node),held=nodeTileBytes(node).load();return cap&&held>cap?held-cap:0;}
 ULONGLONG free=0;if(!GetNumaAvailableMemoryNodeEx(USHORT(node),&free))return 0;
 const size_t reserve=nodeReserve();return free<reserve?reserve-size_t(free):0;}
// The room a node has for tiles from another, in bytes: what it has past twice its reserve.
inline size_t nodeRoom(unsigned node){
 if(std::getenv("XPU2_SIMULATE_NODE_MB")){const size_t cap=nodeCap(node),held=nodeTileBytes(node).load();return !cap?(size_t(1)<<40):held<cap?cap-held:0;}
 ULONGLONG free=0;if(!GetNumaAvailableMemoryNodeEx(USHORT(node),&free))return 0;
 const size_t keep=2*nodeReserve();return free>keep?size_t(free)-keep:0;}
// Each node short of memory: its tiles moved to the node with the most room, the rest let go. What was moved and let go.
inline void relieveNodes(size_t& moved,size_t& freed,unsigned& lastTo){
 if(!multi::numa())return;
 for(unsigned node:multi::nodes()){size_t want=nodePressure(node);if(!want)continue;
  unsigned to=node;size_t room=0;for(unsigned other:multi::nodes())if(other!=node){const size_t r=nodeRoom(other);if(r>room){room=r;to=other;}}
  if(room){const size_t m=migrate(node,to,std::min(want,room));moved+=m;want-=std::min(want,m);lastTo=to;}
  if(want)freed+=relieve(want,int(node));}
}
// What memory pressure asks to be let go now, in bytes: the machine's free RAM below its reserve (a tenth of it, 2 GB at
// least), or the session's committed memory past 92% of its ceiling (ceiling 0: none; commit is not RAM: the graphics driver
// commits 8 to 11 GB as it launches, and at 85% that alone let every tile go through a car's render); XPU2_SESSION_SPILL_MB
// holds the tiles to that many MB whatever the machine has.
inline size_t pressure(size_t ceiling){
 if(const char* v=std::getenv("XPU2_SESSION_SPILL_MB")){const size_t cap=size_t(std::max(0,std::atoi(v)))<<20,held=tilesHeld();return held>cap?held-cap:0;}
 size_t want=0;MEMORYSTATUSEX status{};status.dwLength=sizeof status;
 if(GlobalMemoryStatusEx(&status)){const size_t reserve=std::max<size_t>(size_t(status.ullTotalPhys/10),2ull<<30);
  if(status.ullAvailPhys<reserve)want=reserve-size_t(status.ullAvailPhys);}
 PROCESS_MEMORY_COUNTERS_EX c{};c.cb=sizeof c;
 if(ceiling&&K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c),sizeof c)&&c.PrivateUsage>ceiling/100*92)
  want=std::max(want,size_t(c.PrivateUsage)-ceiling/100*88);
 return want;
}
// Watches for memory pressure for the rest of the process, four times a second, and says when it lets tiles go. A session
// past its ceiling used to go back to MoonRay XPU, and a machine out of RAM stalled, with tiles on hand it could read again.
inline void watchPressure(size_t ceiling){
 std::thread([ceiling]{
  auto said=std::chrono::steady_clock::now()-std::chrono::seconds(60),next=said;size_t since=0;
  // The tiles kept whatever the pressure, the render's working set: below it they would only be read again, and again. Letting go
  // that helped nothing is not repeated at once: the wait doubles, from 2 s to a minute, until the pressure has passed. And tiles
  // that could not make much of what is asked for are left alone. Past that the texture overflow mode is what can help.
  const size_t floor=std::getenv("XPU2_SESSION_SPILL_MB")?0:(1ull<<30);int wait=2;
  size_t nodeMoved=0,nodeFreed=0;unsigned nodeTo=0;auto nodeSaid=said;
  for(;;std::this_thread::sleep_for(std::chrono::milliseconds(250))){
   relieveNodes(nodeMoved,nodeFreed,nodeTo);
   if((nodeMoved||nodeFreed)&&std::chrono::steady_clock::now()-nodeSaid>std::chrono::seconds(5)){
    std::printf("MoonRay XPU2: NUMA node short of memory: %zu MB of decoded texture tiles moved to node %u, %zu MB let go\n",nodeMoved>>20,nodeTo,nodeFreed>>20);
    std::fflush(stdout);nodeSaid=std::chrono::steady_clock::now();nodeMoved=nodeFreed=0;}
   const size_t want=pressure(ceiling);if(!want){wait=2;continue;}
   const auto now=std::chrono::steady_clock::now();
   if(floor&&now<next)continue;
   const size_t held=tilesHeld(),spare=held>floor?held-floor:0;
   // At its floor, or with too little to matter, RAM short all the same.
   if(!spare||(floor&&spare<want/4)){pressureShort().store(true);next=now+std::chrono::seconds(wait);wait=std::min(60,wait*2);continue;}
   const size_t freed=relieve(std::min(want,spare));since+=freed;
   next=now+std::chrono::seconds(wait);wait=std::min(60,wait*2);
   if(since&&now-said>std::chrono::seconds(5)){
    MEMORYSTATUSEX status{};status.dwLength=sizeof status;GlobalMemoryStatusEx(&status);PROCESS_MEMORY_COUNTERS_EX c{};c.cb=sizeof c;K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c),sizeof c);
    std::printf("MoonRay XPU2: memory pressure (%.1f GB of RAM free, %.1f GB committed of a %.1f GB ceiling): %zu MB of decoded texture tiles let go, %zu MB kept\n",double(status.ullAvailPhys)/(1ull<<30),double(c.PrivateUsage)/(1ull<<30),double(ceiling)/(1ull<<30),since>>20,tilesHeld()>>20);std::fflush(stdout);said=now;since=0;}
  }}).detach();
}
struct File {
 std::shared_ptr<OIIO::TextureSystem> system;OIIO::ustring name;HANDLE lock=INVALID_HANDLE_VALUE;bool eightBit=false;unsigned levels=0;uint64_t decodedBytes=0;std::shared_ptr<const Pyramid> pyramid;
 bool alpha=false;  // its alpha as its colour (ImageMap's alpha_only), a texture of its own beside the file's colour
 File(const std::filesystem::path& path,const std::filesystem::path& root,std::shared_ptr<OIIO::TextureSystem> s,bool alphaOnly=false):system(std::move(s)),name(path.string()),alpha(alphaOnly){
  admittedPath(path,root);
  // A file from elsewhere (remote_files.h) is its source's, which does not change: no lease, its size the source's.
  const auto source=remote::find(path.string());
  // Retain a read lease: no writer or delete can change the file under OIIO's cache.
  if(!source){lock=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
   need(lock!=INVALID_HANDLE_VALUE,"Cannot lease immutable texture");}
  // Any size of file: it is read a tile at a time as the render reads it (a file of more than 1 GB was refused, and the
  // whole scene went to MoonRay XPU: a 16K float .tx is 2.2 GB).
  try{LARGE_INTEGER bytes{};if(source)bytes.QuadPart=(long long)source->size();
   need((source||GetFileSizeEx(lock,&bytes))&&bytes.QuadPart>0,"Texture file unreadable");
   std::unique_ptr<remote::Proxy> proxy;auto in=remote::open(path.string(),proxy);need(bool(in),"TX open failed");
   int w=0,h=0;bool kept=false;for(int level=0;level<32;++level){if(!in->seek_subimage(0,level))break;const auto& spec=in->spec();
    need(spec.depth==1&&spec.x==0&&spec.y==0&&spec.z==0&&spec.full_x==0&&spec.full_y==0&&spec.full_width==spec.width&&spec.full_height==spec.height&&spec.width>0&&spec.height>0&&spec.tile_width>0&&spec.tile_height>0&&spec.nchannels>=1&&spec.nchannels<=4&&spec.channelformats.empty()&&!spec.deep,"Unsupported TX layout");
    if(level==0){eightBit=spec.format==OIIO::TypeDesc::UINT8;need(eightBit||spec.format==OIIO::TypeDesc::HALF||spec.format==OIIO::TypeDesc::FLOAT,"Unsupported TX format");}
    else need(spec.width==std::max(1,w/2)&&spec.height==std::max(1,h/2),"Invalid stored mip pyramid");
    w=spec.width;h=spec.height;if(level==0){unsigned seen=largestTexture().load();while(unsigned(std::max(w,h))>seen&&!largestTexture().compare_exchange_weak(seen,unsigned(std::max(w,h)))){}}
    // The levels decoded whole count (Pyramid): those read a tile at a time as sampled count nothing here, their tiles let go
    // under memory pressure (watchPressure). Every level counted, a scene of large textures seen from afar went to texture
    // overflow mode with most of what it counted never read.
    if(const unsigned side=sideFor(name.string());!side||unsigned(std::max(w,h))<=side){
     const bool onDemand=lazyTextures()&&(!kept||unsigned(std::max(w,h))>residentSide());kept=true;
     if(!onDemand)decodedBytes+=overflowCompress().load()?uint64_t(w)*h:uint64_t(w)*h*spec.nchannels*4;}
    need(decodedBytes<=fileTextureBudget(),"Decoded texture budget");++levels;
   }need(levels>0&&w==1&&h==1,"Complete stored mip pyramid required");need(!in->seek_subimage(1,0),"Multipart texture unsupported");
   remote::addToCache(*system->imagecache(),name.string());
   OIIO::ImageSpec spec;need(system->get_imagespec(name,spec),"OIIO texture admission failed");
  }catch(...){if(lock!=INVALID_HANDLE_VALUE)CloseHandle(lock);lock=INVALID_HANDLE_VALUE;throw;}
 }
 ~File(){if(lock!=INVALID_HANDLE_VALUE)CloseHandle(lock);}File(const File&)=delete;
 // Its size and time as the tessellation cache keys them (cpu_scene.h geometryKey), read once: the lease keeps the file as
 // it is (no writer, delete or rename while it is held; a remote file's source does not change), so a mesh's key need not
 // read them again. Read for every piece of every mesh, they took 18-30 s of Sponza's preparation (382 pieces, 184 textures,
 // 0.24 ms the two reads).
 struct Stamp{std::uintmax_t size=0;decltype(std::filesystem::file_time_type{}.time_since_epoch().count()) when=0;};
 const Stamp& stamp()const{
  std::call_once(stamped,[this]{std::error_code ec;const std::string n=name.string();stamped_.size=std::filesystem::file_size(n,ec);
   stamped_.when=std::filesystem::last_write_time(n,ec).time_since_epoch().count();});
  return stamped_;}
private:
 mutable std::once_flag stamped;mutable Stamp stamped_;
};
// Where a scene's textures stand in memory, for the log (the session prints it at each load and frame), and what each lossless
// way of holding them would save. Greyness and flatness are read from a level of at most 1024 pixels, the first decoded, once
// a texture: an estimate of its finest level, flat tiles more so.
struct TextureReport {
 size_t files=0,eightBit=0,half=0,floats=0,grey=0,compressed=0,oneChannel=0,rounded=0;unsigned largest=0;
 uint64_t finest=0,coarser=0,decoded=0,tiles=0,tilesDecoded=0,flatTiles=0,wideTiles=0;
 uint64_t saveGrey=0,saveHalf=0,saveFlat=0;double scanSeconds=0;
};
inline void scanPyramid(const Pyramid& p){
 if(p.scanned)return;p.scanned=true;
 const tex::Image& image=p.image;unsigned k=0;while(k<image.count&&image.levels[k].load)++k;
 while(k+1<image.count&&std::max(image.levels[k].width,image.levels[k].height)>1024)++k;
 if(k>=image.count||image.levels[k].format==2)return;
 const tex::Mip& m=image.levels[k];const unsigned nx=(m.width+tex::Tile-1)/tex::Tile,ny=(m.height+tex::Tile-1)/tex::Tile;
 bool grey=true;uint64_t flat=0;
 for(unsigned i=0;i<nx*ny;++i){
  const unsigned tw=std::min(tex::Tile,m.width-(i%nx)*tex::Tile),th=std::min(tex::Tile,m.height-(i/nx)*tex::Tile),n=tw*th;bool same=true;
  const unsigned tx=i%nx,x0=tx*tex::Tile,y0=(i/nx)*tex::Tile;surface::V3 first{};
  for(unsigned q=0;q<n;++q){surface::V3 c;tex::texel(m.pages[i],m.width,tx,x0+q%tw,y0+q/tw,c,m.format);if(!q)first=c;
   if(c.x!=c.y||c.y!=c.z)grey=false;if(c.x!=first.x||c.y!=first.y||c.z!=first.z)same=false;if(!grey&&!same)break;}
  if(same)++flat;}
 p.grey=grey;p.flatShare=double(flat)/double(nx*ny);
}
inline TextureReport reportTextures(const std::vector<std::shared_ptr<File>>& files,bool realtime){
 TextureReport r;const auto began=std::chrono::steady_clock::now();
 for(const auto& f:files){if(!f||!f->pyramid)continue;const Pyramid& p=*f->pyramid;++r.files;
  if(p.sourceFormat==0)++r.eightBit;else if(p.sourceFormat==1)++r.half;else ++r.floats;
  scanPyramid(p);if(p.grey)++r.grey;if(p.compressed)++r.compressed;if(tex::oneChannel(p.format))++r.oneChannel;if(p.rounds)++r.rounded;
  const tex::Image& view=p.view(realtime);if(!view.count)continue;
  const tex::Mip& m=view.levels[0];r.largest=std::max(r.largest,std::max(m.width,m.height));
  const unsigned nx=(m.width+tex::Tile-1)/tex::Tile,ny=(m.height+tex::Tile-1)/tex::Tile;
  const auto levelBytes=[](const tex::Mip& l){return l.format==2?uint64_t((l.width+tex::Tile-1)/tex::Tile)*((l.height+tex::Tile-1)/tex::Tile)*tex::tileBytes(2,0):uint64_t(l.width)*l.height*tex::texelBytes(l.format);};
  const uint64_t level=levelBytes(m);
  // Coarser levels decoded whole (those on demand are in held).
  uint64_t coarse=0;for(unsigned l=1;l<view.count;++l)if(!view.levels[l].load)coarse+=levelBytes(view.levels[l]);
  const uint64_t held=const_cast<Pyramid&>(p).lazyHeld();
  r.finest+=level;r.coarser+=coarse;r.tiles+=uint64_t(nx)*ny;
  if(m.load){r.decoded+=held;for(unsigned i=0;i<nx*ny;++i)if(m.pages[i]){++r.tilesDecoded;if(tex::flatPage(m.pages[i]))++r.flatTiles;else if(tex::widePage(m.pages[i]))++r.wideTiles;}}
  // What is still to be had: grey maps held in three channels, half-float ones in floats, flat tiles of a level read whole.
  if(p.grey&&!tex::oneChannel(p.format)&&p.format!=2)r.saveGrey+=(level+coarse)/3*2;
  if(p.sourceFormat==1&&(p.format==0||p.format==4))r.saveHalf+=(p.format==4?(level+coarse):(p.grey?(level+coarse)/3:level+coarse))/2;
  if(!m.load)r.saveFlat+=uint64_t(double(level)*p.flatShare);
 }
 r.scanSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();return r;
}
struct Binding {
 std::shared_ptr<File> file;float sx=1,sy=1,ox=0,oy=0,mipBias=0;bool wrap=true,gamma=false;
 tex::Binding descriptor(bool realtime=false)const{return {file->pyramid?&file->pyramid->view(realtime):nullptr,sx,sy,ox,oy,mipBias,wrap?1u:0u,gamma&&file->eightBit?tex::eightBitGamma():0u};}
 surface::V3 lookup(float u,float v,float dudx,float dvdx,float dudy,float dvdy)const{
  OIIO::TextureOpt options;options.anisotropic=4;options.mipmode=OIIO::TextureOpt::MipModeAniso;options.interpmode=OIIO::TextureOpt::InterpBilinear;
  options.swrap=options.twrap=wrap?OIIO::TextureOpt::WrapPeriodic:OIIO::TextureOpt::WrapClamp;
  float out[4];float bias=1+mipBias;
  // ImageMap's primary-hit derivative scaling and T flip, including its cross-axis convention.
  need(file->system->texture(file->name,options,sx*u+ox,1-(sy*v+oy),dudx*sx*bias,-dvdx*sx*bias,dudy*sy*bias,-dvdy*sy*bias,4,out),"Texture lookup failed; invalidate whole epoch");
  surface::V3 c{out[0],out[1],out[2]};if(gamma&&file->eightBit){const unsigned g=tex::eightBitGamma();c={tex::eightBitLinear(c.x,g),tex::eightBitLinear(c.y,g),tex::eightBitLinear(c.z,g)};}
  need(surface::finite(c)&&c.x>=0&&c.y>=0&&c.z>=0,"Invalid texture radiance");return c;
 }
};
}
