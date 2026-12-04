// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
#include "deadline_pipeline.h"
#include <fstream>
#include <iostream>
#include <json/json.h>
using namespace xpu2::interactive;namespace rdl=scene_rdl2::rdl2;
static void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
template<class F>static void wait(F f){auto end=resume::Clock::now()+std::chrono::seconds(120);while(!f()){check(resume::Clock::now()<end,"Texture probe timeout");std::this_thread::yield();}}
static void write(fs::path path,const mixed::Run& r){std::ofstream o(path,std::ios::binary);o.write((const char*)r.rgba.data(),r.rgba.size()*4);check(bool(o),"Write image");}
int main(int argc,char** argv){try{
 check(argc==6,"scene runtime ptx output assets");fs::path out(argv[4]);std::ifstream in(argv[3]);std::string ptx((std::istreambuf_iterator<char>(in)),{});
 rdl::SceneContext source;source.setProxyModeEnabled(true);source.setDsoPath(argv[2]);rdl::readSceneFromFile(argv[1],source);CanonicalSession canonical(argv[2],{901,0,0,0});auto frame=canonical.prepare(source,out/"canonical",{901,1,1,1});auto plan=cpu::prepare(canonical,frame,{},cpu::Limits{},argv[5],cpu::Domain::PlanarTextures);auto oiio=cpu::prepare(canonical,frame,{},cpu::Limits{},argv[5]);check(canonical.acknowledge(frame)&&canonical.publish(frame),"Publish");auto accel=cpu::acceleration(plan);auto oa=cpu::acceleration(oiio);auto epoch=mixed::config(plan).epoch;
 Json::Value report;float filterError=0;uint64_t lookups=0;unsigned rnd=0xabcdef12;auto unit=[&](){rnd=1664525u*rnd+1013904223u;return float(rnd>>8)*0x1p-24f;};
 for(auto* maps:{&plan->diffuseMaps,&plan->emissionMaps})for(auto& pair:*maps){auto binding=pair.second;binding.sx=binding.sy=1;binding.ox=binding.oy=binding.mipBias=0;
  for(unsigned i=0;i<16000;++i){tex::Footprint f{unit()*4-2,unit()*4-2,(unit()-.5f)*.25f,(unit()-.5f)*.25f,(unit()-.5f)*.25f,(unit()-.5f)*.25f};float footprint=std::exp2(-14.f+unit()*15);f.dudx*=footprint;f.dvdx*=footprint;f.dudy*=footprint;f.dvdy*=footprint;if(i%4==0)f.dudx=f.dvdx=f.dudy=f.dvdy=0;
   surface::V3 a;check(tex::lookup(binding.descriptor(),f,a)==tex::Ready,"Shared filter rejected host mip");auto b=binding.lookup(f.u,f.v,f.dudx,f.dvdx,f.dudy,f.dvdy);filterError=std::max({filterError,std::abs(a.x-b.x),std::abs(a.y-b.y),std::abs(a.z-b.z)});++lookups;
  }
 }
 report["oiio_lookup_max_error"]=filterError;report["oiio_lookups"]=Json::UInt64(lookups);check(filterError<=5.e-5f,"OIIO texture filter conformance");
 gpu::Lane lane(ptx);auto scene=lane.prepare(plan);wait([&]{return scene->ready();});lane.collect(scene);auto controlScene=lane.prepare(oiio);wait([&]{return controlScene->ready();});auto reference=mixed::render(oiio,oa,lane,controlScene,1,0,1);write(out/"oiio.rgba",reference);auto software=mixed::render(plan,accel,lane,scene,1,0,2);write(out/"software.rgba",software);
 mixed::CpuPool pool;uint64_t ticket=10;auto allocation=lane.driver.allocations,sync=uint64_t(lane.driver.synchronizations);
 auto expired=resume::Clock::now()-std::chrono::seconds(1);auto poll=[&](resume::Session& session){session.tick(epoch,expired,expired);};
 auto finish=[&](resume::Session& session){wait([&]{auto end=resume::Clock::now()+std::chrono::milliseconds(2);session.frame();session.tick(epoch,end,end,64);poll(session);check(!session.failed(),"Texture continuation failed");return session.done();});session.drain();};
 auto record=[&](const std::string& label,resume::Session& session){auto image=session.snapshot();write(out/(label+".rgba"),image);auto a=session.audit();check(a.pending==0&&a.completed==uint64_t(plan->width)*plan->height*plan->spp,"Final sample accounting");check(image.cpuSamples+image.gpuSamples==a.completed,"Migration sample provenance");auto& j=report[label];j["cpu_samples"]=Json::UInt64(image.cpuSamples);j["gpu_samples"]=Json::UInt64(image.gpuSamples);j["migrated_batches"]=Json::UInt64(a.migratedBatches);j["migrated_paths"]=Json::UInt64(a.migratedPaths);j["texture_misses"]=Json::UInt64(a.textureMisses);j["peak_cpu_batches"]=a.peakCpuHeld;j["peak_gpu_batches"]=a.peakGpuHeld;};
 for(unsigned threads:{1u,12u})for(int mode:{1,2}){std::string label=(mode==1?"gpu-seeded-":"mixed-")+std::to_string(threads);resume::Session session(plan,accel,lane,scene,pool,threads,mode,++ticket);finish(session);record(label,session);}
 check(lane.driver.allocations==allocation&&lane.driver.synchronizations==sync,"Per-slice GPU allocations/sync");
 // Limit the texture pages to 128 bytes. Coarsest pages stay resident; missing
 // finer pages migrate without a coarser substitute. No level zero ever uploads.
 auto pressure=lane.prepare(plan,{},gpu::TextureOptions{128});wait([&]{return pressure->ready();});check(pressure->textureBytes<=128&&pressure->missingTexturePages>0,"Pressure did not remove pages");
 {resume::Session session(plan,accel,lane,pressure,pool,12,1,++ticket);finish(session);record("pressure",session);check(session.audit().textureMisses>0,"No forced mip miss");}
 // Force a level-zero miss on a resident scene, export once, and verify the
 // ownership validator rejects a corrupt, stale or replayed continuation.
 {mixed::Job j{};j.epoch=epoch;j.sequence=(++ticket<<32)+1;j.count=1;j.samples=1;j.pixels[0]=0;int slot=-1;wait([&]{slot=lane.submitResume(pressure,j,3);return slot>=0;});mixed::Result r;wait([&]{return lane.pollResume(slot,r);});check(r.pixels[0].pad==resume::TextureWait,"Expected missing texture at shade boundary");lane.beginMigration(slot);resume::Batch batch;wait([&]{return lane.pollMigration(slot,batch);});check(resume::validateMigration(batch,j,r),"Valid handoff rejected");auto corrupted=batch;corrupted.epoch.scene++;check(!resume::validateMigration(corrupted,j,r),"Stale handoff accepted");corrupted=batch;corrupted.revision++;check(!resume::validateMigration(corrupted,j,r),"Replayed handoff accepted");corrupted=batch;corrupted.paths[0].ray.direction.x=std::numeric_limits<float>::quiet_NaN();check(!resume::validateMigration(corrupted,j,r),"Invalid path accepted");lane.releaseResume(slot);report["handoff_validation"]=true;}
 // Cancellation during a texture wait or transfer invalidates the whole epoch.
 {resume::Session session(plan,accel,lane,pressure,pool,12,1,++ticket);for(int step=0;step<3;++step){auto end=resume::Clock::now()+std::chrono::seconds(1);session.tick(epoch,end,end,1);wait([&]{poll(session);return !session.busy();});}session.cancel();session.drain();check(session.snapshot().rgba.empty()&&lane.held()==0&&pool.counts().outstanding==0,"Cancel retained migration");report["cancel_safe"]=true;}
 {resume::Session session(plan,accel,lane,scene,pool,12,1,++ticket,1);wait([&]{auto end=resume::Clock::now()+std::chrono::milliseconds(2);session.tick(epoch,end,end);return session.failed();});session.drain();check(session.snapshot().rgba.empty()&&lane.held()==0,"Invalid packet exposed film");report["malformed_result_invalidates_epoch"]=true;}
 {resume::Session session(plan,accel,lane,scene,pool,12,2,++ticket);finish(session);record("recovered",session);}
 auto reused=lane.prepare(plan,scene);wait([&]{return reused->ready();});check(reused->texturesReused==scene->textures.size(),"Unchanged textures uploaded again");report["textures_reused"]=reused->texturesReused;report["gpu_texture_bytes"]=Json::UInt64(scene->textureBytes);report["resident_pages"]=Json::UInt64(scene->texturePages);report["pressure_texture_bytes"]=Json::UInt64(pressure->textureBytes);report["state_bytes"]=unsigned(sizeof(resume::State));report["batch_bytes"]=unsigned(sizeof(resume::Batch));report["no_level_zero_upload"]=true;report["no_per_slice_gpu_allocation_or_sync"]=true;pool.close();report["status"]="passed";Json::StreamWriterBuilder writer;writer["indentation"]="";std::cout<<Json::writeString(writer,report)<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
