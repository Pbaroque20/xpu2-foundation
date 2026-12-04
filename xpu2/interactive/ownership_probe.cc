// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Raphael Tobar
// Private path-stage diagnostic. Exports owned paused paths, never production replay.
#include "deadline_pipeline.h"
#include <fstream>
#include <iostream>
#include <json/json.h>
using namespace xpu2::interactive;namespace rdl=scene_rdl2::rdl2;
template<class F>void waitFor(F f){auto end=resume::Clock::now()+std::chrono::seconds(120);while(!f()){cpu::need(resume::Clock::now()<end,"Diagnostic timeout");std::this_thread::yield();}}
Json::Value vec(surface::V3 v){Json::Value a;for(float x:{v.x,v.y,v.z})a.append(x);return a;}
Json::Value rgb(const resume::State& s){Json::Value a;for(double v:s.film.sum)a.append(v);return a;}
int main(int argc,char** argv){try{
 cpu::need(argc==7,"scene runtime ptx assets output selected-pixels-json");fs::path out(argv[5]);std::ifstream f(argv[3]);std::string ptx((std::istreambuf_iterator<char>(f)),{});Json::Value selected;std::ifstream input(argv[6]);input>>selected;cpu::need(selected.isArray()&&selected.size()>0&&selected.size()<=32,"Pixel diagnostic bounds");
 rdl::SceneContext source;source.setProxyModeEnabled(true);source.setDsoPath(argv[2]);rdl::readSceneFromFile(argv[1],source);CanonicalSession canon(argv[2],{9901,0,0,0});auto frame=canon.prepare(source,out/"canonical",{9901,1,1,1});auto plan=cpu::prepare(canon,frame,{},cpu::Limits{},argv[4],cpu::Domain::SurfaceTextures);auto accel=cpu::acceleration(plan);auto config=mixed::config(plan);mixed::CpuStageBackend backend{plan,accel};cpu::need(plan->spp==64&&plan->surfaceLimit==1,"Diagnostic subset");gpu::Lane lane(ptx);auto scene=lane.prepare(plan,{},gpu::TextureOptions{64ull<<20,true,false});waitFor([&]{return scene->ready();});lane.collect(scene);cpu::need(scene->missingTexturePages==0,"Missing diagnostic mips");Json::Value report;unsigned examined=0,significant=0,visibility=0,material=0;double worst=0;
 for(unsigned sample=0;sample<64;++sample){mixed::Job job{};job.epoch=config.epoch;job.sequence=sample+1;job.count=selected.size();job.first=sample;job.samples=1;for(unsigned i=0;i<job.count;++i)job.pixels[i]=selected[i].asUInt();
  int slot=-1;waitFor([&]{slot=lane.submitResume(scene,job,3);return slot>=0;});mixed::Result intermediate;waitFor([&]{return lane.pollResume(slot,intermediate);});lane.beginMigration(slot);resume::Batch saved;waitFor([&]{return lane.pollMigration(slot,saved);});lane.resumeLaunch(slot,3,false);mixed::Result done;waitFor([&]{return lane.pollResume(slot,done);});lane.releaseResume(slot);
  for(unsigned i=0;i<job.count;++i){++examined;resume::State cpu{};cpu.film.pixel=job.pixels[i];for(int stage=0;stage<3;++stage)resume::step(cpu,job,config,backend);auto cpuBefore=cpu;auto hybrid=saved.paths[i];auto gpuBefore=hybrid;while(cpu.phase<resume::Complete)resume::step(cpu,job,config,backend);while(hybrid.phase<resume::Complete)resume::step(hybrid,job,config,backend);
   double d=0,hd=0;for(int c=0;c<4;++c){d=std::max(d,std::abs(cpu.film.sum[c]-done.pixels[i].sum[c]));hd=std::max(hd,std::abs(hybrid.film.sum[c]-done.pixels[i].sum[c]));}worst=std::max(worst,d);
   if(d>.01||hd>.01){++significant;bool differentVisibility=hd>.01;if(differentVisibility)++visibility;else ++material;Json::Value row;row["pixel"]=job.pixels[i];row["sample"]=sample;row["cpu_geom"]=cpuBefore.hit.geom;row["gpu_geom"]=gpuBefore.hit.geom;row["cpu_prim"]=cpuBefore.hit.prim;row["gpu_prim"]=gpuBefore.hit.prim;row["cpu_origin"]=vec(cpuBefore.shadowOrigin);row["gpu_origin"]=vec(gpuBefore.shadowOrigin);row["cpu_direction"]=vec(cpuBefore.bsdf.wi);row["gpu_direction"]=vec(gpuBefore.bsdf.wi);row["cpu_pdf"]=cpuBefore.bsdf.pdf;row["gpu_pdf"]=gpuBefore.bsdf.pdf;row["cpu_rgb"]=rgb(cpu);row["gpu_state_cpu_visibility_rgb"]=rgb(hybrid);for(double v:done.pixels[i].sum)row["gpu_rgb"].append(v);row["same_gpu_state_different_traversal"]=differentVisibility;row["cpu_gpu_sample_delta"]=d;report["differences"].append(row);}
  }
 }
 report["samples_examined"]=examined;report["significant_samples"]=significant;report["same_state_visibility_disagreements"]=visibility;report["other_disagreements"]=material;report["max_single_sample_delta"]=worst;report["scope"]="selected outlier pixels only; same GPU shading state continued with CPU visibility isolates traversal sensitivity";report["status"]="measured";Json::StreamWriterBuilder b;b["indentation"]="";std::cout<<Json::writeString(b,report)<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
