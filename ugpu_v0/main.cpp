#include "runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <array>
using namespace ugpu;
using V=std::vector<float>;
V randomv(size_t n,unsigned seed){std::mt19937 rng(seed);std::uniform_real_distribution<float>d(-1,1);V v(n);for(auto& x:v)x=d(rng);return v;}
void close(const V& actual,const V& expected,float atol,float rtol){if(actual.size()!=expected.size())throw std::runtime_error("size mismatch");for(size_t i=0;i<actual.size();++i)if(!std::isfinite(actual[i])||std::abs(actual[i]-expected[i])>atol+rtol*std::abs(expected[i]))throw std::runtime_error("Mismatch at "+std::to_string(i)+" got "+std::to_string(actual[i])+" expected "+std::to_string(expected[i]));}
V reference(const V&a,const V&b,size_t m,size_t n,size_t k){V c(m*n);for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){double s=0;for(size_t t=0;t<k;++t)s+=double(a[i*k+t])*b[t*n+j];c[i*n+j]=float(s);}return c;}
template<class F>void rejects(F f){bool hit=false;try{f();}catch(const std::invalid_argument&){hit=true;}if(!hit)throw std::runtime_error("invalid input accepted");}
void test(Device& d){unsigned cases=0;
 for(size_t n:{1,7,255,256,257,4099}){auto x=randomv(n,42),y=randomv(n,51),z=V(n),exp=V(n);for(size_t i=0;i<n;++i)exp[i]=x[i]+y[i];auto a=d.alloc(n),b=d.alloc(n),c=d.alloc(n);d.upload(*a,x.data(),n);d.upload(*b,y.data(),n);d.add(*a,*b,*c,n);d.download(*c,z.data(),n);close(z,exp,1e-6f,1e-6f);d.add(*a,*b,*a,n);d.download(*a,z.data(),n);close(z,exp,1e-6f,1e-6f);++cases;}
 for(auto sh:std::vector<std::array<size_t,3>>{{1,1,1},{3,5,7},{16,16,16},{17,19,23},{31,33,65},{65,7,129}}){auto [m,n,k]=sh;auto x=randomv(m*k,72),y=randomv(k*n,83),z=V(m*n);auto a=d.alloc(x.size()),b=d.alloc(y.size()),c=d.alloc(z.size());d.upload(*a,x.data(),x.size());d.upload(*b,y.data(),y.size());d.gemm(*a,*b,*c,m,n,k);d.download(*c,z.data(),z.size());close(z,reference(x,y,m,n,k),2e-4f,2e-5f);++cases;}
 auto p=d.alloc(4),q=d.alloc(4);auto other=cpu();auto foreign=other->alloc(4);float x[4]={};rejects([&]{d.alloc(0);});rejects([&]{d.upload(*p,x,5);});rejects([&]{d.upload(*p,nullptr,1);});rejects([&]{d.add(*p,*foreign,*q,4);});rejects([&]{d.gemm(*p,*q,*p,2,2,2);});rejects([&]{d.gemm(*p,*q,*q,0,2,2);});std::cout<<"PASS "<<d.name()<<": "<<cases<<" shape cases (6 also test in-place add), 6 rejection cases\n";}
using Clock=std::chrono::steady_clock;
template<class F>double median(F f,int reps){f();f();std::vector<double> times;for(int i=0;i<reps;++i){auto t=Clock::now();f();times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count());}std::sort(times.begin(),times.end());return times[times.size()/2];}
void bench(Device&d,size_t n,size_t side,int reps){auto x=randomv(n,100),y=randomv(n,101),z=V(n),exp=V(n);for(size_t i=0;i<n;++i)exp[i]=x[i]+y[i];auto a=d.alloc(n),b=d.alloc(n),c=d.alloc(n);d.upload(*a,x.data(),n);d.upload(*b,y.data(),n);
 auto run=[&]{d.add(*a,*b,*c,n);d.sync();};auto full=[&]{d.upload(*a,x.data(),n);d.upload(*b,y.data(),n);d.add(*a,*b,*c,n);d.download(*c,z.data(),n);};double ms=median(run,reps),e2e=median(full,reps);close(z,exp,1e-6f,1e-6f);std::cout<<std::fixed<<std::setprecision(6)<<"ADD n="<<n<<" sync_ms="<<ms<<" transfer_ms="<<e2e<<" effective_GB/s="<<3.0*n*4/ms/1e6<<"\n";
 x=randomv(side*side,102);y=randomv(side*side,103);z.resize(x.size());a=d.alloc(x.size());b=d.alloc(y.size());c=d.alloc(z.size());d.upload(*a,x.data(),x.size());d.upload(*b,y.data(),y.size());auto g=[&]{d.gemm(*a,*b,*c,side,side,side);d.sync();};auto gf=[&]{d.upload(*a,x.data(),x.size());d.upload(*b,y.data(),y.size());d.gemm(*a,*b,*c,side,side,side);d.download(*c,z.data(),z.size());};ms=median(g,reps);e2e=median(gf,reps);close(z,reference(x,y,side,side,side),5e-4f,5e-5f);std::cout<<"GEMM side="<<side<<" sync_ms="<<ms<<" transfer_ms="<<e2e<<" GFLOP/s="<<2.0*side*side*side/ms/1e6<<"\n";}
int main(int argc,char**argv){try{std::string backend=argc>1?argv[1]:"cpu";std::string mode=argc>2?argv[2]:"test";unsigned tile=argc>3?std::stoul(argv[3]):16,index=argc>4?std::stoul(argv[4]):0;size_t side=argc>5?std::stoull(argv[5]):384,n=argc>6?std::stoull(argv[6]):1048576;int reps=argc>7?std::stoi(argv[7]):9;if(!side||!n||reps<1||reps>1000||side>4096)throw std::invalid_argument("invalid benchmark arguments");std::unique_ptr<Device>d;if(backend=="cpu")d=cpu();else if(backend=="cpu-ref")d=cpu(false);else if(backend=="opencl")d=opencl(index,tile);
#ifdef UGPU_CUDA
 else if(backend=="cuda")d=cuda(index);
#endif
 else throw std::invalid_argument("backend unavailable: "+backend);std::cout<<"BACKEND "<<d->name()<<"\n";test(*d);if(mode=="bench")bench(*d,n,side,reps);else if(mode!="test")throw std::invalid_argument("mode: test or bench");return 0;}catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}}
