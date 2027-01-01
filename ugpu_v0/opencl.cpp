#include "runtime.hpp"
#include "kernels.hpp"
#include <dlfcn.h>
#include <vector>
#include <sstream>
namespace ugpu {
namespace cl {
using I=int32_t;using U=uint32_t;using L=uint64_t;using P=void*;using IP=intptr_t;
// Minimal OpenCL 1.2 ABI subset, Linux/POSIX only. No vendor headers needed.
struct API{
 P so=nullptr;
 #define FN(ret,name,...) ret (*name)(__VA_ARGS__)=nullptr;
 FN(I,clGetPlatformIDs,U,P*,U*) FN(I,clGetDeviceIDs,P,L,U,P*,U*) FN(I,clGetDeviceInfo,P,U,size,void*,size*)
 FN(P,clCreateContext,const IP*,U,const P*,void(*)(const char*,const void*,size,void*),void*,I*)
 FN(P,clCreateCommandQueue,P,P,L,I*) FN(P,clCreateProgramWithSource,P,U,const char**,const size*,I*)
 FN(I,clBuildProgram,P,U,const P*,const char*,void(*)(P,void*),void*) FN(I,clGetProgramBuildInfo,P,P,U,size,void*,size*)
 FN(P,clCreateKernel,P,const char*,I*) FN(P,clCreateBuffer,P,L,size,void*,I*) FN(I,clSetKernelArg,P,U,size,const void*)
 FN(I,clEnqueueWriteBuffer,P,P,U,size,size,const void*,U,const P*,P*) FN(I,clEnqueueReadBuffer,P,P,U,size,size,void*,U,const P*,P*)
 FN(I,clEnqueueNDRangeKernel,P,P,U,const size*,const size*,const size*,U,const P*,P*) FN(I,clFinish,P)
 FN(I,clReleaseMemObject,P) FN(I,clReleaseKernel,P) FN(I,clReleaseProgram,P) FN(I,clReleaseCommandQueue,P) FN(I,clReleaseContext,P)
 #undef FN
 API(){so=dlopen("libOpenCL.so.1",RTLD_NOW|RTLD_LOCAL);if(!so)throw std::runtime_error("OpenCL loader not found");try{
 #define LOAD(x) x=reinterpret_cast<decltype(x)>(dlsym(so,#x));if(!x)throw std::runtime_error("Missing " #x);
 LOAD(clGetPlatformIDs) LOAD(clGetDeviceIDs) LOAD(clGetDeviceInfo) LOAD(clCreateContext) LOAD(clCreateCommandQueue) LOAD(clCreateProgramWithSource) LOAD(clBuildProgram) LOAD(clGetProgramBuildInfo) LOAD(clCreateKernel) LOAD(clCreateBuffer) LOAD(clSetKernelArg) LOAD(clEnqueueWriteBuffer) LOAD(clEnqueueReadBuffer) LOAD(clEnqueueNDRangeKernel) LOAD(clFinish) LOAD(clReleaseMemObject) LOAD(clReleaseKernel) LOAD(clReleaseProgram) LOAD(clReleaseCommandQueue) LOAD(clReleaseContext)
 #undef LOAD
 }catch(...){dlclose(so);throw;}}
 ~API(){dlclose(so);} API(const API&)=delete;
};
inline void ok(I e,const char* where){if(e)throw std::runtime_error(std::string(where)+": OpenCL error "+std::to_string(e));}
struct Mem:Buffer{std::shared_ptr<API> api; P p; Mem(const void* o,size n,std::shared_ptr<API> a,P h):Buffer(o,n),api(std::move(a)),p(h){}~Mem(){api->clReleaseMemObject(p);}};
}
class OpenCL final:public Device{
 std::shared_ptr<cl::API> api=std::make_shared<cl::API>();cl::P dev=nullptr,ctx=nullptr,q=nullptr,program=nullptr,addk=nullptr,gemmk=nullptr;unsigned tile;std::string desc;
 void release(){if(q)api->clFinish(q);if(gemmk)api->clReleaseKernel(gemmk);if(addk)api->clReleaseKernel(addk);if(program)api->clReleaseProgram(program);if(q)api->clReleaseCommandQueue(q);if(ctx)api->clReleaseContext(ctx);}
 static cl::P ptr(const Buffer& b){return static_cast<const cl::Mem&>(b).p;}
 template<class T>void arg(cl::P k,cl::U i,T v){cl::ok(api->clSetKernelArg(k,i,sizeof(v),&v),"clSetKernelArg");}
 size rounded(size n)const { if(n>std::numeric_limits<size>::max()-(tile-1))throw std::overflow_error("grid overflow");return ((n+tile-1)/tile)*tile; }
public:
 OpenCL(unsigned index,unsigned t):tile(t){try{
 if(tile!=8&&tile!=16&&tile!=32)throw std::invalid_argument("tile must be 8, 16 or 32");
 cl::U np=0;cl::ok(api->clGetPlatformIDs(0,nullptr,&np),"clGetPlatformIDs");if(!np)throw std::runtime_error("No OpenCL platforms");std::vector<cl::P> platforms(np),devices;cl::ok(api->clGetPlatformIDs(np,platforms.data(),nullptr),"clGetPlatformIDs");
 for(auto p:platforms){cl::U nd=0;auto e=api->clGetDeviceIDs(p,4,0,nullptr,&nd);if(e==-1)continue;cl::ok(e,"clGetDeviceIDs");if(!nd)continue;std::vector<cl::P> d(nd);cl::ok(api->clGetDeviceIDs(p,4,nd,d.data(),nullptr),"clGetDeviceIDs");devices.insert(devices.end(),d.begin(),d.end());}
 if(index>=devices.size())throw std::runtime_error("Requested OpenCL GPU not found");dev=devices[index];
 size len=0;cl::ok(api->clGetDeviceInfo(dev,0x102B,0,nullptr,&len),"device name");std::vector<char> nm(len+1,0);cl::ok(api->clGetDeviceInfo(dev,0x102B,len,nm.data(),nullptr),"device name");desc=nm.data();
 size wg=0;cl::ok(api->clGetDeviceInfo(dev,0x1004,sizeof(wg),&wg,nullptr),"max workgroup");if(size(tile)*tile>wg)throw std::runtime_error("Tile exceeds device max workgroup");
 cl::I e;ctx=api->clCreateContext(nullptr,1,&dev,nullptr,nullptr,&e);cl::ok(e,"context");q=api->clCreateCommandQueue(ctx,dev,0,&e);cl::ok(e,"queue");const char* src=kernel_source;program=api->clCreateProgramWithSource(ctx,1,&src,nullptr,&e);cl::ok(e,"program");auto flags="-cl-std=CL1.2 -DTILE="+std::to_string(tile);e=api->clBuildProgram(program,1,&dev,flags.c_str(),nullptr,nullptr);if(e){size n=0;api->clGetProgramBuildInfo(program,dev,0x1183,0,nullptr,&n);std::vector<char> log(n+1,0);if(n)api->clGetProgramBuildInfo(program,dev,0x1183,n,log.data(),nullptr);throw std::runtime_error("OpenCL compilation failed: "+std::string(log.data()));}
 addk=api->clCreateKernel(program,"vadd",&e);cl::ok(e,"vadd kernel");gemmk=api->clCreateKernel(program,"matmul",&e);cl::ok(e,"gemm kernel");
 }catch(...){release();throw;}}
 ~OpenCL()override{release();}
 std::string name()const override{return "OpenCL: "+desc+" tile="+std::to_string(tile);}
 void sync()override{cl::ok(api->clFinish(q),"clFinish");}
protected:
 Ptr allocate(size n)override{cl::I e;auto p=api->clCreateBuffer(ctx,1,count(n,sizeof(float)),nullptr,&e);cl::ok(e,"alloc");try{return std::make_unique<cl::Mem>(this,n,api,p);}catch(...){api->clReleaseMemObject(p);throw;}}
 void write(Buffer& b,const float*p,size n)override{cl::ok(api->clEnqueueWriteBuffer(q,ptr(b),1,0,n*sizeof(float),p,0,nullptr,nullptr),"upload");}
 void read(const Buffer& b,float*p,size n)override{cl::ok(api->clEnqueueReadBuffer(q,ptr(b),1,0,n*sizeof(float),p,0,nullptr,nullptr),"download");}
 void add_impl(const Buffer&a,const Buffer&b,Buffer&c,size n)override{arg(addk,0,ptr(a));arg(addk,1,ptr(b));arg(addk,2,ptr(c));arg(addk,3,cl::L(n));cl::ok(api->clEnqueueNDRangeKernel(q,addk,1,nullptr,&n,nullptr,0,nullptr,nullptr),"add dispatch");}
 void gemm_impl(const Buffer&a,const Buffer&b,Buffer&c,size m,size n,size k)override{arg(gemmk,0,ptr(a));arg(gemmk,1,ptr(b));arg(gemmk,2,ptr(c));arg(gemmk,3,cl::L(m));arg(gemmk,4,cl::L(n));arg(gemmk,5,cl::L(k));size global[]={rounded(n),rounded(m)},local[]={tile,tile};cl::ok(api->clEnqueueNDRangeKernel(q,gemmk,2,nullptr,global,local,0,nullptr,nullptr),"gemm dispatch");}
};
std::unique_ptr<Device> opencl(unsigned index,unsigned tile){return std::make_unique<OpenCL>(index,tile);}
}
