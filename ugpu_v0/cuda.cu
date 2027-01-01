#include "runtime.hpp"
#include <cuda_runtime.h>
namespace ugpu {
namespace {
void ok(cudaError_t e,const char* s){if(e!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(e));}
struct Mem:Buffer{float* p;int dev;Mem(const void* o,size n,float* p_,int d):Buffer(o,n),p(p_),dev(d){}~Mem(){cudaSetDevice(dev);cudaFree(p);}};
__global__ void vadd(const float*a,const float*b,float*c,size n){size i=size(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)c[i]=a[i]+b[i];}
__global__ void mm(const float*a,const float*b,float*c,size m,size n,size k){constexpr unsigned T=16;__shared__ float A[T][T],B[T][T];unsigned x=threadIdx.x,y=threadIdx.y;size col=size(blockIdx.x)*T+x,row=size(blockIdx.y)*T+y;float s=0;for(size t=0;t<k;t+=T){A[y][x]=(row<m&&t+x<k)?a[row*k+t+x]:0.f;B[y][x]=(t+y<k&&col<n)?b[(t+y)*n+col]:0.f;__syncthreads();for(unsigned j=0;j<T;++j)s+=A[y][j]*B[j][x];__syncthreads();}if(row<m&&col<n)c[row*n+col]=s;}
class CUDA:public Device{
 int dev;cudaDeviceProp prop{};
 void select() const{ok(cudaSetDevice(dev),"select CUDA device");}
 static float* ptr(const Buffer& b){return static_cast<const Mem&>(b).p;}
 unsigned blocks(size n,unsigned t,int axis){size x=(n-1)/t+1;if(x>size(prop.maxGridSize[axis]))throw std::overflow_error("CUDA grid too large");return unsigned(x);}
public:
 explicit CUDA(unsigned i):dev(int(i)){if(i>unsigned(INT32_MAX))throw std::invalid_argument("CUDA index");select();ok(cudaGetDeviceProperties(&prop,dev),"device properties");}
 std::string name()const override{return std::string("CUDA: ")+prop.name+" tile=16";}
 void sync()override{select();ok(cudaDeviceSynchronize(),"sync");}
protected:
 Ptr allocate(size n)override{select();float* p=nullptr;ok(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float)),"allocate");try{return std::make_unique<Mem>(this,n,p,dev);}catch(...){cudaFree(p);throw;}}
 void write(Buffer& b,const float*p,size n)override{select();ok(cudaMemcpy(ptr(b),p,n*sizeof(float),cudaMemcpyHostToDevice),"upload");}
 void read(const Buffer& b,float*p,size n)override{select();ok(cudaMemcpy(p,ptr(b),n*sizeof(float),cudaMemcpyDeviceToHost),"download");}
 void add_impl(const Buffer&a,const Buffer&b,Buffer&c,size n)override{select();vadd<<<blocks(n,256,0),256>>>(ptr(a),ptr(b),ptr(c),n);ok(cudaGetLastError(),"add launch");}
 void gemm_impl(const Buffer&a,const Buffer&b,Buffer&c,size m,size n,size k)override{select();mm<<<dim3(blocks(n,16,0),blocks(m,16,1)),dim3(16,16)>>>(ptr(a),ptr(b),ptr(c),m,n,k);ok(cudaGetLastError(),"gemm launch");}
};
}
std::unique_ptr<Device> cuda(unsigned i){return std::make_unique<CUDA>(i);}
}
