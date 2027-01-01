#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <limits>
namespace ugpu {
using size = std::size_t;
inline size count(size a,size b){ if(a && b>std::numeric_limits<size>::max()/a) throw std::overflow_error("size overflow"); return a*b; }
struct Buffer { const void* owner; size n; Buffer(const void* o,size s):owner(o),n(s){} virtual ~Buffer()=default; };
using Ptr=std::unique_ptr<Buffer>;
class Device {
public:
 virtual ~Device()=default;
 virtual std::string name() const=0;
 Ptr alloc(size n){ if(!n) throw std::invalid_argument("zero length buffer"); count(n,sizeof(float)); return allocate(n); }
 void upload(Buffer& b,const float* p,size n){ check(b,n); if(!p) throw std::invalid_argument("null source"); write(b,p,n); }
 void download(const Buffer& b,float* p,size n){ check(b,n); if(!p) throw std::invalid_argument("null destination"); read(b,p,n); }
 void add(const Buffer& a,const Buffer& b,Buffer& c,size n){check(a,n);check(b,n);check(c,n); add_impl(a,b,c,n);}
 void gemm(const Buffer& a,const Buffer& b,Buffer& c,size m,size n,size k){if(!m||!n||!k) throw std::invalid_argument("zero matrix dimension");check(a,count(m,k));check(b,count(k,n));check(c,count(m,n));if(&a==&c||&b==&c) throw std::invalid_argument("GEMM output aliases input");gemm_impl(a,b,c,m,n,k);}
 virtual void sync()=0;
protected:
 void check(const Buffer& b,size n) const { if(b.owner!=this || n>b.n || !n) throw std::invalid_argument("invalid buffer or size"); }
 virtual Ptr allocate(size)=0;
 virtual void write(Buffer&,const float*,size)=0;
 virtual void read(const Buffer&,float*,size)=0;
 virtual void add_impl(const Buffer&,const Buffer&,Buffer&,size)=0;
 virtual void gemm_impl(const Buffer&,const Buffer&,Buffer&,size,size,size)=0;
};
std::unique_ptr<Device> cpu(bool optimized=true);
std::unique_ptr<Device> opencl(unsigned index=0,unsigned tile=16);
#ifdef UGPU_CUDA
std::unique_ptr<Device> cuda(unsigned index=0);
#endif
}
