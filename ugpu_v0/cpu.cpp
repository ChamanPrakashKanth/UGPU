#include "runtime.hpp"
#include <algorithm>
#include <vector>
namespace ugpu {
struct HostBuffer:Buffer{ std::vector<float> v; HostBuffer(const void* o,size n):Buffer(o,n),v(n){} };
class CPU final:public Device{
 bool opt;
 static const auto& data(const Buffer& b){return static_cast<const HostBuffer&>(b).v;}
 static auto& data(Buffer& b){return static_cast<HostBuffer&>(b).v;}
public:
 explicit CPU(bool o):opt(o){}
 std::string name() const override{return opt?"CPU row-streaming":"CPU scalar reference";}
 void sync() override{}
protected:
 Ptr allocate(size n) override{return std::make_unique<HostBuffer>(this,n);}
 void write(Buffer& b,const float*p,size n) override{std::copy_n(p,n,data(b).data());}
 void read(const Buffer& b,float*p,size n) override{std::copy_n(data(b).data(),n,p);}
 void add_impl(const Buffer&a,const Buffer&b,Buffer&c,size n) override{auto& x=data(a);auto& y=data(b);auto& z=data(c);for(size i=0;i<n;++i)z[i]=x[i]+y[i];}
 void gemm_impl(const Buffer&a,const Buffer&b,Buffer&c,size m,size n,size k) override{
  auto& x=data(a);auto& y=data(b);auto& z=data(c);
  if(!opt){for(size i=0;i<m;++i)for(size j=0;j<n;++j){float s=0;for(size t=0;t<k;++t)s+=x[i*k+t]*y[t*n+j];z[i*n+j]=s;}return;}
  std::fill_n(z.data(),m*n,0.f);
  for(size i=0;i<m;++i)for(size t=0;t<k;++t){const float v=x[i*k+t];for(size j=0;j<n;++j)z[i*n+j]+=v*y[t*n+j];}
 }
};
std::unique_ptr<Device> cpu(bool optimized){return std::make_unique<CPU>(optimized);}
}
