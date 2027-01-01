#ifndef TILE
#define TILE 16
#endif
__kernel void vadd(__global const float* a,__global const float* b,__global float* c,ulong n){
 size_t i=get_global_id(0);if(i<n)c[i]=a[i]+b[i];
}
__kernel void matmul(__global const float* a,__global const float* b,__global float* c,ulong m,ulong n,ulong k){
 size_t col=get_global_id(0),row=get_global_id(1),x=get_local_id(0),y=get_local_id(1);
 __local float A[TILE][TILE],B[TILE][TILE];float s=0;
 for(ulong t=0;t<k;t+=TILE){
  A[y][x]=(row<m && t+x<k)?a[row*k+t+x]:0.f;
  B[y][x]=(t+y<k && col<n)?b[(t+y)*n+col]:0.f;
  barrier(CLK_LOCAL_MEM_FENCE);
  for(uint j=0;j<TILE;++j)s+=A[y][j]*B[j][x];
  barrier(CLK_LOCAL_MEM_FENCE);
 }
 if(row<m && col<n)c[row*n+col]=s;
}
