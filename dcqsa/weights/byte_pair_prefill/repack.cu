#include <cuda_runtime.h>
// Transpose only packed codes for prefill; scratch belongs to one Linear call.
__global__ void row_to_marlin(const unsigned* Q,unsigned* B,int K,int N){
 __shared__ __align__(16) unsigned sh[64][16];int t=threadIdx.x,n=blockIdx.x*64+t/4;
 *reinterpret_cast<uint4*>(&sh[t/4][(t%4)*4])=*reinterpret_cast<const uint4*>(Q+n*(K/8)+blockIdx.y*16+(t%4)*4);
 __syncthreads();
 #pragma unroll
 for(int it=0;it<4;++it){int j=t+it*256,u=j/128,v=j%128,n0=v/16+(v%4)*16,k0=u*16+((v/4)%4)*2,offset=(k0%8)*4;
  unsigned a=(sh[n0][k0/8]>>offset)&255,b=(sh[n0][k0/8+1]>>offset)&255;
  unsigned c=(sh[n0+8][k0/8]>>offset)&255,d=(sh[n0+8][k0/8+1]>>offset)&255;
  unsigned q=a|(b<<8)|(c<<16)|(d<<24);
  B[(blockIdx.y*8+u)*(N*2)+blockIdx.x*128+v]=q;
 }
}
void repack_cuda(const void*Q,void*B,int K,int N,cudaStream_t stream){row_to_marlin<<<dim3(N/64,K/128),256,0,stream>>>((const unsigned*)Q,(unsigned*)B,K,N);}
