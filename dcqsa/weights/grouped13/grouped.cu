// Group projections sharing an input, with each projection's own Hadamard
// signs, scales and exact cross-codebook. The packed W4 layout is unchanged.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "grouped.h"


template<int B>
__device__ __forceinline__ void butterfly(float (&v)[B/256], float* shared) {
  constexpr int V = B/256;
  int tid = threadIdx.x;
  #pragma unroll
  for (int h=1; h<32; h*=2) {
    #pragma unroll
    for (int j=0; j<V; ++j) {
      float other=__shfl_xor_sync(0xffffffff,v[j],h);
      v[j]=(tid&h) ? other-v[j] : v[j]+other;
    }
  }
  #pragma unroll
  for (int h=32; h<256; h*=2) {
    #pragma unroll
    for(int j=0;j<V;++j) shared[tid+j*256]=v[j];
    __syncthreads();
    #pragma unroll
    for(int j=0;j<V;++j) {
      float other=shared[(tid^h)+j*256];
      v[j]=(tid&h) ? other-v[j] : v[j]+other;
    }
    __syncthreads();
  }
  #pragma unroll
  for(int h=1;h<V;h*=2) {
    float next[V];
    #pragma unroll
    for (int j=0;j<V;++j) next[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
    #pragma unroll
    for (int j=0;j<V;++j) v[j]=next[j];
  }
}

template<int B>
__global__ void transform_input(DeviceGroup group, const half* input, half* transformed, int k) {
  __shared__ float shared[B];
  int proj=blockIdx.y, base=blockIdx.x*B, tid=threadIdx.x;
  float v[B/256];
  #pragma unroll
  for(int j=0;j<B/256;++j) {
    int i=base+tid+j*256;
    v[j]=__half2float(input[i])*float(group.di[proj][i]);
  }
  butterfly<B>(v,shared);
  #pragma unroll
  for(int j=0;j<B/256;++j) transformed[proj*k+base+tid+j*256]=__float2half_rn(v[j]*(1.f/sqrtf(float(B))));
}

template<int B,bool Gate>
__global__ void finish_output(DeviceGroup group, const float* part, half* output,int n,int splits) {
  __shared__ float shared[B];
  int proj=blockIdx.y, base=blockIdx.x*B, tid=threadIdx.x;
  half gate[B/256];
  #pragma unroll
  for(int p=0;p<(Gate?2:1);++p){
    int id=proj+p;
    float v[B/256];
    #pragma unroll
    for (int j=0;j<B/256;++j){
      int i=base+tid+j*256;
      float z=0;
      for(int s=0;s<splits;++s) z+=part[(id*splits+s)*n+i];
      v[j]=__half2float(__float2half_rn(z));
    }
    butterfly<B>(v,shared);
    #pragma unroll
    for(int j=0;j<B/256;++j){
      int i=base+tid+j*256;
      half y=__float2half_rn(v[j]*(1.f/sqrtf(float(B)))*float(group.dout[id][i]));
      if constexpr(Gate) {
        if(p==0) {float val=__half2float(y); gate[j]=__float2half_rn(val/(1.f+expf(-val)));}
        else output[i]=__hmul(gate[j],y);
      } else output[proj*n+i]=y;
    }
  }
}

template<int Replica, int Pos>
__device__ __forceinline__ float get_weight(unsigned q,unsigned base) {
  // One 32-bit shared lookup per exact (scale, weight) entry.
  constexpr int shift=Replica==16 ? 6 : 5;
  unsigned z;
  if constexpr(shift>=Pos*4) z=q<<(shift-Pos*4); else z=q>>(Pos*4-shift);
  unsigned addr;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(addr) : "r"(z), "n"(15<<shift), "r"(base));
  float val;
  asm("ld.shared.f32 %0, [%1];" : "=f"(val): "r"(addr));
  return val;
}

// Marlin packed codes. K groups are partitioned on 128-element boundaries.
template<int Replica>
__global__ __launch_bounds__(256,3) void grouped_gemv(DeviceGroup group, const half* transformed,
                                                      float* partial,int k,int n,int splits) {
  __shared__ __align__(2048) float lut[256*Replica];
  __shared__ float red[64];
  int p=blockIdx.z,split=blockIdx.y,nb=blockIdx.x;
  int tid=threadIdx.x,t=tid&127;
  const half* table=(const half*)group.table[p];
  for(int i=tid;i<256*Replica;i+=256) lut[i]=__half2float(table[i/Replica]);
  __syncthreads();
  unsigned addr=(unsigned)__cvta_generic_to_shared(lut)+(tid%Replica)*4;
  int nlocal=t/16+(t%4)*16,koff=(t/4%4)*2;
  const half* h=transformed+p*k;
  const unsigned* w=group.w[p],*r=group.r[p];
  float a=0,b=0;
  for(int g=split*(k/128)/splits;g<(split+1)*(k/128)/splits;++g) {
    unsigned codes=r[g*(n/8)+nb*8+t/16]>>(t%4*8);
    unsigned base0=addr+(codes&15)*(64*Replica),base1=addr+((codes>>4)&15)*(64*Replica);
    #pragma unroll
    for(int u=tid/128;u<8;u+=2){
      unsigned q=w[(g*8+u)*(n*2)+nb*128+t];
      int kb=g*128+u*16+koff;
      float2 x=__half22float2(*(const half2*)(h+kb)),y=__half22float2(*(const half2*)(h+kb+8));
      a=fmaf(get_weight<Replica,0>(q,base0),x.x,a);a=fmaf(get_weight<Replica,1>(q,base0),y.x,a);
      b=fmaf(get_weight<Replica,2>(q,base1),x.x,b);b=fmaf(get_weight<Replica,3>(q,base1),y.x,b);
      a=fmaf(get_weight<Replica,4>(q,base0),x.y,a);a=fmaf(get_weight<Replica,5>(q,base0),y.y,a);
      b=fmaf(get_weight<Replica,6>(q,base1),x.y,b);b=fmaf(get_weight<Replica,7>(q,base1),y.y,b);
    }
  }
  #pragma unroll
  for(int step=4;step<=8;step*=2){
    a+=__shfl_xor_sync(0xffffffff,a,step);b+=__shfl_xor_sync(0xffffffff,b,step);
  }
  if(tid>=128 && !(t&12)){red[nlocal]=a;red[nlocal+8]=b;}
  __syncthreads();
  if(tid<128 && !(t&12)){
    int i=(p*splits+split)*n+nb*64+nlocal;
    partial[i]=a+red[nlocal];partial[i+8]=b+red[nlocal+8];
  }
}

void grouped_cuda(DeviceGroup group,const void* x,void* h,void* partial,void* y,int count,int k,int n,
                  int br,int bl,int splits,bool gate,int engine,cudaStream_t stream){
  if(br==512) transform_input<512><<<dim3(k/512,count),256,0,stream>>>(group,(const half*)x,(half*)h,k);
  else transform_input<1024><<<dim3(k/1024,count),256,0,stream>>>(group,(const half*)x,(half*)h,k);
  if(engine==0) grouped_gemv<16><<<dim3(n/64,splits,count),256,0,stream>>>(group,(const half*)h,(float*)partial,k,n,splits);
  else grouped_mma(group,h,partial,count,k,n,splits,engine,stream);
  dim3 grid(n/bl,gate?1:count);
  if(gate) finish_output<512,true><<<grid,256,0,stream>>>(group,(const float*)partial,(half*)y,n,splits);
  else if(bl==512) finish_output<512,false><<<grid,256,0,stream>>>(group,(const float*)partial,(half*)y,n,splits);
  else finish_output<1024,false><<<grid,256,0,stream>>>(group,(const float*)partial,(half*)y,n,splits);
}
