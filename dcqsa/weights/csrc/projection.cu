#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define DEVINL __device__ __forceinline__
DEVINL unsigned int smem_u32(const void* p) { return (unsigned int)__cvta_generic_to_shared(p); }
template <int OUTS, int KP, bool JOINT>
DEVINL void gemv_load(const unsigned int* __restrict__ W,
                      const unsigned char* __restrict__ R8, const float* __restrict__ FS,
                      int nblk, int b, int nb, int ngrp, int g0, int G, int tid, int N,
                      unsigned int* wcur, unsigned int* bcur, float* scur) {
  constexpr int WPL = KP / 8;
#pragma unroll
  for (int i = 0; i < (OUTS + 3) / 4; ++i) bcur[i] = 0;
#pragma unroll
  for (int o = 0; o < OUTS; ++o) {
    int n = nblk + o;
    const unsigned int* wp = W + (((size_t)n * nb + b) * 256 + tid) * WPL;
    if (WPL == 2) {
      uint2 v = *reinterpret_cast<const uint2*>(wp);
      wcur[o * 2] = v.x;
      wcur[o * 2 + 1] = v.y;
    } else {
      wcur[o] = *wp;
    }
    unsigned packed_scale=reinterpret_cast<const unsigned int*>(R8)[(b*G+g0)*(N/8)+(n/64)*8+n%8];
    unsigned code=(packed_scale >> (((n%64)/8)*4)) & 15u;
    bcur[o >> 2] |= code << (4 + (o & 3)*8);
    if (!JOINT) scur[o] = FS[(size_t)n * ngrp + b * G + g0];
  }
}

// LUT lookup with the lane replica offset pre-folded into fpa: the byte
// address is fpa | (nib << 7) because nib<<7 occupies bits 7..10, which are
// zero in fpa (128B-aligned lut + lane*4 + r<<11). One LOP3 + one LDS.
DEVINL float lut_at(unsigned fpa, unsigned wsh) {
  unsigned a;
  asm("lop3.b32 %0, %1, 0x780, %2, 0xea;" : "=r"(a) : "r"(wsh), "r"(fpa));
  float v;
  asm("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}

// hv = pre-converted FP32 activations (per-thread k-run), so the inner dot
// loop spends 1 SHF + 1 LOP3 + 1 LDS + 1 FFMA per weight nibble.
template <int OUTS, int KP, bool JOINT>
DEVINL void gemv_dot(const unsigned int* wcur, const unsigned int* bcur,
                     const float* scur, const float* hv, const float* flane,
                     float* acc) {
  constexpr int WPL = KP / 8;
#pragma unroll
  for (int o = 0; o < OUTS; ++o) {
    unsigned base = (bcur[o >> 2] >> ((o & 3) * 8)) & 0xffu;
    if (JOINT) {
      unsigned fpa = (unsigned)smem_u32(flane) + (base << 7);
#pragma unroll
      for (int j = 0; j < WPL; ++j) {
        unsigned w = wcur[o * WPL + j];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          unsigned wsh = (t < 2) ? (w << (7 - 4 * t)) : (w >> (4 * t - 7));
          acc[o] = __fmaf_rn(lut_at(fpa, wsh), hv[j * 8 + t], acc[o]);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < WPL; ++j) {
        unsigned w = wcur[o * WPL + j];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          unsigned nib = (w >> (t * 4)) & 15u;
          half wh = __float2half_rn(__fmul_rn(flane[nib << 5], scur[o]));
          acc[o] = __fmaf_rn(__half2float(wh), hv[j * 8 + t], acc[o]);
        }
      }
    }
  }
}

__device__ __forceinline__ void pre4096(const half* X,const signed char* D,half* H,float* sh){
 float v[16];int tid=threadIdx.x;
 #pragma unroll
 for(int j=0;j<16;++j)v[j]=__half2float(X[tid+j*256])*float(D[tid+j*256]);
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<16;++j){float o=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?o-v[j]:v[j]+o;}
 }
 #pragma unroll
 for(int h=32;h<256;h*=2){
  #pragma unroll
  for(int j=0;j<16;++j)sh[j*256+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<16;++j){float o=sh[j*256+(tid^h)];v[j]=(tid&h)?o-v[j]:v[j]+o;}
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<16;h*=2){float z[16];
  #pragma unroll
  for(int j=0;j<16;++j)z[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<16;++j)v[j]=z[j];
 }
 #pragma unroll
 for(int j=0;j<16;++j)H[tid+j*256]=__float2half_rn(v[j]*(1.f/64.f));
 __syncthreads();
}
template <int OUTS, int B_R, bool JOINT, int NB, int MODE = 0, bool FUSED = false>
__device__ __forceinline__ void projection_body(
    const half* __restrict__ H, const unsigned int* __restrict__ W,
    const unsigned char* __restrict__ R8, const void* __restrict__ T,
    const float* __restrict__ FS, half* __restrict__ Out,
    int K, int N, int nb, int m_rt,const signed char* D,float* lut,float* auxiliary,int start,int stride) {
  constexpr int KP = B_R / 256;
  constexpr int WPL = KP / 8;
  constexpr int G = B_R / 128;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ngrp = K >> 7;
  const int g0 = (tid * KP) >> 7;


  if (JOINT) {
    const half* th = reinterpret_cast<const half*>(T);
    for (int i = tid; i < 8192; i += 256) lut[i] = __half2float(th[i >> 5]);
  } else {
    const float* tf = reinterpret_cast<const float*>(T);
    for (int i = tid; i < 512; i += 256) lut[i] = tf[i >> 5];
  }

  float (*red)[8*OUTS]=reinterpret_cast<float (*)[8*OUTS]>(auxiliary+(FUSED?2048:0));
  __syncthreads();

  if(FUSED){half* hs=reinterpret_cast<half*>(auxiliary);pre4096(H,D,hs,auxiliary);H=hs;}
  const int ng = N / OUTS;
  const int gs = stride;
  const float* flane = lut + lane;

  unsigned int wcur[OUTS * WPL], wnext[OUTS * WPL];
  unsigned int bcur[(OUTS + 3) / 4], bnext[(OUTS + 3) / 4];
  float scur[OUTS], snext[OUTS];
  half2 hh[KP / 2], hhn[KP / 2];

  int g = start;
  if (g >= ng) return;
  gemv_load<OUTS, KP, JOINT>(W, R8, FS, g * OUTS, 0, NB, ngrp, g0, G, tid, N,
                             wcur, bcur, scur);
  if (NB == 1) {
#pragma unroll
    for (int c = 0; c < KP / 8; ++c)
      *reinterpret_cast<uint4*>(&hh[c * 4]) =
          *reinterpret_cast<const uint4*>(H + tid * KP + c * 8);
  }

  float acc[OUTS];
  int par = 0;
  int nblk_last = 0;
  for (; g < ng; g += gs, par ^= 1) {
    const int gn = g + gs;
    const int nblk = g * OUTS;
    if (MODE == 3) nblk_last = nblk;
    if (MODE != 3) {
#pragma unroll
      for (int o = 0; o < OUTS; ++o) acc[o] = 0.f;
    }

    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (NB > 1) {
#pragma unroll
        for (int c = 0; c < KP / 8; ++c)
          *reinterpret_cast<uint4*>(&hh[c * 4]) =
              *reinterpret_cast<const uint4*>(H + b * B_R + tid * KP + c * 8);
      }
      if (MODE != 3 && NB > 1 && b + 1 < NB) {
        gemv_load<OUTS, KP, JOINT>(W, R8, FS, nblk, b + 1, NB, ngrp, g0, G, tid, N,
                                   wnext, bnext, snext);
#pragma unroll
        for (int c = 0; c < KP / 8; ++c)
          *reinterpret_cast<uint4*>(&hhn[c * 4]) =
              *reinterpret_cast<const uint4*>(H + (b + 1) * B_R + tid * KP + c * 8);
      } else if (MODE != 3 && gn < ng) {
        gemv_load<OUTS, KP, JOINT>(W, R8, FS, gn * OUTS, 0, NB, ngrp, g0, G, tid, N,
                                   wnext, bnext, snext);
      }
      float hv[KP];
      {
        const half2* h2p = hh;
#pragma unroll
        for (int pp = 0; pp < KP / 2; ++pp) {
          float2 f2 = __half22float2(h2p[pp]);
          hv[pp * 2] = f2.x;
          hv[pp * 2 + 1] = f2.y;
        }
      }
      if (MODE == 1) {
#pragma unroll
        for (int o = 0; o < OUTS; ++o) acc[o] += (float)(int)wcur[o * WPL] + hv[o % KP];
      } else {
        gemv_dot<OUTS, KP, JOINT>(wcur, bcur, scur, hv, flane, acc);
      }
      if (MODE != 3 && NB > 1 && b + 1 < NB) {
#pragma unroll
        for (int i = 0; i < OUTS * WPL; ++i) wcur[i] = wnext[i];
#pragma unroll
        for (int i = 0; i < (OUTS + 3) / 4; ++i) bcur[i] = bnext[i];
#pragma unroll
        for (int o = 0; o < OUTS; ++o) scur[o] = snext[o];
#pragma unroll
        for (int c = 0; c < KP / 2; ++c) hh[c] = hhn[c];
      } else if (MODE != 3 && gn < ng) {
#pragma unroll
        for (int i = 0; i < OUTS * WPL; ++i) wcur[i] = wnext[i];
#pragma unroll
        for (int i = 0; i < (OUTS + 3) / 4; ++i) bcur[i] = bnext[i];
#pragma unroll
        for (int o = 0; o < OUTS; ++o) scur[o] = snext[o];
      }
    }

    if (MODE != 3) {
#pragma unroll
      for (int o = 0; o < OUTS; ++o) {
#pragma unroll
        for (int h = 16; h > 0; h >>= 1)
          acc[o] += __shfl_xor_sync(0xffffffffu, acc[o], h);
      }
      if (lane == 0) {
#pragma unroll
        for (int o = 0; o < OUTS; ++o) red[par][warp * OUTS + o] = acc[o];
      }
      __syncthreads();
      if (warp == 0 && lane < OUTS) {
        float s = 0.f;
#pragma unroll
        for (int wq = 0; wq < 8; ++wq) s += red[par][wq * OUTS + lane];
        Out[nblk + lane] = __float2half_rn(s);
      }
    }
  }
  if (MODE == 3) {
#pragma unroll
    for (int o = 0; o < OUTS; ++o) {
#pragma unroll
      for (int h = 16; h > 0; h >>= 1)
        acc[o] += __shfl_xor_sync(0xffffffffu, acc[o], h);
    }
    if (lane == 0) {
#pragma unroll
      for (int o = 0; o < OUTS; ++o) red[0][warp * OUTS + o] = acc[o];
    }
    __syncthreads();
    if (warp == 0 && lane < OUTS) {
      float s = 0.f;
#pragma unroll
      for (int wq = 0; wq < 8; ++wq) s += red[0][wq * OUTS + lane];
      Out[nblk_last + lane] = __float2half_rn(s);
    }
  }
}


struct Projection {const half* X;const unsigned* W;const unsigned* R;const half* T;const signed char* DI;const signed char* DO;half* mid;half* out;int N;int BL;};
__global__ void __launch_bounds__(256,3) qkv_projection(Projection p0,Projection p1,Projection p2,int cycles,int ratio){
 __shared__ __align__(2048) float lut[8192];__shared__ float auxiliary[4096];
 int cycle=blockIdx.x/(ratio+2),r=blockIdx.x%(ratio+2);Projection p;int g,step;
 if(r==1){p=p1;g=cycle;step=cycles;projection_body<4,4096,true,1,0,true>(p.X,p.W,(const unsigned char*)p.R,p.T,nullptr,p.mid,4096,p.N,1,1,p.DI,lut,auxiliary,g,step);}
 else if((ratio==1&&r==2)||(ratio>1&&r==3)){p=p2;g=cycle;step=cycles;projection_body<4,4096,true,1,0,true>(p.X,p.W,(const unsigned char*)p.R,p.T,nullptr,p.mid,4096,p.N,1,1,p.DI,lut,auxiliary,g,step);}
 else {p=p0;g=cycle*ratio+r/2;step=cycles*ratio;projection_body<8,4096,true,1,0,true>(p.X,p.W,(const unsigned char*)p.R,p.T,nullptr,p.mid,4096,p.N,1,1,p.DI,lut,auxiliary,g,step);}
}
__global__ void __launch_bounds__(256,3) gateup_projection(Projection p0,Projection p1,int blocks){
 __shared__ __align__(2048) float lut[8192];__shared__ float auxiliary[128];
 Projection p=(blockIdx.x&1)?p1:p0;int g=blockIdx.x/2;
 projection_body<8,4096,true,1,0,false>(p.X,p.W,(const unsigned char*)p.R,p.T,nullptr,p.mid,4096,p.N,1,1,p.DI,lut,auxiliary,g,blocks);
}
template<int B,bool PRE> __device__ __forceinline__ void transform_projection(const half* X,const signed char* D,half* Y,int block,float* shared){
 constexpr int V=B/256;int tid=threadIdx.x,base=block*B;float v[V];
 #pragma unroll
 for(int j=0;j<V;++j){int i=base+tid+j*256;v[j]=__half2float(X[i]);if(PRE)v[j]*=float(D[i]);}
 #pragma unroll
 for(int h=1;h<32;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j){float o=__shfl_xor_sync(0xffffffff,v[j],h);v[j]=(tid&h)?o-v[j]:v[j]+o;}
 }
 #pragma unroll
 for(int h=32;h<256;h*=2){
  #pragma unroll
  for(int j=0;j<V;++j)shared[j*256+tid]=v[j];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<V;++j){float o=shared[j*256+(tid^h)];v[j]=(tid&h)?o-v[j]:v[j]+o;}
  __syncthreads();
 }
 #pragma unroll
 for(int h=1;h<V;h*=2){float nv[V];
  #pragma unroll
  for(int j=0;j<V;++j)nv[j]=(j&h)?v[j^h]-v[j]:v[j]+v[j^h];
  #pragma unroll
  for(int j=0;j<V;++j)v[j]=nv[j];
 }
 const float scale=1.f/sqrtf(float(B));
 #pragma unroll
 for(int j=0;j<V;++j){int i=base+tid+j*256;float z=v[j]*scale;if(!PRE)z*=float(D[i]);Y[i]=__float2half_rn(z);}
}
__global__ void grouped_pre(Projection p0,Projection p1,const half* X,half* H0,half* H1){
 __shared__ float shared[4096];Projection p=blockIdx.x?p1:p0;half* H=blockIdx.x?H1:H0;transform_projection<4096,true>(X,p.DI,H,0,shared);
}
__global__ void grouped_post(Projection p0,Projection p1,Projection p2){
 __shared__ float shared[4096];int block=blockIdx.x,b0=p0.N/p0.BL,b1=p1.N/p1.BL;Projection p;
 if(block<b0)p=p0;else if(block<b0+b1){p=p1;block-=b0;}else{p=p2;block-=b0+b1;}
 if(p.BL==1024)transform_projection<1024,false>(p.mid,p.DO,p.out,block,shared);
 else if(p.BL==2048)transform_projection<2048,false>(p.mid,p.DO,p.out,block,shared);
 else transform_projection<4096,false>(p.mid,p.DO,p.out,block,shared);
}
void projection_cuda(const void* X,const void** Q,const void** R,const void** T,const void** DI,const void** DO,void** MID,void** OUT,void** H,const int* N,const int* BL,int count,int blocks,int ratio,cudaStream_t stream){
 Projection p[3]={};for(int i=0;i<count;++i)p[i]={(const half*)X,(const unsigned*)Q[i],(const unsigned*)R[i],(const half*)T[i],(const signed char*)DI[i],(const signed char*)DO[i],(half*)MID[i],(half*)OUT[i],N[i],BL[i]};
 if(count==3)qkv_projection<<<blocks*(ratio+2),256,0,stream>>>(p[0],p[1],p[2],blocks,ratio);
 else{grouped_pre<<<2,256,0,stream>>>(p[0],p[1],(const half*)X,(half*)H[0],(half*)H[1]);p[0].X=(const half*)H[0];p[1].X=(const half*)H[1];gateup_projection<<<2*blocks,256,0,stream>>>(p[0],p[1],blocks);}
 int nblocks=0;for(int i=0;i<count;++i)nblocks+=N[i]/BL[i];grouped_post<<<nblocks,256,0,stream>>>(p[0],p[1],p[2]);
}
