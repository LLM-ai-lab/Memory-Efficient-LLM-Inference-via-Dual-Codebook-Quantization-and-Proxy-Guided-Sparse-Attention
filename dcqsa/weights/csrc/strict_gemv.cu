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
__global__ void __launch_bounds__(256, 3) gemv_m1_ghp(
    const half* __restrict__ H, const unsigned int* __restrict__ W,
    const unsigned char* __restrict__ R8, const void* __restrict__ T,
    const float* __restrict__ FS, half* __restrict__ Out,
    int K, int N, int nb, int m_rt,const signed char* D=nullptr) {
  constexpr int KP = B_R / 256;
  constexpr int WPL = KP / 8;
  constexpr int G = B_R / 128;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ngrp = K >> 7;
  const int g0 = (tid * KP) >> 7;

  __shared__ __align__(2048) float lut[JOINT ? 8192 : 512];
  if (JOINT) {
    const half* th = reinterpret_cast<const half*>(T);
    for (int i = tid; i < 8192; i += 256) lut[i] = __half2float(th[i >> 5]);
  } else {
    const float* tf = reinterpret_cast<const float*>(T);
    for (int i = tid; i < 512; i += 256) lut[i] = tf[i >> 5];
  }
  __shared__ float auxiliary[FUSED?4096:16*OUTS];
  float (*red)[8*OUTS]=reinterpret_cast<float (*)[8*OUTS]>(auxiliary+(FUSED?2048:0));
  __syncthreads();

  if(FUSED){half* hs=reinterpret_cast<half*>(auxiliary);pre4096(H,D,hs,auxiliary);H=hs;}
  const int ng = N / OUTS;
  const int gs = gridDim.x;
  const float* flane = lut + lane;

  unsigned int wcur[OUTS * WPL], wnext[OUTS * WPL];
  unsigned int bcur[(OUTS + 3) / 4], bnext[(OUTS + 3) / 4];
  float scur[OUTS], snext[OUTS];
  half2 hh[KP / 2], hhn[KP / 2];

  int g = blockIdx.x;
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

template<int O,int B,int NB> void launch_strict(const void* H,const void* W,const void* R,const void* T,void* Y,int K,int N,int blocks,cudaStream_t s){
 gemv_m1_ghp<O,B,true,NB,0><<<blocks,256,0,s>>>((const half*)H,(const unsigned*)W,(const unsigned char*)R,T,nullptr,(half*)Y,K,N,NB,1);
}
void strict_gemv_cuda(const void*H,const void*W,const void*R,const void*T,void*Y,int K,int N,int B,int outs,int blocks,cudaStream_t s){
 #define L(O,BB,NB) launch_strict<O,BB,NB>(H,W,R,T,Y,K,N,blocks,s)
 if(B==4096 && K==4096){if(outs==4)L(4,4096,1);else L(8,4096,1);}
 else {if(outs==4)L(4,2048,7);else L(8,2048,7);}
}

void fused_strict_cuda(const void*X,const void*D,const void*W,const void*R,const void*T,void*Y,int K,int N,int outs,int blocks,cudaStream_t s){
 #define F(O) gemv_m1_ghp<O,4096,true,1,0,true><<<blocks,256,0,s>>>((const half*)X,(const unsigned*)W,(const unsigned char*)R,T,nullptr,(half*)Y,K,N,1,1,(const signed char*)D)
 if(outs==4){F(4);}else{F(8);}
}
