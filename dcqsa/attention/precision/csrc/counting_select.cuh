#include <cub/block/block_scan.cuh>
#ifdef DCOSA_BALLOT_SELECT
#include "ballot_select.cuh"
#endif

// Stable counting selection on the same 12-bit radix keys as v21.
// Mandatory pages occupy a separate highest bucket. If the other keys span
// more than 128 adjacent buckets, use the original radix implementation.
template<int ITEMS>
__device__ __forceinline__ void count_select(const float* joint,int* output,
 int P,int stride,int selected,int h,unsigned* bitmap,int* counts,int* offsets,int* active){
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 int key[ITEMS],lo=0x7fffffff,hi=-1;
 #pragma unroll
 for(int i=0;i<ITEMS;i++){
  int p=tid*ITEMS+i;key[i]=-1;
  if(p<P){float x=joint[h*stride+p];unsigned u=__float_as_uint(x);
   key[i]=x==1.e20f?4096:int(((u&0x80000000u)?~u:(u^0x80000000u))>>20);
   if(key[i]!=4096){lo=min(lo,key[i]);hi=max(hi,key[i]);}
  }
 }
 #pragma unroll
 for(int d=16;d;d>>=1){lo=min(lo,__shfl_down_sync(0xffffffff,lo,d));hi=max(hi,__shfl_down_sync(0xffffffff,hi,d));}
 __shared__ int lows[4],highs[4],minimum,maximum,pinned,nactive;
 if(lane==0){lows[warp]=lo;highs[warp]=hi;}__syncthreads();
 if(warp==0){
  lo=lane<4?lows[lane]:0x7fffffff;hi=lane<4?highs[lane]:-1;
  #pragma unroll
  for(int d=16;d;d>>=1){lo=min(lo,__shfl_down_sync(0xffffffff,lo,d));hi=max(hi,__shfl_down_sync(0xffffffff,hi,d));}
  if(lane==0){minimum=lo;maximum=hi;}
 }
 __syncthreads();
 if(maximum<0){for(int rank=tid;rank<selected;rank+=128)output[h*selected+rank]=rank;return;}
 if(maximum-minimum>=128){
  #ifdef DCOSA_REUSE_SORT
  finish_route<ITEMS,true>(joint,output,P,stride,selected,h,bitmap);
  #else
  finish_route<ITEMS>(joint,output,P,stride,selected,h);
  #endif
  return;
 }
 #ifdef DCOSA_BALLOT_SELECT
 ballot_select<ITEMS>(key,minimum,P,selected,h,output,bitmap,counts,offsets,active);
 return;
 #else
 for(int i=tid;i<129*33;i+=128)bitmap[i]=0;
 __syncthreads();
 #pragma unroll
 for(int i=0;i<ITEMS;i++){
  int p=tid*ITEMS+i;
  if(p<P){int b=key[i]==4096?128:key[i]-minimum;atomicOr(bitmap+b*33+(p>>5),1u<<(p&31));}
 }
 __syncthreads();
 int b=127-tid,total=0;
 for(int w=0;w<(P+31)/32;w++)total+=__popc(bitmap[b*33+w]);
 counts[b]=total;
 if(tid==0){int n=0;for(int w=0;w<(P+31)/32;w++)n+=__popc(bitmap[128*33+w]);pinned=n;counts[128]=n;offsets[128]=0;nactive=0;}
 using Scan=cub::BlockScan<int,128>;__shared__ typename Scan::TempStorage scan;
 int prior;Scan(scan).ExclusiveSum(total,prior);__syncthreads();
 offsets[b]=pinned+prior;
 if(total&&pinned+prior<selected){int ix=atomicAdd(&nactive,1);active[ix]=b;}
 if(tid==0&&pinned){int ix=atomicAdd(&nactive,1);active[ix]=128;}
 __syncthreads();
 for(int task=warp;task<nactive;task+=4){
  int bucket=active[task];unsigned bits=bitmap[bucket*33+lane];
  int n=__popc(bits),prefix=n;
  #pragma unroll
  for(int delta=1;delta<32;delta*=2){int other=__shfl_up_sync(0xffffffff,prefix,delta);if(lane>=delta)prefix+=other;}
  int rank=offsets[bucket]+prefix-n;
  while(bits&&rank<selected){int bit=__ffs(bits)-1;output[h*selected+rank]=lane*32+bit;bits&=bits-1;rank++;}
 }
 #endif
}
