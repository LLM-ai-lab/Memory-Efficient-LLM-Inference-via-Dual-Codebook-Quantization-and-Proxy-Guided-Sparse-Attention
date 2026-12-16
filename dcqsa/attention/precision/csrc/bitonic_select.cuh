// Reproduce v21's descending high-12-bit floating radix order exactly, with
// page-id stable tie breaks. Most compare/exchanges are register shuffles;
// shared memory is only used for the two cross-warp distances (32 and 64).
template<int ITEMS>
__device__ __forceinline__ void finish_route_bitonic(
 const float*joint,int*out,int pages,int stride,int selected,int h){
 const int tid=threadIdx.x;
 unsigned key[ITEMS],other[ITEMS];
 __shared__ unsigned exchange[128*ITEMS];
 #pragma unroll
 for(int i=0;i<ITEMS;i++){
  int p=tid+128*i;
  unsigned bits=__float_as_uint(p<pages?joint[h*stride+p]:-INFINITY);
  unsigned sortable=(bits&0x80000000u)?~bits:(bits^0x80000000u);
  key[i]=((sortable>>20)<<10)|unsigned(1023-p);
 }
 #pragma unroll
 for(int size=2;size<=128*ITEMS;size*=2){
  #pragma unroll
  for(int delta=size/2;delta>0;delta/=2){
   if(delta>=32&&delta<128){
    #pragma unroll
    for(int i=0;i<ITEMS;i++)exchange[tid+128*i]=key[i];
    __syncthreads();
   }
   #pragma unroll
   for(int i=0;i<ITEMS;i++){
    if(delta<32)other[i]=__shfl_xor_sync(0xffffffff,key[i],delta);
    else if(delta>=128)other[i]=key[i^(delta/128)];
    else other[i]=exchange[(tid+128*i)^delta];
   }
   if(delta>=32&&delta<128)__syncthreads();
   #pragma unroll
   for(int i=0;i<ITEMS;i++){
    int p=tid+128*i;
    bool high=((p&size)==0)==((p&delta)==0);
    key[i]=high?max(key[i],other[i]):min(key[i],other[i]);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<ITEMS;i++){
  int rank=tid+128*i;
  if(rank<selected)out[h*selected+rank]=1023-int(key[i]&1023u);
 }
}
