// Same stable twelve-bit ordering as count_select, without a 17 KiB bitmap.
// Reuse the PV scratch space for one 16-bit bucket per page. A warp walks
// each live bucket in page order; ballot prefix ranks preserve stable ties.
template<int ITEMS>
__device__ __forceinline__ void ballot_select(const int (&key)[ITEMS],int minimum,
 int P,int selected,int h,int*output,unsigned*scratch,int*counts,int*offsets,int*active){
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 auto bins=reinterpret_cast<unsigned short*>(scratch);
 counts[tid]=0;if(tid==0)counts[128]=0;
 __shared__ int nactive;
 if(tid==0)nactive=0;
 __syncthreads();
 #pragma unroll
 for(int i=0;i<ITEMS;i++){
  int p=tid*ITEMS+i,b=key[i]==4096?128:key[i]-minimum;
  if(p>=P)b=-1;
  unsigned peers=__match_any_sync(0xffffffff,b);
  if(b>=0){bins[p]=b;if(lane==__ffs(peers)-1)atomicAdd(counts+b,__popc(peers));}
 }
 __syncthreads();
 int b=127-tid,prior,total=counts[b];
 using Scan=cub::BlockScan<int,128>;__shared__ typename Scan::TempStorage scan;
 Scan(scan).ExclusiveSum(total,prior);__syncthreads();
 offsets[b]=counts[128]+prior;
 if(total&&offsets[b]<selected){int ix=atomicAdd(&nactive,1);active[ix]=b;}
 if(tid==0){offsets[128]=0;if(counts[128]){int ix=atomicAdd(&nactive,1);active[ix]=128;}}
 __syncthreads();
 for(int task=warp;task<nactive;task+=4){
  int bucket=active[task],base=offsets[bucket];
  for(int word=0;word<(P+31)/32&&base<selected;word++){
   int p=word*32+lane;
   bool match=p<P&&bins[p]==bucket;
   unsigned mask=__ballot_sync(0xffffffff,match);
   int rank=base+__popc(mask&((1u<<lane)-1));
   if(match&&rank<selected)output[h*selected+rank]=p;
   base+=__popc(mask);
  }
 }
}
