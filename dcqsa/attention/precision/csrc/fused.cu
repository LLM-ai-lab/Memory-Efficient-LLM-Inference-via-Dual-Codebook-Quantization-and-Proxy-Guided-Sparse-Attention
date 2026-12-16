#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#include <mma.h>
#include <c10/cuda/CUDAException.h>
#include "tensor_qk.cuh"
#include "bitonic_select.cuh"
#include "tensor_attention.cuh"

constexpr int D=128,G=4,PAGE=16;
__device__ __forceinline__ float ws(float x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);return x;}
__device__ __forceinline__ float wm(float x){for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_down_sync(0xffffffff,x,d));return x;}
__device__ __forceinline__ float wn(float x){for(int d=16;d;d>>=1)x=fminf(x,__shfl_down_sync(0xffffffff,x,d));return x;}

template<int ITEMS,bool REUSE=false>
__device__ __forceinline__ void finish_route(const float*joint,int*out,int pages,int stride,int selected,int h,void* temporary=nullptr){
 int tid=threadIdx.x;float key[ITEMS];int value[ITEMS];
 #pragma unroll
 for(int i=0;i<ITEMS;i++){int p=tid*ITEMS+i;key[i]=p<pages?joint[h*stride+p]:-INFINITY;value[i]=p;}
 using Sort=cub::BlockRadixSort<float,128,ITEMS,int>;
 typename Sort::TempStorage* storage;
 if constexpr(REUSE){
  static_assert(sizeof(typename Sort::TempStorage)<=2048*sizeof(unsigned),"radix storage must fit the reused scratch allocation");
  storage=reinterpret_cast<typename Sort::TempStorage*>(temporary);
 }else{
  __shared__ typename Sort::TempStorage own_storage;storage=&own_storage;
 }
 // Three radix passes retain sign, exponent and three leading mantissa bits.
 // Pages tied at this resolution are interchangeable at the support boundary.
 Sort(*storage).SortDescending(key,value,20,32);__syncthreads();
 #pragma unroll
 for(int i=0;i<ITEMS;i++){int rank=tid*ITEMS+i;if(rank<selected)out[h*selected+rank]=value[i];}
}

#include "counting_select.cuh"

__device__ __forceinline__ void score_route_pages(
 const int8_t*qc,const half*qs,const int8_t*route_code,const half*route_scale,
 float*joint,int h,int rb,int pages,int N,int route_capacity,int stride,int recent_page,int mode){
 int tid=threadIdx.x,warp=tid>>5,lane=tid&31;int qp[G];
 #pragma unroll
 for(int g=0;g<G;g++)qp[g]=reinterpret_cast<const int*>(qc+(h*G+g)*D)[lane];
 int items=mode?16/mode:16,ppb=mode?2*mode:2,total=32;
 __shared__ float score[32];
 for(int flat=warp;flat<total;flat+=4){int page=rb*ppb+flat/items,x=flat%items,index=page*items+x;float local=-INFINITY;
  if(page<pages&&index<(mode?(N+mode-1)/mode:N)){int kp;
   if(mode){kp=reinterpret_cast<const int*>(route_code+(h*route_capacity+index)*D)[lane];}
   else{unsigned int packed=0;unsigned int trits=(unsigned char)route_code[(h*route_capacity+index)*32+lane];
    #pragma unroll
    for(int j=0;j<4;j++){unsigned int c=(trits>>(2*j))&3u;unsigned int v=c==1u?1u:(c==2u?255u:0u);packed|=v<<(8*j);}kp=(int)packed;}
   float sk=__half2float(route_scale[h*route_capacity+index]);
   #pragma unroll
   for(int g=0;g<G;g++){int dot=ws(float(__dp4a(qp[g],kp,0)));if(lane==0)local=fmaxf(local,dot*sk*__half2float(qs[h*G+g]));}}
  if(lane==0)score[flat]=local;
 }
 __syncthreads();
 if(tid<ppb){int page=rb*ppb+tid;if(page<pages){float best=-INFINITY;for(int x=0;x<items;x++)best=fmaxf(best,score[tid*items+x]);if(page==0||page>=recent_page)best=1.e20f;joint[h*stride+page]=best;}}
}

// One warp maps one 16-token page to an INT8 Tensor Core tile.  The four live
// query columns are padded to 16 in shared memory, giving the exact same
// per-token INT8 dot products as DP4A while issuing eight MMA operations/page.
__device__ __forceinline__ void score_route_pages_tc(
 const int8_t*qc,const half*qs,const int8_t*route_code,const half*route_scale,
 float*joint,int h,int rb,int pages,int N,int route_capacity,int stride,
 int recent_page){
 using namespace nvcuda;int tid=threadIdx.x,warp=tid>>5,lane=tid&31,page=rb*4+warp;
 __shared__ __align__(32) signed char qpad[16*D];
 __shared__ __align__(32) int result[4][16*16];
 for(int i=tid;i<16*D;i+=128){int g=i/D,d=i%D;qpad[i]=g<G?qc[(h*G+g)*D+d]:0;}
 __syncthreads();
 wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> af;
 wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::col_major> bf;
 wmma::fragment<wmma::accumulator,16,16,16,int> cf;wmma::fill_fragment(cf,0);
 if(page<pages){const signed char*base=route_code+(h*route_capacity+page*16)*D;
  #pragma unroll
  for(int kk=0;kk<D;kk+=16){wmma::load_matrix_sync(af,base+kk,D);wmma::load_matrix_sync(bf,qpad+kk,D);wmma::mma_sync(cf,af,bf,cf);}
  wmma::store_matrix_sync(result[warp],cf,16,wmma::mem_row_major);
 }
 __syncwarp();float best=-INFINITY;
 if(page<pages&&lane<16){int token=page*16+lane;if(token<N){float sk=__half2float(route_scale[h*route_capacity+token]);
   #pragma unroll
   for(int g=0;g<G;g++)best=fmaxf(best,float(result[warp][lane*16+g])*sk*__half2float(qs[h*G+g]));}}
 best=wm(best);if(lane==0&&page<pages){if(page==0||page>=recent_page)best=1.e20f;joint[h*stride+page]=best;}
}

// Packed ternary K (four trits/byte) is expanded once into shared memory and
// then consumed by the same INT8 Tensor Core page GEMM.  Query magnitudes and
// per-token K scales are retained; only K's within-token magnitudes are ternary.
__device__ __forceinline__ void score_route_pages_tc_packed(
 const int8_t*qc,const half*qs,const int8_t*route_code,const half*route_scale,
 float*joint,int h,int rb,int pages,int N,int route_capacity,int stride,
 int recent_page){
 using namespace nvcuda;int tid=threadIdx.x,warp=tid>>5,lane=tid&31,page=rb*4+warp;
 __shared__ __align__(32) signed char qpad[16*D];
 __shared__ __align__(32) signed char kpad[4][16*D];
 __shared__ __align__(32) int result[4][16*16];
 for(int i=tid;i<16*D;i+=128){int g=i/D,d=i%D;qpad[i]=g<G?qc[(h*G+g)*D+d]:0;}
 if(page<pages){const unsigned char*src=(const unsigned char*)route_code+(h*route_capacity+page*16)*32;
  for(int b=lane;b<16*32;b+=32){unsigned int v=src[b];
   #pragma unroll
   for(int j=0;j<4;j++){unsigned int c=(v>>(2*j))&3u;kpad[warp][b*4+j]=c==1u?1:(c==2u?-1:0);}}}
 __syncthreads();
 wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> af;
 wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::col_major> bf;
 wmma::fragment<wmma::accumulator,16,16,16,int> cf;wmma::fill_fragment(cf,0);
 if(page<pages){
  #pragma unroll
  for(int kk=0;kk<D;kk+=16){wmma::load_matrix_sync(af,kpad[warp]+kk,D);wmma::load_matrix_sync(bf,qpad+kk,D);wmma::mma_sync(cf,af,bf,cf);}
  wmma::store_matrix_sync(result[warp],cf,16,wmma::mem_row_major);}
 __syncwarp();float best=-INFINITY;
 if(page<pages&&lane<16){int token=page*16+lane;if(token<N){float sk=__half2float(route_scale[h*route_capacity+token]);
   #pragma unroll
   for(int g=0;g<G;g++)best=fmaxf(best,float(result[warp][lane*16+g])*sk*__half2float(qs[h*G+g]));}}
 best=wm(best);if(lane==0&&page<pages){if(page==0||page>=recent_page)best=1.e20f;joint[h*stride+page]=best;}
}

__device__ __forceinline__ int q4(int x){int a=x<0?-x:x;int v=(a+9)/18;v=min(v,7);return x<0?-v:v;}
#include "inline_append.cuh"
// Native signed-INT4 WMMA route. K is stored two values/byte; q is quantized
// and packed in shared memory once per CTA. Each warp evaluates one page as
// two 8x128 by 128x8 tiles while only four query columns are live.
template<int ITERATIONS>__device__ __forceinline__ void score_route_pages_s4(
 const int8_t*qc,const half*qs,const int8_t*route_code,const half*route_scale,
 float*joint,int h,int rb,int pages,int N,int route_capacity,int stride,
 int recent_page){
 using namespace nvcuda;int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 __shared__ __align__(32) unsigned char qpack[8*64];
 __shared__ __align__(32) int result[4][16*8];
 for(int i=tid;i<8*64;i+=128){int g=i/64,p=i%64;int lo=0,hi=0;if(g<G){lo=q4((int)qc[(h*G+g)*D+2*p]);hi=q4((int)qc[(h*G+g)*D+2*p+1]);}qpack[i]=(unsigned(lo)&15u)|((unsigned(hi)&15u)<<4);}
 __syncthreads();
 #pragma unroll
 for(int iteration=0;iteration<ITERATIONS;iteration++){int page=rb*(4*ITERATIONS)+warp+iteration*4;
  if(page<pages){const unsigned char*base=(const unsigned char*)route_code+(h*route_capacity+page*16)*64;
   #pragma unroll
   for(int halfrow=0;halfrow<2;halfrow++){wmma::fragment<wmma::matrix_a,8,8,32,wmma::experimental::precision::s4,wmma::row_major> af;wmma::fragment<wmma::matrix_b,8,8,32,wmma::experimental::precision::s4,wmma::col_major> bf;wmma::fragment<wmma::accumulator,8,8,32,int> cf;wmma::fill_fragment(cf,0);
    #pragma unroll
    for(int kk=0;kk<D;kk+=32){wmma::load_matrix_sync(af,base+halfrow*8*64+kk/2,D);wmma::load_matrix_sync(bf,qpack+kk/2,D);wmma::mma_sync(cf,af,bf,cf);}
    wmma::store_matrix_sync(result[warp]+halfrow*8*8,cf,8,wmma::mem_row_major);}}
  __syncwarp();float best=-INFINITY;
  if(page<pages&&lane<16){int token=page*16+lane;if(token<N){float sk=__half2float(route_scale[h*route_capacity+token]);int row=(lane>>3)*64+(lane&7)*8;
    #pragma unroll
    for(int g=0;g<G;g++)best=fmaxf(best,float(result[warp][row+g])*sk*__half2float(qs[h*G+g]));}}
  best=wm(best);if(lane==0&&page<pages){if(page==0||page>=recent_page)best=1.e20f;joint[h*stride+page]=best;}__syncwarp();}
}

// Dense signed-INT4 MMA, with fragments loaded directly into registers.
// Layout follows NVIDIA PTX ISA 11.8 section 9.7.13.4.11 (m16n8k64).
// Quantization, score order, scales and all page scores remain identical.
__device__ __forceinline__ unsigned pack_eight_q4(const int8_t* p){
 unsigned v=0;
 #pragma unroll
 for(int j=0;j<8;j++)v|=(unsigned(q4(int(p[j])))&15u)<<(4*j);
 return v;
}
__device__ __forceinline__ uint4 transpose4(uint4 v,int sub){
 unsigned a=__shfl_xor_sync(0xffffffff,sub&1?v.x:v.y,1);
 unsigned b=__shfl_xor_sync(0xffffffff,sub&1?v.z:v.w,1);
 if(sub&1){v.x=a;v.z=b;}else{v.y=a;v.w=b;}
 a=__shfl_xor_sync(0xffffffff,sub&2?v.x:v.z,2);
 b=__shfl_xor_sync(0xffffffff,sub&2?v.y:v.w,2);
 if(sub&2){v.x=a;v.y=b;}else{v.z=a;v.w=b;}
 return v;
}
__device__ __forceinline__ unsigned route_load_word(const unsigned char*p){
 #ifdef DCOSA_ROUTE_CG
 unsigned x;asm volatile("ld.global.cg.u32 %0, [%1];":"=r"(x):"l"(p));return x;
 #else
 return *reinterpret_cast<const unsigned*>(p);
 #endif
}
template<int ITERATIONS>
__device__ __forceinline__ void score_route_register_s4(
 const int8_t*qc,const half*qs,const int8_t*rc,const half*ks,float*joint,
 int h,int rb,int P,int N,int C,int stride,int recent_page,int8_t* staged,int qh){
 int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=lane>>2,sub=lane&3;
 #ifdef DCOSA_STAGE_ROUTE
 for(int i=threadIdx.x;i<4*ITERATIONS*16*4;i+=128){
  int rr=i>>2,chunk=i&3,token=rb*(4*ITERATIONS)*16+rr;
  const int8_t* src=rc+(h*C+(token<C&&token<P*16?token:0))*64+chunk*16;
  unsigned dst=unsigned(__cvta_generic_to_shared(staged+rr*64+(chunk^((rr>>1)&3))*16));
  int valid=token<C&&token<P*16?16:0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(valid));
 }
 asm volatile("cp.async.commit_group;");
 #endif
 unsigned qb[4]={0,0,0,0};
 if(row<G){
  #pragma unroll
  for(int z=0;z<4;z++){
   #ifdef DCOSA_PREPACKED_Q
   qb[z]=*reinterpret_cast<const unsigned*>(qc+(qh*G+row)*64+sub*4+z*16);
   #else
   qb[z]=pack_eight_q4(qc+(qh*G+row)*D+sub*8+z*32);
   #endif
  }
 }
 #ifdef DCOSA_STAGE_ROUTE
 asm volatile("cp.async.wait_group 0;");__syncthreads();
 #endif
 #pragma unroll
 for(int it=0;it<ITERATIONS;it++){
  int page=rb*(4*ITERATIONS)+warp+it*4;
  if(page<P){
   // These pages are always pinned; their logits never affect selection.
   if(page==0||page>=recent_page){if(lane==0)joint[h*stride+page]=1.e20f;continue;}
   int c0=0,c1=0,c2=0,c3=0;
   const unsigned char* base=(const unsigned char*)rc+(h*C+page*16)*64;
   #ifdef DCOSA_ROUTE_VLOAD
   uint4 top=transpose4(*reinterpret_cast<const uint4*>(base+row*64+sub*16),sub);
   uint4 bottom=transpose4(*reinterpret_cast<const uint4*>(base+(row+8)*64+sub*16),sub);
   #endif
   #pragma unroll
   for(int z=0;z<2;z++){
    int off=sub*4+z*32;
    #ifdef DCOSA_STAGE_ROUTE
    int rr=(warp+it*4)*16+(lane&15),chunk=((lane>>4)+z*2)^((rr>>1)&3);
    unsigned addr=unsigned(__cvta_generic_to_shared(staged+rr*64+chunk*16));
    unsigned a0,a1,a2,a3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      :"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
    #elif defined(DCOSA_ROUTE_VLOAD)
    unsigned a0=z==0?top.x:top.z,a1=z==0?bottom.x:bottom.z;
    unsigned a2=z==0?top.y:top.w,a3=z==0?bottom.y:bottom.w;
    #else
    unsigned a0=route_load_word(base+row*64+off);
    unsigned a1=route_load_word(base+(row+8)*64+off);
    unsigned a2=route_load_word(base+row*64+off+16);
    unsigned a3=route_load_word(base+(row+8)*64+off+16);
    #endif
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       : "+r"(c0),"+r"(c1),"+r"(c2),"+r"(c3)
       : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(qb[2*z]),"r"(qb[2*z+1]));
   }
   float best=-INFINITY;
   if(sub<2){
    float s0=__half2float(qs[qh*G+2*sub]),s1=__half2float(qs[qh*G+2*sub+1]);
    int token=page*16+row;
    if(token<N){float sk=__half2float(ks[h*C+token]);best=fmaxf(float(c0)*sk*s0,float(c1)*sk*s1);}
    if(token+8<N){float sk=__half2float(ks[h*C+token+8]);best=fmaxf(best,fmaxf(float(c2)*sk*s0,float(c3)*sk*s1));}
   }
   best=wm(best);
   if(lane==0){if(page==0||page>=recent_page)best=1.e20f;joint[h*stride+page]=best;}
  }
 }
}

template<int TILE,int ITEMS,int ROUTE_MODE,int KIND=0,bool DO_APPEND=false>
__global__ void fused_kernel(
 const half*q,const int8_t*qc,const half*qs,const int8_t*kc,const half*ks,
 const int8_t*vc,const half*vs,const half*hot,const int*pages_current,
 float*pm,float*pd,float*pn,int*counter,half*out,
 const int8_t*route_code,const half*route_scale,float*joint,int*pages_next,
 int H,int C,int N,int B,int K,int cap,int sink,int ring,int NT,int P,int selected,
 int route_capacity,int joint_stride,int route_mode,unsigned long long* trace,const int8_t* query4,
 const half*rawk,const half*rawv){
 int h=blockIdx.x,work=blockIdx.y,tid=threadIdx.x,lane=tid&31,warp=tid>>5,dim=tid,recent=cap-sink;
 if constexpr(!DO_APPEND){rawk=nullptr;rawv=nullptr;}
 int qh=h;
 if constexpr(KIND==2)work+=NT;
 #ifdef DCOSA_INLINE_APPEND
 __shared__ __align__(16) int8_t local_q[512],local_q4[256];
 __shared__ half local_qs[4];
 if constexpr(DO_APPEND){
  inline_query(q,h,local_q,local_qs,local_q4);
  if(work==0)inline_persist(rawk,rawv,local_q,local_qs,local_q4,
   const_cast<int8_t*>(qc),const_cast<half*>(qs),const_cast<int8_t*>(query4),
   const_cast<int8_t*>(kc),const_cast<half*>(ks),const_cast<int8_t*>(vc),const_cast<half*>(vs),
   const_cast<half*>(hot),const_cast<int8_t*>(route_code),h,H,C,route_capacity,cap,sink,N-1);
  qc=local_q;qs=local_qs;query4=local_q4;qh=0;
 }
 #endif
 #ifdef DCOSA_ROUTE_FIRST
 work=blockIdx.y<int(gridDim.y)-NT?NT+blockIdx.y:blockIdx.y-(int(gridDim.y)-NT);
 #endif
 #ifdef DCOSA_MIX_WORK
 int ordinal=blockIdx.y,prior=ordinal*NT/int(gridDim.y),next=(ordinal+1)*NT/int(gridDim.y);
 work=next>prior?prior:NT+ordinal-prior;
 #endif
 #ifdef DCOSA_TRACE
 unsigned long long ts; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(ts));
 if(tid==0)trace[(h*gridDim.y+work)*4]=ts;
 #endif
 __shared__ float qf[G][D],mx[G],dn[G],gm[G],gd[G];
 #ifdef DCOSA_COUNT_SORT
 __shared__ union {float lg[G][TILE];struct {int counts[129],active[127];} meta;} logits_or_meta;
 __shared__ union {float wt[G][TILE];int offsets[129];} weights_or_offsets;
 float (*lg)[TILE]=logits_or_meta.lg;float (*wt)[TILE]=weights_or_offsets.wt;
 #else
 __shared__ float lg[G][TILE],wt[G][TILE];
 #endif
 #ifdef DCOSA_DIRECT_PV
 #ifdef DCOSA_COMPACT_PV
 __shared__ __align__(32) union {float rw[G][128];half weights[4*(TILE+8)];} reuse;
 #else
 __shared__ __align__(32) union {float rw[G][128];half weights[16*(TILE+8)];} reuse;
 #endif
 float (*rw)[128]=reuse.rw;
 #else
 __shared__ float rw[G][128];
 #endif
 __shared__ int is_last;__shared__ int qi[G][32];
 #if defined(DCOSA_STAGE_ROUTE) || defined(DCOSA_COUNT_SORT)
 #ifdef DCOSA_STAGE_ROUTE
 constexpr int route_scratch_bytes=(ROUTE_MODE==129?8:16)*16*64;
 #else
 constexpr int route_scratch_bytes=1;
 #endif
 #ifdef DCOSA_BALLOT_SELECT
 // CUB fallback needs 4656 bytes; PV and staging arrays can be larger.
 __shared__ __align__(32) union {half values[TILE*136];int8_t route[route_scratch_bytes];unsigned bitmap[2048];} data_reuse;
 #else
 __shared__ __align__(32) union {half values[TILE*136];int8_t route[route_scratch_bytes];unsigned bitmap[129*33];} data_reuse;
 #endif
 #endif
 #ifdef DCOSA_STAGE_ROUTE
 int8_t* staged_route=data_reuse.route;
 #else
 int8_t* staged_route=nullptr;
 #endif
 #ifdef DCOSA_FIXED_ADDRESS
 __shared__ int tile_token[TILE],tile_hot[TILE];
 #endif
 #ifdef DCOSA_STAGE_V
 __shared__ __align__(16) int8_t staged_v[TILE*D];
 #else
 const int8_t*staged_v=nullptr;
 #endif
 #ifdef DCOSA_STAGE_K
 __shared__ __align__(16) int8_t staged_k[TILE*D];
 #else
 const int8_t*staged_k=nullptr;
 #endif
 if(KIND==2||(KIND==0&&work>=NT)){int rb=work-NT;int recent_page=N>recent?(N-recent)/PAGE:0;
 #ifdef ABL_ROUTE8
  #pragma unroll
  for(int it=0;it<DCOSA_ROUTE_ITER;it++){
   score_route_pages_tc(qc,qs,route_code,route_scale,joint,h,rb*DCOSA_ROUTE_ITER+it,P,N,route_capacity,joint_stride,recent_page);
   __syncthreads();
  }
 #else
 #ifdef DCOSA_PREPACKED_Q
  qc=query4;
 #endif
 #ifdef DCOSA_REGISTER_MMA
  #ifdef DCOSA_ROUTE_ITER
  score_route_register_s4<DCOSA_ROUTE_ITER>(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page,staged_route,qh);
  #else
  if constexpr(ROUTE_MODE==129)score_route_register_s4<2>(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page,staged_route,qh);
  else score_route_register_s4<4>(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page,staged_route,qh);
  #endif
 #else
  if constexpr(ROUTE_MODE==129)score_route_pages_s4<2>(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page);
  else if constexpr(ROUTE_MODE==128)score_route_pages_s4<4>(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page);
  else if constexpr(ROUTE_MODE==64)score_route_pages_tc_packed(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page);
  else if constexpr(ROUTE_MODE==32)score_route_pages_tc(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page);
  else score_route_pages(qc,qs,route_code,route_scale,joint,h,rb,P,N,route_capacity,joint_stride,recent_page,ROUTE_MODE<0?route_mode:ROUTE_MODE);
 #endif
 #endif
 }
 else{
  #ifndef DCOSA_TRIM_BARRIERS
  #pragma unroll
  for(int g=0;g<G;g++){qf[g][dim]=__half2float(q[(h*G+g)*D+dim]);if(tid<32)qi[g][tid]=reinterpret_cast<const int*>(qc+(qh*G+g)*D)[tid];}
  __syncthreads();
  #endif
  int base=work*TILE;
 #ifdef DCOSA_FIXED_ADDRESS
  if(tid<TILE){
   int sel=base+tid,token=sel<K*PAGE?pages_current[h*K+(sel>>4)]*PAGE+(sel&15):N;
   tile_token[tid]=token;
   tile_hot[tid]=token<N&&(token<sink||token>=N-recent)?
     (token<sink?token:(ring?sink+(token-sink)%recent:sink+token-(N-recent))):-1;
   #ifdef ABL_FP16
   tile_hot[tid]=token<N?token:-1;
   #endif
   #ifdef DCOSA_V_PREFETCH
   // Issue the sparse V read while QK and softmax are still being computed.
   // No new cache representation or global work buffer is created.
   if(token<N&&tile_hot[tid]<0){
    const int8_t*p=vc+(h*C+token)*D;
    #if DCOSA_V_PREFETCH==1
    asm volatile("prefetch.global.L1 [%0];"::"l"(p));
    #else
    asm volatile("prefetch.global.L2 [%0];"::"l"(p));
    #endif
   }
   #endif
  }
  __syncthreads();
 #endif
 #ifdef DCOSA_STAGE_V
  for(int i=tid;i<TILE*8;i+=128){
   int x=i>>3,offset=(i&7)*16,token=tile_token[x];
   const int8_t* src=vc+(h*C+(token<N?token:0))*D+offset;
   unsigned dst=unsigned(__cvta_generic_to_shared(staged_v+x*D+offset));
   int valid=token<N&&(!DO_APPEND||token<N-1)?16:0;
   asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(valid));
   #ifdef DCOSA_STAGE_K
   src=kc+(h*C+(token<N?token:0))*D+offset;
   dst=unsigned(__cvta_generic_to_shared(staged_k+x*D+offset));
   asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(valid));
   #endif
  }
  asm volatile("cp.async.commit_group;");
  #ifdef DCOSA_STAGE_K
  asm volatile("cp.async.wait_group 0;");__syncthreads();
  #endif
 #endif
 #ifdef DCOSA_TENSOR_ATTENTION
  if constexpr(TILE%16==0){
   #ifndef ABL_FP16
   tensor_qk<TILE>(qc,qs,kc,ks,pages_current,lg,h,work,N,C,K,qh,DO_APPEND,staged_k);
   #else
   if(tid<TILE)for(int g=0;g<G;g++)lg[g][tid]=-INFINITY;
   #endif
   #ifndef DCOSA_TRIM_BARRIERS
   __syncthreads();
   #endif
  }
 #endif
  #ifdef DCOSA_TENSOR_PV
  #ifdef ABL_FP16
  tensor_hot_qk<TILE>(q,reinterpret_cast<const half*>(kc),tile_hot,lg,h,C,tile_token,N,nullptr);
  #else
  tensor_hot_qk<TILE>(q,hot,tile_hot,lg,h,cap,tile_token,N,rawk);
  #endif
  #else
  for(int x=warp;x<TILE;x+=4){
 #ifdef DCOSA_FIXED_ADDRESS
   int token=tile_token[x];float z0=0,z1=0,z2=0,z3=0;
 #else
   int sel=base+x,token=sel<K*B?pages_current[h*K+sel/B]*B+sel%B:N;float z0=0,z1=0,z2=0,z3=0;
 #endif
 #ifdef DCOSA_TENSOR_ATTENTION
   if constexpr(TILE%16==0){
    if(token>=N||(token>=sink&&token<N-recent))continue;
   }
 #endif
   if(token<N){bool ih=token<sink||token>=N-recent;
    if(ih){
 #ifdef DCOSA_FIXED_ADDRESS
     int slot=tile_hot[x];
 #else
     int slot=token<sink?token:(ring?sink+(token-sink)%recent:sink+token-(N-recent));
 #endif
     const half*hk=hot+(h*cap+slot)*D;
     #pragma unroll
     for(int j=0;j<4;j++){int d=lane+32*j;float kv=__half2float(hk[d]);z0=fmaf(qf[0][d],kv,z0);z1=fmaf(qf[1][d],kv,z1);z2=fmaf(qf[2][d],kv,z2);z3=fmaf(qf[3][d],kv,z3);}z0=ws(z0);z1=ws(z1);z2=ws(z2);z3=ws(z3);
    }else{
     #ifdef DCOSA_STAGE_K
     int kp=reinterpret_cast<const int*>(staged_k+x*D)[lane];
     #else
     int kp=reinterpret_cast<const int*>(kc+(h*C+token)*D)[lane];
     #endif
     float sk=__half2float(ks[h*C+token]);z0=ws(float(__dp4a(kp,qi[0][lane],0))*sk*__half2float(qs[h*G]));z1=ws(float(__dp4a(kp,qi[1][lane],0))*sk*__half2float(qs[h*G+1]));z2=ws(float(__dp4a(kp,qi[2][lane],0))*sk*__half2float(qs[h*G+2]));z3=ws(float(__dp4a(kp,qi[3][lane],0))*sk*__half2float(qs[h*G+3]));}}
   if(lane==0){constexpr float s=.08838834764831845f;lg[0][x]=token<N?z0*s:-INFINITY;lg[1][x]=token<N?z1*s:-INFINITY;lg[2][x]=token<N?z2*s:-INFINITY;lg[3][x]=token<N?z3*s:-INFINITY;}
  }
  #endif
  __syncthreads();float local_max=-INFINITY;
  #pragma unroll
  for(int i=0;i<(TILE+31)/32;i++){int x=lane+32*i;if(x<TILE)local_max=fmaxf(local_max,lg[warp][x]);}
  float maximum=wm(local_max);maximum=__shfl_sync(0xffffffff,maximum,0);float local_sum=0;
  #pragma unroll
  for(int i=0;i<(TILE+31)/32;i++){int x=lane+32*i;if(x<TILE){float w=expf(lg[warp][x]-maximum);wt[warp][x]=w;local_sum+=w;}}
  float denom=ws(local_sum);if(lane==0){mx[warp]=maximum;dn[warp]=denom;}__syncthreads();
  // Fold the per-token V scale into the four softmax weights once per tile.
  // Previously all 128 dimension threads redundantly loaded and converted the
  // same FP16 scale for every token.
  for(int i=tid;i<G*TILE;i+=blockDim.x){int g=i/TILE,x=i-g*TILE,sel=base+x;
 #ifdef DCOSA_FIXED_ADDRESS
   int token=tile_token[x];if(token<N&&tile_hot[x]<0)wt[g][x]*=__half2float(vs[h*C+token]);}
 #else
   if(sel<K*B){int token=pages_current[h*K+sel/B]*B+sel%B;if(token<N&&token>=sink&&token<N-recent)
    wt[g][x]*=__half2float(vs[h*C+token]);}}
 #endif
  #if defined(DCOSA_STAGE_V) && !defined(DCOSA_STAGE_K)
  asm volatile("cp.async.wait_group 0;");
  #endif
  #if !defined(DCOSA_TRIM_BARRIERS) || defined(DCOSA_STAGE_V)
  __syncthreads();
  #endif
  #ifdef DCOSA_TENSOR_PV
  #if defined(DCOSA_STAGE_ROUTE) || defined(DCOSA_COUNT_SORT)
  tensor_pv<TILE>(vc,hot,tile_token,tile_hot,wt,pn,h,H,C,N,cap,NT,work,reuse.weights,data_reuse.values,rawv,staged_v);
  #elif defined(DCOSA_DIRECT_PV)
  tensor_pv<TILE>(vc,hot,tile_token,tile_hot,wt,pn,h,H,C,N,cap,NT,work,reuse.weights,nullptr,rawv,staged_v);
  #else
  tensor_pv<TILE>(vc,hot,tile_token,tile_hot,wt,pn,h,H,C,N,cap,NT,work,nullptr,nullptr,rawv,staged_v);
  #endif
  if(tid<G){pm[(h*NT+work)*G+tid]=mx[tid];pd[(h*NT+work)*G+tid]=dn[tid];}
  #else
  float a0=0,a1=0,a2=0,a3=0;
  #pragma unroll 4
  for(int x=0;x<TILE;x++){
 #ifdef DCOSA_FIXED_ADDRESS
   int token=tile_token[x];if(token>=N)continue;float value;
   if(tile_hot[x]>=0)value=__half2float(hot[((H+h)*cap+tile_hot[x])*D+dim]);
   else {
    #ifdef DCOSA_STAGE_V
    value=float(staged_v[x*D+dim]);
    #else
    value=float(vc[(h*C+token)*D+dim]);
    #endif
   }
 #else
   int sel=base+x;if(sel>=K*B)break;int token=pages_current[h*K+sel/B]*B+sel%B;if(token>=N)continue;bool ih=token<sink||token>=N-recent;float value;
   if(ih){int slot=token<sink?token:(ring?sink+(token-sink)%recent:sink+token-(N-recent));value=__half2float(hot[((H+h)*cap+slot)*D+dim]);}
   else value=float(vc[(h*C+token)*D+dim]);
 #endif
   a0=fmaf(wt[0][x],value,a0);a1=fmaf(wt[1][x],value,a1);a2=fmaf(wt[2][x],value,a2);a3=fmaf(wt[3][x],value,a3);
  }
  if(tid<G){pm[(h*NT+work)*G+tid]=mx[tid];pd[(h*NT+work)*G+tid]=dn[tid];}
  int o=((h*NT+work)*G)*D+dim;pn[o]=a0;pn[o+D]=a1;pn[o+2*D]=a2;pn[o+3*D]=a3;
  #endif
 }
 // Independent completion tickets: low 16 bits count attention CTAs;
 // high 16 bits count route CTAs. No grid-wide spin or cross-stream work.
 // Every producer fences its stores before releasing its ticket.
 #ifdef DCOSA_TRACE
 if(tid==0){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(ts));trace[(h*gridDim.y+work)*4+1]=ts;}
 #endif
 #ifndef DCOSA_SPLIT_FINAL
 const bool routing=KIND==2||(KIND==0&&work>=NT);
 const int route_blocks=KIND==2?gridDim.y:gridDim.y-NT;
 #ifdef DCOSA_PADDED_COUNTER
 int* ticket=counter+(h*2+int(routing))*32;
 unsigned increment=1;
 #else
 int* ticket=counter+h;
 unsigned increment=routing?(1u<<16):1u;
 #endif
 #ifdef DCOSA_ACQREL_TICKET
 // CTA barrier orders every producer's stores before its leader's release.
 // The last leader acquires the release sequence, then the CTA barrier below
 // propagates visibility to all reducer threads. PTX causality is transitive.
 __syncthreads();
 #else
 __threadfence();__syncthreads();
 #endif
 if(tid==0){
  #ifdef DCOSA_ACQREL_TICKET
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
   :"=r"(old):"l"(ticket),"r"(increment):"memory");
  #else
  unsigned old=unsigned(atomicAdd(ticket,increment));
  #endif
  #ifdef DCOSA_PADDED_COUNTER
  is_last=old==unsigned((routing?route_blocks:NT)-1);
  #else
  is_last=routing?int((old>>16)==unsigned(route_blocks-1)):
                  int((old&65535u)==unsigned(NT-1));
  #endif
 }
 __syncthreads();
 #ifdef DCOSA_TRACE
 if(tid==0)trace[(h*gridDim.y+work)*4+3]=is_last?(routing?2:1):0;
 #endif
 if(is_last&&routing){
 #ifdef DCOSA_COUNT_SORT
  count_select<ITEMS>(joint,pages_next,P,joint_stride,selected,h,data_reuse.bitmap,
                     logits_or_meta.meta.counts,weights_or_offsets.offsets,logits_or_meta.meta.active);
 #elif defined(DCOSA_BITONIC_SELECT)
  finish_route_bitonic<ITEMS>(joint,pages_next,P,joint_stride,selected,h);
 #else
  finish_route<ITEMS>(joint,pages_next,P,joint_stride,selected,h);
 #endif
  __syncthreads();
  #ifdef DCOSA_PADDED_COUNTER
  if(tid==0)atomicSub(ticket,route_blocks);
  #else
  if(tid==0)atomicSub(ticket,route_blocks<<16);
  #endif
 }
 if(is_last&&!routing){
  // One warp per query head, parallel max/sum over all tiles. Four output
  // dimensions per lane accumulate together, avoiding four serial head loops.
  const int g=warp;
  float m=-INFINITY;
  for(int t=lane;t<NT;t+=32)m=fmaxf(m,pm[(h*NT+t)*G+g]);
  m=wm(m);m=__shfl_sync(0xffffffff,m,0);
  float den=0;
  for(int t=lane;t<NT;t+=32){
   float w=expf(pm[(h*NT+t)*G+g]-m);
   rw[g][t]=w;
   #ifndef DCOSA_EXACT_REDUCE
   den+=pd[(h*NT+t)*G+g]*w;
   #endif
  }
  den=ws(den);den=__shfl_sync(0xffffffff,den,0);__syncwarp();
  #ifndef DCOSA_REDUCE_PARTS
  #define DCOSA_REDUCE_PARTS 1
  #endif
  constexpr int PARTS=DCOSA_REDUCE_PARTS,LANES=32/PARTS,ND=D/LANES;
  float acc[ND]={0};
  #ifdef DCOSA_UNROLL_REDUCE
  #pragma unroll 4
  #endif
  for(int t=lane/LANES;t<NT;t+=PARTS){
   float w=rw[g][t];
   #ifdef DCOSA_EXACT_REDUCE
   den+=pd[(h*NT+t)*G+g]*w;
   #endif
   #ifdef DCOSA_VECTOR_REDUCE
   const float4 value=reinterpret_cast<const float4*>(pn+((h*NT+t)*G+g)*D)[lane];
   acc[0]+=value.x*w;acc[1]+=value.y*w;acc[2]+=value.z*w;acc[3]+=value.w*w;
   #else
   #pragma unroll
   for(int j=0;j<ND;j++)acc[j]+=pn[pn_offset(h,t,g,(lane%LANES)+LANES*j,NT)]*w;
   #endif
  }
  #ifdef DCOSA_EXACT_REDUCE
  #pragma unroll
  for(int offset=16;offset>=LANES;offset/=2)den+=__shfl_xor_sync(0xffffffff,den,offset);
  #endif
  #pragma unroll
  for(int j=0;j<ND;j++){
   #pragma unroll
   for(int offset=16;offset>=LANES;offset/=2)acc[j]+=__shfl_xor_sync(0xffffffff,acc[j],offset);
   #ifdef DCOSA_VECTOR_REDUCE
   out[(h*G+g)*D+lane*4+j]=__float2half_rn(acc[j]/den);
   #else
   if(lane<LANES)out[(h*G+g)*D+lane+LANES*j]=__float2half_rn(acc[j]/den);
   #endif
  }
  __syncthreads();if(tid==0)atomicSub(ticket,NT);
 }
 #endif // DCOSA_SPLIT_FINAL
 #ifdef DCOSA_TRACE
 if(tid==0){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(ts));trace[(h*gridDim.y+work)*4+2]=ts;}
 #endif
}

#ifdef DCOSA_SPLIT_FINAL
template<int ITEMS>
__global__ void finish_split(const float* pm,const float* pd,const float* pn,
 const float* joint,int* pages,half* out,int nt,int p,int stride,int selected){
 int h=blockIdx.x,g=blockIdx.y,tid=threadIdx.x,lane=tid&31;
 if(g==G){
  #ifdef DCOSA_COUNT_SORT
  __shared__ unsigned bitmap[129*33];
  __shared__ int counts[129],offsets[129],active[127];
  count_select<ITEMS>(joint,pages,p,stride,selected,h,bitmap,counts,offsets,active);
  #else
  finish_route<ITEMS>(joint,pages,p,stride,selected,h);
  #endif
 }else{
  __shared__ float weight[128];
  float m=-INFINITY;
  for(int t=lane;t<nt;t+=32)m=fmaxf(m,pm[(h*nt+t)*G+g]);
  m=wm(m);m=__shfl_sync(0xffffffff,m,0);
  if(tid<nt)weight[tid]=expf(pm[(h*nt+tid)*G+g]-m);
  __syncthreads();
  float den=0,acc=0;
  for(int t=0;t<nt;t++){
   float w=weight[t];
   den+=pd[(h*nt+t)*G+g]*w;
   acc+=pn[pn_offset(h,t,g,tid,nt)]*w;
  }
  out[(h*G+g)*D+tid]=__float2half_rn(acc/den);
 }
}
#endif

static torch::Tensor fused_impl(
 torch::Tensor q,torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor counter,torch::Tensor hot,
 torch::Tensor pages_current,torch::Tensor pm,torch::Tensor pd,torch::Tensor pn,
 torch::Tensor route_code,torch::Tensor route_scale,torch::Tensor joint,
 torch::Tensor pages_next,int64_t N64,int64_t B64,int64_t sink64,int64_t tile64,
 int64_t ring64,int64_t mode64,torch::Tensor trace,torch::Tensor query4,
 const half* rawk,const half*rawv){
 bool route_only=mode64==-128,attention_only=mode64==-256; if(mode64<0)mode64=128;
 int N=N64,B=B64,sink=sink64,tile=tile64,mode=mode64,ring=ring64,K=pages_current.size(1),P=(N+15)/16;
 #ifdef DCOSA_COUNT_SORT
 TORCH_CHECK(K<=127&&pages_next.size(1)==K,"count selection requires the existing automatic support budget");
 #endif
 #ifdef DCOSA_TENSOR_PV
 tile=DCOSA_TC_TILE;
 #endif
 TORCH_CHECK(P<=1024&&B==16&&(tile==8||tile==16||tile==24||tile==32||tile==48||tile==64)&&(mode==0||mode==1||mode==2||mode==4||mode==8||mode==16||mode==32||mode==64||mode==128),"fused route configuration");
 TORCH_CHECK(mode||route_code.size(2)==32,"packed ternary route must store 32 bytes/token");
 int NT=(K*B+tile-1)/tile,ppb=mode==128?(P<=512?8:16):((mode==32||mode==64)?4:(mode?2*mode:2)),RB=(P+ppb-1)/ppb,items=P<=512?4:8;auto out=torch::empty_like(q);auto s=at::cuda::getCurrentCUDAStream();
 #ifdef DCOSA_ROUTE_ITER
 ppb=4*DCOSA_ROUTE_ITER;RB=(P+ppb-1)/ppb;
 #endif
 TORCH_CHECK(q.is_cuda()&&q.scalar_type()==torch::kFloat16&&q.is_contiguous()&&q.dim()==3&&q.size(1)==4&&q.size(2)==128,"expected contiguous CUDA FP16 Q[H,4,128]");
 TORCH_CHECK(N>0&&kc.size(1)>=P*16&&route_code.size(1)>=P*16&&K>0&&K<=P,"invalid length, padded KV capacity, or support size");
 TORCH_CHECK(pm.numel()>=q.size(0)*NT*G&&pd.numel()>=q.size(0)*NT*G&&pn.numel()>=q.size(0)*NT*G*D,"attention partial workspace is too small for the selected tile");
 TORCH_CHECK(joint.size(1)>=P&&counter.numel()>=q.size(0),"route workspace is too small");
 #ifdef DCOSA_PADDED_COUNTER
 TORCH_CHECK(counter.numel()>=q.size(0)*64,"padded completion counters require H*64 int32 entries");
 #endif
 #ifdef DCOSA_PREPACKED_Q
 TORCH_CHECK(query4.numel()>=q.size(0)*G*64,"packed query workspace is too small");
 #endif
 #define LAUNCH_RAW(T,I,M,A,X) fused_kernel<T,I,M,A,X><<<dim3(q.size(0),A==1?NT:A==2?RB:NT+RB),128,0,s>>>((half*)q.data_ptr(),qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),reinterpret_cast<const int8_t*>(kc.data_ptr()),(half*)ks.data_ptr(),reinterpret_cast<const int8_t*>(vc.data_ptr()),(half*)vs.data_ptr(),(half*)hot.data_ptr(),pages_current.data_ptr<int>(),pm.data_ptr<float>(),pd.data_ptr<float>(),pn.data_ptr<float>(),counter.data_ptr<int>(),(half*)out.data_ptr(),reinterpret_cast<const int8_t*>(route_code.data_ptr()),(half*)route_scale.data_ptr(),joint.data_ptr<float>(),pages_next.data_ptr<int>(),q.size(0),kc.size(1),N,B,K,hot.size(2),sink,ring,NT,P,pages_next.size(1),route_code.size(1),joint.stride(0),mode,reinterpret_cast<unsigned long long*>(trace.data_ptr<int64_t>()),reinterpret_cast<const int8_t*>(query4.data_ptr<unsigned char>()),rawk,rawv);
 #ifdef DCOSA_INLINE_APPEND
 #define LAUNCH_KIND(T,I,M,A) if(rawk){LAUNCH_RAW(T,I,M,A,true);}else{LAUNCH_RAW(T,I,M,A,false);}
 #else
 #define LAUNCH_KIND(T,I,M,A) LAUNCH_RAW(T,I,M,A,false);
 #endif
 #ifdef DCOSA_SEPARATE
 #define LAUNCH(T,I,M) LAUNCH_KIND(T,I,M,1);LAUNCH_KIND(T,I,M,2);
 #else
 #define LAUNCH(T,I,M) if(route_only){LAUNCH_KIND(T,I,M,2);}else if(attention_only){LAUNCH_KIND(T,I,M,1);}else{LAUNCH_KIND(T,I,M,0);}
 #endif
 #define DISPATCH(M) if(tile==8&&items==4)LAUNCH(8,4,M) else if(tile==8)LAUNCH(8,8,M) else if(tile==16&&items==4)LAUNCH(16,4,M) else if(tile==16)LAUNCH(16,8,M) else if(tile==24&&items==4)LAUNCH(24,4,M) else if(tile==24)LAUNCH(24,8,M) else if(tile==32&&items==4)LAUNCH(32,4,M) else LAUNCH(32,8,M)
 TORCH_CHECK(mode==128,"v22 candidate only implements the native INT4 route");
 #ifdef DCOSA_TENSOR_PV
 if(P<=512){LAUNCH(DCOSA_TC_TILE,4,129);}else{LAUNCH(DCOSA_TC_TILE,8,128);}
 #else
 TORCH_CHECK(tile==16||tile==24||tile==32,"production tile only");
 if(P<=512){if(tile==16){LAUNCH(16,4,129);}else if(tile==24){LAUNCH(24,4,129);}else{LAUNCH(32,4,129);}}
 else{if(tile==16){LAUNCH(16,8,128);}else if(tile==24){LAUNCH(24,8,128);}else{LAUNCH(32,8,128);}}
 #endif
 #undef DISPATCH
 #undef LAUNCH
 #undef LAUNCH_KIND
 #undef LAUNCH_RAW
 #ifdef DCOSA_SPLIT_FINAL
 #define FINISH(I) finish_split<I><<<dim3(q.size(0),G+1),128,0,s>>>(pm.data_ptr<float>(),pd.data_ptr<float>(),pn.data_ptr<float>(),joint.data_ptr<float>(),pages_next.data_ptr<int>(),(half*)out.data_ptr(),NT,P,joint.stride(0),pages_next.size(1))
 if(P<=512){FINISH(4);}else{FINISH(8);}
 #undef FINISH
 #endif
 C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}

torch::Tensor fused_lag_route_attention_cuda(
 torch::Tensor q,torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor counter,torch::Tensor hot,
 torch::Tensor current,torch::Tensor pm,torch::Tensor pd,torch::Tensor pn,
 torch::Tensor route,torch::Tensor rscale,torch::Tensor joint,torch::Tensor next,
 int64_t n,int64_t b,int64_t sink,int64_t tile,int64_t ring,int64_t mode,
 torch::Tensor trace,torch::Tensor query4){
 return fused_impl(q,qc,qs,kc,ks,vc,vs,counter,hot,current,pm,pd,pn,route,rscale,joint,next,
                   n,b,sink,tile,ring,mode,trace,query4,nullptr,nullptr);
}

torch::Tensor attend_append_cuda(
 torch::Tensor q,torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor vc,torch::Tensor vs,torch::Tensor counter,torch::Tensor hot,
 torch::Tensor current,torch::Tensor pm,torch::Tensor pd,torch::Tensor pn,
 torch::Tensor route,torch::Tensor rscale,torch::Tensor joint,torch::Tensor next,
 int64_t n,int64_t b,int64_t sink,int64_t tile,int64_t ring,int64_t mode,
 torch::Tensor trace,torch::Tensor query4,torch::Tensor k,torch::Tensor v){
 #ifndef DCOSA_INLINE_APPEND
 TORCH_CHECK(false,"inline append requires an append variant");
 #endif
 TORCH_CHECK(ring==1&&k.is_contiguous()&&v.is_contiguous());
 TORCH_CHECK(k.scalar_type()==torch::kFloat16&&v.scalar_type()==torch::kFloat16);
 TORCH_CHECK(k.numel()==q.numel()/4&&v.numel()==k.numel());
 return fused_impl(q,qc,qs,kc,ks,vc,vs,counter,hot,current,pm,pd,pn,route,rscale,joint,next,
                   n,b,sink,tile,ring,mode,trace,query4,(half*)k.data_ptr(),(half*)v.data_ptr());
}
