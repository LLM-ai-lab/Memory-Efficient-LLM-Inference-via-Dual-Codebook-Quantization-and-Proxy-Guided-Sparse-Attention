// Same Q8/K8 arithmetic as the DP4A path, using dense SM80 s8 MMA.
// One warp handles a 16-token page. Fragment values never pass through shared
// memory. FP16-protected tokens are overwritten by the caller's FP16 path.
#ifdef DCOSA_K_VLOAD
__device__ __forceinline__ uint4 qk_transpose4(uint4 v,int sub){
 unsigned a=__shfl_xor_sync(0xffffffff,sub&1?v.x:v.y,1);
 unsigned b=__shfl_xor_sync(0xffffffff,sub&1?v.z:v.w,1);
 if(sub&1){v.x=a;v.z=b;}else{v.y=a;v.w=b;}
 a=__shfl_xor_sync(0xffffffff,sub&2?v.x:v.z,2);
 b=__shfl_xor_sync(0xffffffff,sub&2?v.y:v.w,2);
 if(sub&2){v.x=a;v.y=b;}else{v.z=a;v.w=b;}
 return v;
}
#endif
template<int TILE>
__device__ __forceinline__ void tensor_qk(
 const int8_t*qc,const half*qs,const int8_t*kc,const half*ks,
 const int*pages,float (*lg)[TILE],int h,int work,int N,int C,int K,int qh,bool appending,const int8_t*staged){
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 const int row=lane>>2,sub=lane&3;
 if(warp<TILE/16){
  const int page_index=(work*TILE)/16+warp;
  int c0=0,c1=0,c2=0,c3=0;
  if(page_index<K){
   const int page=pages?pages[h*K+page_index]:page_index;
   #ifdef DCOSA_TC_STAGED_K
   const int8_t* base=staged+warp*16*128;
   #else
   const int8_t* base=kc+(h*C+page*16)*128;
   #endif
   #ifdef DCOSA_K_VLOAD
   uint4 top[2],bottom[2];
   #pragma unroll
   for(int z=0;z<2;z++){
    uint4 a=(!appending||page*16+row<N-1)?*reinterpret_cast<const uint4*>(base+row*128+sub*16+z*64):make_uint4(0,0,0,0);
    uint4 b=(!appending||page*16+row+8<N-1)?*reinterpret_cast<const uint4*>(base+(row+8)*128+sub*16+z*64):make_uint4(0,0,0,0);
    top[z]=qk_transpose4(a,sub);bottom[z]=qk_transpose4(b,sub);
   }
   #endif
   #pragma unroll
   for(int z=0;z<4;z++){
    const int off=sub*4+z*32;
    #ifdef DCOSA_K_VLOAD
    unsigned a0=(z&1)?top[z/2].z:top[z/2].x;
    unsigned a1=(z&1)?bottom[z/2].z:bottom[z/2].x;
    unsigned a2=(z&1)?top[z/2].w:top[z/2].y;
    unsigned a3=(z&1)?bottom[z/2].w:bottom[z/2].y;
    #else
    bool valid0=!appending||page*16+row<N-1,valid1=!appending||page*16+row+8<N-1;
    unsigned a0=valid0?*reinterpret_cast<const unsigned*>(base+row*128+off):0;
    unsigned a1=valid1?*reinterpret_cast<const unsigned*>(base+(row+8)*128+off):0;
    unsigned a2=valid0?*reinterpret_cast<const unsigned*>(base+row*128+off+16):0;
    unsigned a3=valid1?*reinterpret_cast<const unsigned*>(base+(row+8)*128+off+16):0;
    #endif
    unsigned b0=0,b1=0;
    if(row<4){
     const int8_t* qbase=qc+(qh*4+row)*128;
     b0=*reinterpret_cast<const unsigned*>(qbase+off);
     b1=*reinterpret_cast<const unsigned*>(qbase+off+16);
    }
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c0),"+r"(c1),"+r"(c2),"+r"(c3)
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
   }
   if(sub<2){
    constexpr float inv_sqrt_d=.08838834764831845f;
    float q0=__half2float(qs[qh*4+sub*2]),q1=__half2float(qs[qh*4+sub*2+1]);
    int token=page*16+row,x=warp*16+row;
    float s0=!appending||token<N-1?__half2float(ks[h*C+token]):0;
    float s1=!appending||token+8<N-1?__half2float(ks[h*C+token+8]):0;
    lg[sub*2][x]=token<N?float(c0)*s0*q0*inv_sqrt_d:-INFINITY;
    lg[sub*2+1][x]=token<N?float(c1)*s0*q1*inv_sqrt_d:-INFINITY;
    lg[sub*2][x+8]=token+8<N?float(c2)*s1*q0*inv_sqrt_d:-INFINITY;
    lg[sub*2+1][x+8]=token+8<N?float(c3)*s1*q1*inv_sqrt_d:-INFINITY;
   }
  }else if(sub<2){
   const int x=warp*16+row;
   lg[sub*2][x]=lg[sub*2+1][x]=-INFINITY;
   lg[sub*2][x+8]=lg[sub*2+1][x+8]=-INFINITY;
  }
 }
}
