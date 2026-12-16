// Experimental Tensor-Core attention, preserving support and routing.
// FP16/INT8 MMA fragment layouts: NVIDIA PTX ISA 11.8, section 9.7.13.4.
// Accumulation ordering differs from v21: task-quality validation is required.
__device__ __forceinline__ unsigned pack_halves(half a,half b){
 return unsigned(__half_as_ushort(a))|(unsigned(__half_as_ushort(b))<<16);
}
// INT8 -> FP16 is exact. Bias the signed bytes into [0,255], embed them in
// FP16 mantissas around 1024, then subtract 1152 using packed half arithmetic.
// This avoids four separate integer -> FP32 -> FP16 conversion chains.
__device__ __forceinline__ void signed_bytes_to_half2(unsigned v,half2&a,half2&b){
 #ifdef DCOSA_BYTE_HALF
 unsigned shifted=v^0x80808080u;
 unsigned ab=__byte_perm(shifted,0x64646464u,0x4140);
 unsigned cd=__byte_perm(shifted,0x64646464u,0x4342);
 asm("sub.f16x2 %0,%0,%1;":"+r"(ab):"r"(0x64806480u));
 asm("sub.f16x2 %0,%0,%1;":"+r"(cd):"r"(0x64806480u));
 a=*reinterpret_cast<const half2*>(&ab);b=*reinterpret_cast<const half2*>(&cd);
 #else
 a=__floats2half2_rn(float(int8_t(v)),float(int8_t(v>>8)));
 b=__floats2half2_rn(float(int8_t(v>>16)),float(int8_t(v>>24)));
 #endif
}
__device__ __forceinline__ int pn_offset(int h,int t,int g,int d,int nt){
 #ifdef DCOSA_TILED_NUMERATOR
 return (((h*4+g)*4+(d>>5))*nt+t)*32+(d&31);
 #else
 return ((h*nt+t)*4+g)*128+d;
 #endif
}
template<int TILE>
__device__ __forceinline__ void tensor_hot_qk(const half* q,const half* hot,
 const int* slots,float (*lg)[TILE],int h,int cap,const int*tokens,int N,const half*rawk){
 int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=lane>>2,sub=lane&3;
 if(warp<TILE/16){
  int x=warp*16+row,s0=slots[x],s1=slots[x+8];
  if(__any_sync(0xffffffff,s0>=0||s1>=0)){
   float c0=0,c1=0,c2=0,c3=0;
   #pragma unroll
   for(int z=0;z<8;z++){
    int off=z*16+sub*2;
    unsigned a0=0,a1=0,a2=0,a3=0,b0=0,b1=0;
    if(s0>=0){const half* p=rawk&&tokens[x]==N-1?rawk+h*128+off:hot+(h*cap+s0)*128+off;a0=*reinterpret_cast<const unsigned*>(p);a2=*reinterpret_cast<const unsigned*>(p+8);}
    if(s1>=0){const half* p=rawk&&tokens[x+8]==N-1?rawk+h*128+off:hot+(h*cap+s1)*128+off;a1=*reinterpret_cast<const unsigned*>(p);a3=*reinterpret_cast<const unsigned*>(p+8);}
    if(row<4){const half* p=q+(h*4+row)*128+off;b0=*reinterpret_cast<const unsigned*>(p);b1=*reinterpret_cast<const unsigned*>(p+8);}
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
     : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
     : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
   }
   if(sub<2){
    constexpr float s=.08838834764831845f;
    if(s0>=0){lg[sub*2][x]=c0*s;lg[sub*2+1][x]=c1*s;}
    if(s1>=0){lg[sub*2][x+8]=c2*s;lg[sub*2+1][x+8]=c3*s;}
   }
  }
 }
}

template<int TILE>
__device__ __forceinline__ void tensor_pv(const int8_t* vc,const half* hot,
 const int* tokens,const int* slots,const float (*wt)[TILE],float*pn,
 int h,int H,int C,int N,int cap,int NT,int work,half* reuse_weights,half* reuse_values,const half*rawv,const int8_t*staged){
 using namespace nvcuda;
 constexpr int WS=TILE+8,VS=136;
 #if defined(DCOSA_STAGE_ROUTE) || defined(DCOSA_COUNT_SORT)
 half* values=reuse_values;
 #elif defined(DCOSA_STREAM_PV)
 __shared__ __align__(32) half values[16*VS];
 #else
 __shared__ __align__(32) half values[TILE*VS];
 #endif
 #ifdef DCOSA_DIRECT_PV
 half* weights=reuse_weights;
 #else
 __shared__ __align__(32) half weights[16*WS];
 __shared__ __align__(32) float result[4][16*16];
 #endif
 int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 #ifdef DCOSA_COMPACT_PV
 constexpr int weight_rows=4;
 #else
 constexpr int weight_rows=16;
 #endif
 for(int i=tid;i<weight_rows*TILE;i+=128){int g=i/TILE,x=i%TILE;weights[g*WS+x]=__float2half_rn(g<4?wt[g][x]:0.f);}
 #ifdef DCOSA_STREAM_PV
 wmma::fragment<wmma::accumulator,16,16,16,float> c0,c1;
 wmma::fill_fragment(c0,0.f);wmma::fill_fragment(c1,0.f);
 __syncthreads();
 #pragma unroll
 for(int offset=0;offset<TILE;offset+=16){
  for(int xx=warp;xx<16;xx+=4){
   int x=offset+xx,d=lane*4,token=tokens[x],slot=slots[x];
   half2 a=__float2half2_rn(0),b=a;
   if(token<N){
    if(slot>=0){const half2*src=reinterpret_cast<const half2*>(rawv&&token==N-1?rawv+h*128+d:hot+((H+h)*cap+slot)*128+d);a=src[0];b=src[1];}
    else{
     #ifdef DCOSA_TC_STAGED_V
     unsigned v=*reinterpret_cast<const unsigned*>(staged+x*128+d);
     #else
     unsigned v=*reinterpret_cast<const unsigned*>(vc+(h*C+token)*128+d);
     #endif
     signed_bytes_to_half2(v,a,b);}
   }
   half2*dst=reinterpret_cast<half2*>(values+xx*VS+d);dst[0]=a;dst[1]=b;
  }
  __syncthreads();
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b0,b1;
  wmma::load_matrix_sync(af,weights+offset,WS);
  wmma::load_matrix_sync(b0,values+warp*32,VS);
  wmma::load_matrix_sync(b1,values+warp*32+16,VS);
  wmma::mma_sync(c0,af,b0,c0);wmma::mma_sync(c1,af,b1,c1);
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<8;i++){
  int g=(lane>>2)+((i>>1)&1)*8,d=warp*32+(lane&3)*2+(i&1)+(i>>2)*8;
  if(g<4){pn[pn_offset(h,work,g,d,NT)]=c0.x[i];pn[pn_offset(h,work,g,d+16,NT)]=c1.x[i];}
 }
 #else
 for(int x=warp;x<TILE;x+=4){
  int d=lane*4,token=tokens[x],slot=slots[x];
  half2 a=__float2half2_rn(0),b=a;
  if(token<N){
   #ifdef ABL_FP16
   const half2* src=reinterpret_cast<const half2*>(reinterpret_cast<const half*>(vc)+(h*C+token)*128+d);a=src[0];b=src[1];
   #else
   if(slot>=0){
    const half2* src=reinterpret_cast<const half2*>(rawv&&token==N-1?rawv+h*128+d:hot+((H+h)*cap+slot)*128+d);a=src[0];b=src[1];
   }else{
    #ifdef DCOSA_TC_STAGED_V
    unsigned v=*reinterpret_cast<const unsigned*>(staged+x*128+d);
    #else
    unsigned v=*reinterpret_cast<const unsigned*>(vc+(h*C+token)*128+d);
    #endif
    signed_bytes_to_half2(v,a,b);
   }
   #endif
  }
  half2* dst=reinterpret_cast<half2*>(values+x*VS+d);dst[0]=a;dst[1]=b;
 }
 __syncthreads();
 #ifdef DCOSA_COMPACT_PV
 // V^T [16,T] times P^T [T,8]: only four query columns are live.
 // This halves the padded Tensor Core work relative to 16x16 WMMA.
 const int row=lane>>2,sub=lane&3;
 #pragma unroll
 for(int part=0;part<2;part++){
  int d=warp*32+part*16+row;float c0=0,c1=0,c2=0,c3=0;
  #pragma unroll
  for(int k=0;k<TILE;k+=16){
   int off=k+sub*2;
   unsigned a0=pack_halves(values[off*VS+d],values[(off+1)*VS+d]);
   unsigned a1=pack_halves(values[off*VS+d+8],values[(off+1)*VS+d+8]);
   unsigned a2=pack_halves(values[(off+8)*VS+d],values[(off+9)*VS+d]);
   unsigned a3=pack_halves(values[(off+8)*VS+d+8],values[(off+9)*VS+d+8]);
   unsigned b0=0,b1=0;
   if(row<4){b0=*reinterpret_cast<const unsigned*>(weights+row*WS+off);b1=*reinterpret_cast<const unsigned*>(weights+row*WS+off+8);}
   asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
    :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  if(sub<2){
   pn[pn_offset(h,work,sub*2,d,NT)]=c0;pn[pn_offset(h,work,sub*2+1,d,NT)]=c1;
   pn[pn_offset(h,work,sub*2,d+8,NT)]=c2;pn[pn_offset(h,work,sub*2+1,d+8,NT)]=c3;
  }
 }
 #else
 #pragma unroll
 for(int part=0;part<2;part++){
  int col=warp*32+part*16;
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
  wmma::fragment<wmma::accumulator,16,16,16,float> cf;wmma::fill_fragment(cf,0.f);
  #pragma unroll
  for(int k=0;k<TILE;k+=16){wmma::load_matrix_sync(af,weights+k,WS);wmma::load_matrix_sync(bf,values+k*VS+col,VS);wmma::mma_sync(cf,af,bf,cf);}
  #ifdef DCOSA_DIRECT_PV
  #pragma unroll
  for(int i=0;i<8;i++){
   int g=(lane>>2)+((i>>1)&1)*8,d=col+(lane&3)*2+(i&1)+(i>>2)*8;
   if(g<4)pn[pn_offset(h,work,g,d,NT)]=cf.x[i];
  }
  #else
  wmma::store_matrix_sync(result[warp],cf,16,wmma::mem_row_major);__syncwarp();
  for(int i=lane;i<64;i+=32){int g=i/16,d=col+i%16;pn[pn_offset(h,work,g,d,NT)]=result[warp][i];}
  __syncwarp();
  #endif
 }
 #endif // compact PV
 #endif
}
