// No inter-CTA dependency: each CTA derives its own Q8/Q4. Only work zero
// persists the new KV. Other CTAs read the current token from raw FP16 inputs.
__device__ __forceinline__ float append_max(float x){
 for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));return x;
}
__device__ __forceinline__ void inline_query(const half*q,int h,
 int8_t* codes,half* scales,int8_t* packed){
 int w=threadIdx.x>>5,lane=threadIdx.x&31;float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(q[(h*4+w)*128+lane+j*32]);m=fmaxf(m,fabsf(x[j]));}
 float s=fmaxf(append_max(m),1.e-8f)/127.f;
 #pragma unroll
 for(int j=0;j<4;j++){
  int d=lane+j*32,c=__float2int_rn(x[j]/s);codes[w*128+d]=c;
  int a=q4(c),b=__shfl_down_sync(0xffffffff,a,1);
  if(!(lane&1))packed[w*64+d/2]=(unsigned(a)&15)|((unsigned(b)&15)<<4);
 }
 if(lane==0)scales[w]=__float2half_rn(s);
 __syncthreads();
}
__device__ __forceinline__ void inline_persist(const half*k,const half*v,
 const int8_t*lq,const half*lqs,const int8_t*lq4,
 int8_t*qc,half*qs,int8_t*q4out,int8_t*kc,half*ks,int8_t*vc,half*vs,
 half*hot,int8_t*proxy,int h,int H,int C,int RC,int cap,int sink,int pos){
 int tid=threadIdx.x,w=tid>>5,lane=tid&31;
 for(int i=tid;i<512;i+=128)qc[h*512+i]=lq[i];
 for(int i=tid;i<256;i+=128)q4out[h*256+i]=lq4[i];
 if(tid<4)qs[h*4+tid]=lqs[tid];
 if(w>=2)return;
 const half*src=w==0?k:v;int8_t*code=w==0?kc:vc;half*scale=w==0?ks:vs;
 float x[4],m=0;
 #pragma unroll
 for(int j=0;j<4;j++){x[j]=__half2float(src[h*128+lane+j*32]);m=fmaxf(m,fabsf(x[j]));}
 float s=fmaxf(append_max(m),1.e-8f)/127.f;
 if(lane==0)scale[h*C+pos]=__float2half_rn(s);
 int slot=pos<sink?pos:sink+(pos-sink)%(cap-sink);
 #pragma unroll
 for(int j=0;j<4;j++){
  int d=lane+j*32,c=__float2int_rn(x[j]/s);
  code[(h*C+pos)*128+d]=c;hot[((w*H+h)*cap+slot)*128+d]=src[h*128+d];
  if(w==0){int a=q4(c),b=__shfl_down_sync(0xffffffff,a,1);
   if(!(lane&1))proxy[(h*RC+pos)*64+d/2]=(unsigned(a)&15)|((unsigned(b)&15)<<4);}
 }
}
