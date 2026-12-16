#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#include <c10/cuda/CUDAException.h>

template<int ITEMS,int ITER>
__global__ void initial_route_kernel(const int8_t* qc,const half* qs,const int8_t* kc,
 const half* ks,float* scores,int* pages,int* counter,int C,int N,int P,int stride,int selected,int recent){
 int h=blockIdx.x,rb=blockIdx.y,tid=threadIdx.x,lane=tid&31,warp=tid>>5,row=lane>>2,sub=lane&3;
 unsigned qb[8]={0};
 if(row<4){
  #pragma unroll
  for(int z=0;z<4;z++){
   const int8_t* q=qc+(h*4+row)*128+sub*4+z*32;
   qb[2*z]=*reinterpret_cast<const unsigned*>(q);qb[2*z+1]=*reinterpret_cast<const unsigned*>(q+16);
  }
 }
 #pragma unroll
 for(int it=0;it<ITER;it++){
  int page=rb*(4*ITER)+warp+it*4;
  if(page<P){
   int c0=0,c1=0,c2=0,c3=0;
   const int8_t* base=kc+(h*C+page*16)*128;
   #pragma unroll
   for(int z=0;z<4;z++){
    int off=sub*4+z*32;
    unsigned a0=*reinterpret_cast<const unsigned*>(base+row*128+off);
    unsigned a1=*reinterpret_cast<const unsigned*>(base+(row+8)*128+off);
    unsigned a2=*reinterpret_cast<const unsigned*>(base+row*128+off+16);
    unsigned a3=*reinterpret_cast<const unsigned*>(base+(row+8)*128+off+16);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
     : "+r"(c0),"+r"(c1),"+r"(c2),"+r"(c3)
     : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(qb[2*z]),"r"(qb[2*z+1]));
   }
   float best=-INFINITY;
   if(sub<2){
    constexpr float inv=.08838834764831845f;
    float q0=__half2float(qs[h*4+sub*2])*inv,q1=__half2float(qs[h*4+sub*2+1])*inv;
    int token=page*16+row;
    if(token<N){float sk=__half2float(ks[h*C+token]);best=fmaxf(float(c0)*sk*q0,float(c1)*sk*q1);}
    if(token+8<N){float sk=__half2float(ks[h*C+token+8]);best=fmaxf(best,fmaxf(float(c2)*sk*q0,float(c3)*sk*q1));}
   }
   for(int d=16;d;d>>=1)best=fmaxf(best,__shfl_down_sync(0xffffffff,best,d));
   if(lane==0)scores[h*stride+page]=(page==0||page>=recent)?1.e20f:best;
  }
 }
 __threadfence();__syncthreads();
 __shared__ int last;
 if(tid==0)last=atomicAdd(counter+h,1)==gridDim.y-1;
 __syncthreads();
 if(last){
  float key[ITEMS];int value[ITEMS];
  #pragma unroll
  for(int i=0;i<ITEMS;i++){int p=tid*ITEMS+i;key[i]=p<P?scores[h*stride+p]:-INFINITY;value[i]=p;}
  using Sort=cub::BlockRadixSort<float,128,ITEMS,int>;
  __shared__ typename Sort::TempStorage temp;
  // Full 32-bit stable ordering, as in v21's INT8 boundary initialization.
  Sort(temp).SortDescending(key,value);__syncthreads();
  #pragma unroll
  for(int i=0;i<ITEMS;i++){int rank=tid*ITEMS+i;if(rank<selected)pages[h*selected+rank]=value[i];}
  __syncthreads();if(tid==0)counter[h]=0;
 }
}

void initial_route(torch::Tensor qc,torch::Tensor qs,torch::Tensor kc,torch::Tensor ks,
 torch::Tensor joint,torch::Tensor out,torch::Tensor counter,int64_t n,int64_t selected,int64_t recent){
 int p=(n+15)/16;
 TORCH_CHECK(n>0&&p<=1024&&kc.size(1)>=p*16,"requires padded capacity for full 16-token page loads");
 TORCH_CHECK(qc.size(1)==4&&qc.size(2)==128&&selected<=p);
 auto stream=at::cuda::getCurrentCUDAStream();
 #define LAUNCH(I,T) initial_route_kernel<I,T><<<dim3(qc.size(0),(p+4*T-1)/(4*T)),128,0,stream>>>(qc.data_ptr<int8_t>(),(half*)qs.data_ptr(),kc.data_ptr<int8_t>(),(half*)ks.data_ptr(),joint.data_ptr<float>(),out.data_ptr<int>(),counter.data_ptr<int>(),kc.size(1),n,p,joint.stride(0),selected,n>recent?(n-recent)/16:0)
 if(p<=512){LAUNCH(4,2);}else{LAUNCH(8,4);}
 #undef LAUNCH
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
