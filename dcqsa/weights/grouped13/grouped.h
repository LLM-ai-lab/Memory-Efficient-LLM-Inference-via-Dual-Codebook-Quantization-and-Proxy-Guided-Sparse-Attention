#pragma once
#include <cuda_runtime_api.h>
struct DeviceGroup {
  const unsigned* w[3];
  const unsigned* r[3];
  const void* table[3];
  const signed char* di[3];
  const signed char* dout[3];
};
void grouped_mma(DeviceGroup,const void*,void*,int,int,int,int,int,cudaStream_t);
void grouped_cuda(DeviceGroup,const void*,void*,void*,void*,int,int,int,int,int,int,bool,int,cudaStream_t);
