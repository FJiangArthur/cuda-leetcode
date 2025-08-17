#include <cuda_runtime.h> 
#include <iostream>
#include <vector> 
#include <cassert>

#define TPB 8 
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])

__global__ void block_sum(const float* a, float* out, int size){
         __shared__ float smem[TPB]; 

}