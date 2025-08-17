#include <iostream>
#include <cuda_runtime.h>
#include "cudaUtility.h"

int main()
{
         // Initialize CUDA
         cudaError_t cudaStatus = cudaSetDevice(0);
         if (cudaStatus != cudaSuccess)
         {
                  std::cerr << "cudaSetDevice failed!" << std::endl;
                  return -1;
         }

         std::cout << "Tensor normalization test started..." << std::endl;

         // Your test code here

         return 0;
}