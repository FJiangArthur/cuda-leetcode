#include <iostream>
#include <cuda_runtime.h>
#include "cudaYUV.h"

int main()
{
         // Initialize CUDA
         cudaError_t cudaStatus = cudaSetDevice(0);
         if (cudaStatus != cudaSuccess)
         {
                  std::cerr << "cudaSetDevice failed!" << std::endl;
                  return -1;
         }

         // Test parameters
         const size_t width = 1920;
         const size_t height = 1080;

         // Allocate memory
         void *srcDev;
         uchar3 *dstDev;

         cudaMalloc(&srcDev, width * height * 3 / 2); // NV12 size
         cudaMalloc(&dstDev, width * height * 3);     // RGB size

         // Test the conversion
         cudaError_t result = cudaNV12ToRGB(srcDev, dstDev, width, height);

         if (result == cudaSuccess)
         {
                  std::cout << "NV12 to RGB conversion successful!" << std::endl;
         }
         else
         {
                  std::cerr << "Conversion failed with error: " << cudaGetErrorString(result) << std::endl;
         }

         // Cleanup
         cudaFree(srcDev);
         cudaFree(dstDev);

         return 0;
}