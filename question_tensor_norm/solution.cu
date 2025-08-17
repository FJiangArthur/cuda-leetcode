/*
 * CUDA Tensor Preprocessing Kernels
 * 
 * This file implements three CUDA kernels for neural network image preprocessing:
 * 1. Mean subtraction
 * 2. Normalization  
 * 3. Combined normalization + mean subtraction + standard deviation
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// CUDA utility for integer division with ceiling
inline __device__ __host__ int iDivUp(int a, int b) { 
    return (a % b != 0) ? (a / b + 1) : (a / b); 
}

// Mean Subtraction Kernel
template<typename T, bool isBGR>
__global__ void gpuTensorMean(float2 scale, T* input, int iWidth, 
                              float* output, int oWidth, int oHeight, float3 mean_value)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= oWidth || y >= oHeight)
        return;

    const int n = oWidth * oHeight;
    const int m = y * oWidth + x;

    // Scale input coordinates
    const int dx = (int)((float)x * scale.x);
    const int dy = (int)((float)y * scale.y);

    // Get input pixel
    const T px = input[dy * iWidth + dx];

    // Handle BGR vs RGB color order
    const float3 rgb = isBGR ? make_float3(px.z, px.y, px.x)
                              : make_float3(px.x, px.y, px.z);
    
    // Subtract mean and store in interleaved channel format
    output[n * 0 + m] = rgb.x - mean_value.x;  // R channel
    output[n * 1 + m] = rgb.y - mean_value.y;  // G channel
    output[n * 2 + m] = rgb.z - mean_value.z;  // B channel
}

// Normalization Kernel
template<typename T, bool isBGR>
__global__ void gpuTensorNorm(float2 scale, T* input, int iWidth,
                              float* output, int oWidth, int oHeight, 
                              float multiplier, float min_value)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= oWidth || y >= oHeight)
        return;

    const int n = oWidth * oHeight;
    const int m = y * oWidth + x;

    // Scale input coordinates
    const int dx = (int)((float)x * scale.x);
    const int dy = (int)((float)y * scale.y);

    // Get input pixel
    const T px = input[dy * iWidth + dx];

    // Handle BGR vs RGB color order
    const float3 rgb = isBGR ? make_float3(px.z, px.y, px.x)
                              : make_float3(px.x, px.y, px.z);
    
    // Apply normalization: output = input * multiplier + min_value
    output[n * 0 + m] = rgb.x * multiplier + min_value;  // R channel
    output[n * 1 + m] = rgb.y * multiplier + min_value;  // G channel
    output[n * 2 + m] = rgb.z * multiplier + min_value;  // B channel
}

// Combined Normalization + Mean Subtraction + Standard Deviation Kernel
template<typename T, bool isBGR>
__global__ void gpuTensorNormMean(T* input, int iWidth, float* output, 
                                  int oWidth, int oHeight, int stride, float2 scale,
                                  float multiplier, float min_value, 
                                  const float3 mean, const float3 stdDev)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= oWidth || y >= oHeight)
        return;

    const int m = y * oWidth + x;
    
    // Scale input coordinates
    const int dx = (int)((float)x * scale.x);
    const int dy = (int)((float)y * scale.y);

    // Get input pixel
    const T px = input[dy * iWidth + dx];

    // Handle BGR vs RGB color order
    const float3 rgb = isBGR ? make_float3(px.z, px.y, px.x)
                              : make_float3(px.x, px.y, px.z);
    
    // Combined operation: ((input * multiplier + min_value) - mean) / stdDev
    output[stride * 0 + m] = ((rgb.x * multiplier + min_value) - mean.x) / stdDev.x;  // R
    output[stride * 1 + m] = ((rgb.y * multiplier + min_value) - mean.y) / stdDev.y;  // G
    output[stride * 2 + m] = ((rgb.z * multiplier + min_value) - mean.z) / stdDev.z;  // B
}

// Launch wrapper for Mean Subtraction
template<bool isBGR>
cudaError_t launchTensorMean(void* input, int format, size_t inputWidth, size_t inputHeight,
                             float* output, size_t outputWidth, size_t outputHeight, 
                             const float3& mean_value, cudaStream_t stream)
{
    if (!input || !output)
        return cudaErrorInvalidDevicePointer;

    if (inputWidth == 0 || outputWidth == 0 || inputHeight == 0 || outputHeight == 0)
        return cudaErrorInvalidValue;

    const float2 scale = make_float2(float(inputWidth) / float(outputWidth),
                                    float(inputHeight) / float(outputHeight));

    // Launch kernel with 8x8 thread blocks
    const dim3 blockDim(8, 8);
    const dim3 gridDim(iDivUp(outputWidth, blockDim.x), iDivUp(outputHeight, blockDim.y));

    // Launch appropriate kernel based on format
    if (format == 0)  // IMAGE_RGB8
        gpuTensorMean<uchar3, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (uchar3*)input, inputWidth, output, outputWidth, outputHeight, mean_value);
    else if (format == 1)  // IMAGE_RGBA8
        gpuTensorMean<uchar4, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (uchar4*)input, inputWidth, output, outputWidth, outputHeight, mean_value);
    else if (format == 2)  // IMAGE_RGB32F
        gpuTensorMean<float3, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (float3*)input, inputWidth, output, outputWidth, outputHeight, mean_value);
    else if (format == 3)  // IMAGE_RGBA32F
        gpuTensorMean<float4, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (float4*)input, inputWidth, output, outputWidth, outputHeight, mean_value);
    else
        return cudaErrorInvalidValue;

    return cudaGetLastError();
}

// Launch wrapper for Normalization
template<bool isBGR>
cudaError_t launchTensorNorm(void* input, int format, size_t inputWidth, size_t inputHeight,
                             float* output, size_t outputWidth, size_t outputHeight, 
                             const float2& range, cudaStream_t stream)
{
    if (!input || !output)
        return cudaErrorInvalidDevicePointer;

    if (inputWidth == 0 || outputWidth == 0 || inputHeight == 0 || outputHeight == 0)
        return cudaErrorInvalidValue;

    const float2 scale = make_float2(float(inputWidth) / float(outputWidth),
                                    float(inputHeight) / float(outputHeight));

    const float multiplier = (range.y - range.x) / 255.0f;
    
    // Launch kernel with 8x8 thread blocks
    const dim3 blockDim(8, 8);
    const dim3 gridDim(iDivUp(outputWidth, blockDim.x), iDivUp(outputHeight, blockDim.y));

    // Launch appropriate kernel based on format
    if (format == 0)  // IMAGE_RGB8
        gpuTensorNorm<uchar3, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (uchar3*)input, inputWidth, output, outputWidth, outputHeight, multiplier, range.x);
    else if (format == 1)  // IMAGE_RGBA8
        gpuTensorNorm<uchar4, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (uchar4*)input, inputWidth, output, outputWidth, outputHeight, multiplier, range.x);
    else if (format == 2)  // IMAGE_RGB32F
        gpuTensorNorm<float3, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (float3*)input, inputWidth, output, outputWidth, outputHeight, multiplier, range.x);
    else if (format == 3)  // IMAGE_RGBA32F
        gpuTensorNorm<float4, isBGR><<<gridDim, blockDim, 0, stream>>>
            (scale, (float4*)input, inputWidth, output, outputWidth, outputHeight, multiplier, range.x);
    else
        return cudaErrorInvalidValue;

    return cudaGetLastError();
}

// Launch wrapper for Combined Operation
template<bool isBGR>
cudaError_t launchTensorNormMean(void* input, int format, size_t inputWidth, size_t inputHeight,
                                 float* output, size_t outputWidth, size_t outputHeight, 
                                 const float2& range, const float3& mean, const float3& stdDev,
                                 cudaStream_t stream, size_t channelStride)
{
    if (!input || !output)
        return cudaErrorInvalidDevicePointer;

    if (inputWidth == 0 || outputWidth == 0 || inputHeight == 0 || outputHeight == 0)
        return cudaErrorInvalidValue;

    if (channelStride == 0)
        channelStride = outputWidth * outputHeight;

    const float2 scale = make_float2(float(inputWidth) / float(outputWidth),
                                    float(inputHeight) / float(outputHeight));

    const float multiplier = (range.y - range.x) / 255.0f;
    
    // Launch kernel with 8x8 thread blocks
    const dim3 blockDim(8, 8);
    const dim3 gridDim(iDivUp(outputWidth, blockDim.x), iDivUp(outputHeight, blockDim.y));

    // Launch appropriate kernel based on format
    if (format == 0)  // IMAGE_RGB8
        gpuTensorNormMean<uchar3, isBGR><<<gridDim, blockDim, 0, stream>>>
            ((uchar3*)input, inputWidth, output, outputWidth, outputHeight, channelStride, 
             scale, multiplier, range.x, mean, stdDev);
    else if (format == 1)  // IMAGE_RGBA8
        gpuTensorNormMean<uchar4, isBGR><<<gridDim, blockDim, 0, stream>>>
            ((uchar4*)input, inputWidth, output, outputWidth, outputHeight, channelStride, 
             scale, multiplier, range.x, mean, stdDev);
    else if (format == 2)  // IMAGE_RGB32F
        gpuTensorNormMean<float3, isBGR><<<gridDim, blockDim, 0, stream>>>
            ((float3*)input, inputWidth, output, outputWidth, outputHeight, channelStride, 
             scale, multiplier, range.x, mean, stdDev);
    else if (format == 3)  // IMAGE_RGBA32F
        gpuTensorNormMean<float4, isBGR><<<gridDim, blockDim, 0, stream>>>
            ((float4*)input, inputWidth, output, outputWidth, outputHeight, channelStride, 
             scale, multiplier, range.x, mean, stdDev);
    else
        return cudaErrorInvalidValue;

    return cudaGetLastError();
}

// Public API functions
extern "C" {

// Mean subtraction functions
cudaError_t cudaTensorMeanRGB(void* input, int format, size_t inputWidth, size_t inputHeight,
                              float* output, size_t outputWidth, size_t outputHeight, 
                              const float3& mean_value, cudaStream_t stream)
{
    return launchTensorMean<false>(input, format, inputWidth, inputHeight, 
                                   output, outputWidth, outputHeight, mean_value, stream);
}

cudaError_t cudaTensorMeanBGR(void* input, int format, size_t inputWidth, size_t inputHeight,
                              float* output, size_t outputWidth, size_t outputHeight, 
                              const float3& mean_value, cudaStream_t stream)
{
    return launchTensorMean<true>(input, format, inputWidth, inputHeight, 
                                  output, outputWidth, outputHeight, mean_value, stream);
}

// Normalization functions
cudaError_t cudaTensorNormRGB(void* input, int format, size_t inputWidth, size_t inputHeight,
                              float* output, size_t outputWidth, size_t outputHeight,
                              const float2& range, cudaStream_t stream)
{
    return launchTensorNorm<false>(input, format, inputWidth, inputHeight, 
                                   output, outputWidth, outputHeight, range, stream);
}

cudaError_t cudaTensorNormBGR(void* input, int format, size_t inputWidth, size_t inputHeight,
                              float* output, size_t outputWidth, size_t outputHeight,
                              const float2& range, cudaStream_t stream)
{
    return launchTensorNorm<true>(input, format, inputWidth, inputHeight, 
                                  output, outputWidth, outputHeight, range, stream);
}

// Combined functions
cudaError_t cudaTensorNormMeanRGB(void* input, int format, size_t inputWidth, size_t inputHeight,
                                  float* output, size_t outputWidth, size_t outputHeight, 
                                  const float2& range, const float3& mean, const float3& stdDev,
                                  cudaStream_t stream, size_t channelStride)
{
    return launchTensorNormMean<false>(input, format, inputWidth, inputHeight, 
                                       output, outputWidth, outputHeight, range, mean, stdDev, 
                                       stream, channelStride);
}

cudaError_t cudaTensorNormMeanBGR(void* input, int format, size_t inputWidth, size_t inputHeight,
                                  float* output, size_t outputWidth, size_t outputHeight, 
                                  const float2& range, const float3& mean, const float3& stdDev,
                                  cudaStream_t stream, size_t channelStride)
{
    return launchTensorNormMean<true>(input, format, inputWidth, inputHeight, 
                                      output, outputWidth, outputHeight, range, mean, stdDev, 
                                      stream, channelStride);
}

} // extern "C"