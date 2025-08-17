# LeetCode Style Question: CUDA Tensor Preprocessing

## Problem Description

You are implementing a CUDA kernel for neural network image preprocessing. Given an input image tensor and preprocessing parameters, you need to implement three different preprocessing operations:

1. **Mean Subtraction**: Subtract mean values from each channel
2. **Normalization**: Scale pixel values to a target range  
3. **Combined Operation**: Both normalization and mean subtraction with standard deviation

## Requirements

Implement the following CUDA kernel functions:

### 1. Mean Subtraction Kernel
```cpp
template<typename T, bool isBGR>
__global__ void gpuTensorMean(float2 scale, T* input, int iWidth, 
                              float* output, int oWidth, int oHeight, float3 mean_value)
```

**Input**:
- `scale`: Scaling factors for resizing (input/output dimensions)
- `input`: Input image tensor of type T (uchar3, uchar4, float3, or float4)
- `iWidth`: Input image width
- `oWidth`, `oHeight`: Output dimensions
- `mean_value`: Mean values to subtract from each channel (RGB)

**Output**:
- `output`: Preprocessed tensor with mean subtracted
- Output format: `[R-channel, G-channel, B-channel]` where each channel is `oWidth × oHeight`

**Operations**:
- Scale input coordinates using `scale` factors
- Handle BGR vs RGB color order based on `isBGR` template
- Subtract mean values from each channel
- Store result in interleaved channel format

### 2. Normalization Kernel
```cpp
template<typename T, bool isBGR>
__global__ void gpuTensorNorm(float2 scale, T* input, int iWidth,
                              float* output, int oWidth, int oHeight, 
                              float multiplier, float min_value)
```

**Input**:
- Same as above, plus:
- `multiplier`: Scaling factor for normalization
- `min_value`: Offset value to add after scaling

**Output**:
- `output`: Normalized tensor
- Formula: `output = input * multiplier + min_value`

### 3. Combined Kernel
```cpp
template<typename T, bool isBGR>
__global__ void gpuTensorNormMean(T* input, int iWidth, float* output, 
                                  int oWidth, int oHeight, int stride, float2 scale,
                                  float multiplier, float min_value, 
                                  const float3 mean, const float3 stdDev)
```

**Input**:
- Same as above, plus:
- `stride`: Channel stride for output tensor
- `stdDev`: Standard deviation values for each channel

**Output**:
- `output`: Combined preprocessing result
- Formula: `output = ((input * multiplier + min_value) - mean) / stdDev`

## Constraints

- Input image formats: `IMAGE_RGB8`, `IMAGE_RGBA8`, `IMAGE_RGB32F`, `IMAGE_RGBA32F`
- Support both RGB and BGR color orders
- Handle coordinate scaling for resizing
- Use 8×8 thread blocks
- Ensure thread safety and proper boundary checking
- Output tensor uses interleaved channel format: `[R0, R1, ..., G0, G1, ..., B0, B1, ...]`

## Example

**Input**:
- Image: 2×2 RGB8 image with values `[[(255,128,64), (128,64,32)], [(64,32,16), (32,16,8)]]`
- Mean: `(127.5, 64.0, 32.0)`
- Output size: 2×2

**Expected Output** (mean subtraction):
- R-channel: `[127.5, 0.5, -63.5, -95.5]`
- G-channel: `[64.0, 0.0, -32.0, -48.0]`  
- B-channel: `[32.0, 0.0, -16.0, -24.0]`

## Notes

- Use CUDA built-in types: `uchar3`, `uchar4`, `float3`, `float4`
- Handle edge cases where input/output dimensions don't match
- Ensure proper memory coalescing for optimal performance
- The `scale` parameter handles cases where input and output dimensions differ

## Difficulty: Hard

This problem tests understanding of:
- CUDA kernel programming
- Template metaprogramming
- Image processing algorithms
- Memory layout and coalescing
- Multi-channel tensor operations