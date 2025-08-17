

template <typename T, bool isBGR>
__global__ void gpuTensorNorm(float2 scale, T *input, int iWidth,
                              float *output, int oWidth, int oHeight,
                              float multiplier, float min_value)
{
}