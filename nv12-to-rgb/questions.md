# LeetCode Style Question: CUDA NV12 to RGB Conversion

## Problem Description

You are implementing a CUDA kernel for converting NV12 video format to RGB colorspace. NV12 is a YUV 4:2:0 format where Y (luma) is full resolution and U/V (chroma) are subsampled by 2x2. Your task is to implement efficient GPU conversion with proper chroma interpolation.

## Requirements

Implement the following CUDA kernel and supporting functions:

### 1. YUV to RGB Colorspace Conversion
```cpp
template<typename T>
static inline __device__ T YUV2RGB(const uint3& yuvi)
```

**Input**:
- `yuvi`: YUV values where Y is 10-bit luma (0-1023), U/V are 10-bit chroma (-512 to +511)

**Output**:
- RGB values of type T (uchar3, uchar4, float3, or float4)

**Conversion Matrix** (ITU-R BT.709):
- R = Y + 1.402 × V
- G = Y - 0.344 × U - 0.714 × V  
- B = Y + 1.772 × U

**Operations**:
- Convert YUV to RGB using the conversion matrix
- Clamp values to [0, 255] range
- Handle different output types (3 or 4 channels)

### 2. NV12 to RGB Kernel
```cpp
template<typename T>
__global__ void NV12ToRGB(uint32_t* srcImage, size_t nSourcePitch,
                          T* dstImage, size_t nDestPitch,
                          uint32_t width, uint32_t height)
```

**Input**:
- `srcImage`: NV12 source image (Y plane + interleaved U/V plane)
- `nSourcePitch`: Source image pitch/stride
- `width`, `height`: Image dimensions

**Output**:
- `dstImage`: RGB output image
- `nDestPitch`: Destination image pitch

**Processing Requirements**:
- Process 2 pixels per thread for efficiency
- Handle Y plane (full resolution) and U/V plane (subsampled 2x2)
- Implement chroma interpolation for odd scanlines
- Use 32×8 thread blocks
- Handle border conditions properly

### 3. Chroma Interpolation Logic
For odd scanlines (y & 1), interpolate chroma values vertically:
```cpp
if (y & 1) {
    // Interpolate with next chroma row
    chromaCb = (chromaCb + next_row_chromaCb + 1) >> 1;
    chromaCr = (chromaCr + next_row_chromaCr + 1) >> 1;
}
```

### 4. Launch Wrapper
```cpp
template<typename T> 
static cudaError_t launchNV12ToRGB(void* srcDev, T* dstDev, 
                                   size_t width, size_t height, cudaStream_t stream)
```

**Operations**:
- Validate input parameters
- Calculate proper grid dimensions using `iDivUp`
- Launch kernel with appropriate thread block configuration
- Return CUDA error status

## Constraints

- Support output types: `uchar3`, `uchar4`, `float3`, `float4`
- Handle 10-bit YUV input values
- Implement proper chroma subsampling (4:2:0)
- Use 32×8 thread blocks for optimal performance
- Process 2 pixels per thread
- Handle edge cases and border conditions
- Ensure proper memory coalescing

## Example

**Input NV12**:
- Y plane: 2×2 luma values `[[100, 150], [200, 250]]`
- U plane: 1×1 chroma value `[[128]]` (subsampled)
- V plane: 1×1 chroma value `[[64]]` (subsampled)

**Expected RGB Output** (uchar3):
- Pixel (0,0): `(255, 100, 255)` - interpolated chroma
- Pixel (1,0): `(255, 150, 255)` - interpolated chroma  
- Pixel (0,1): `(255, 200, 255)` - direct chroma
- Pixel (1,1): `(255, 250, 255)` - direct chroma

## Key Challenges

1. **Chroma Subsampling**: U/V planes are 1/4 the size of Y plane
2. **Interpolation**: Odd scanlines need vertical chroma interpolation
3. **Bit Manipulation**: Extract 10-bit YUV components from packed data
4. **Memory Layout**: Handle different pitch values and memory alignment
5. **Performance**: Process 2 pixels per thread for optimal throughput

## Notes

- NV12 format: Y plane (full res) + interleaved U/V plane (half res)
- Chroma interpolation improves visual quality for odd scanlines
- 10-bit YUV provides better color precision than 8-bit
- Use bit shifting and masking for efficient component extraction
- Consider memory coalescing for optimal bandwidth utilization

## Difficulty: Hard

This problem tests understanding of:
- Video format specifications (NV12, YUV, RGB)
- CUDA kernel optimization
- Chroma subsampling and interpolation
- Bit manipulation and packing
- Memory layout and pitch handling
- Performance optimization techniques

---

## Supplemental Material: Understanding NV12 Format and Chroma Subsampling

### What is Chroma Subsampling?

**Chroma subsampling** means the **color information (U/V) is stored at lower resolution** than the brightness information (Y).

### NV12 Format Breakdown:

**Y (Luma) - Full Resolution**:
- **Every pixel** has a Y value
- **No data loss** - full spatial detail preserved
- **Represents brightness/grayscale** information

**U/V (Chroma) - Subsampled 2×2**:
- **Every 2×2 block** of pixels shares the same U/V values
- **U = Blue-Yellow** color component
- **V = Red-Green** color component
- **Data is "decimated"** (reduced) by factor of 4

### Visual Example:

```
Original 4×4 RGB Image:
┌─────────┬─────────┐
│ R1 G1 B1│ R2 G2 B2│
│ R3 G3 B3│ R4 G4 B4│
├─────────┼─────────┤
│ R5 G5 B5│ R6 G6 B6│
│ R7 G7 B7│ R8 G8 B8│
└─────────┴─────────┘

NV12 Storage:
Y Plane (4×4 - Full Resolution):
┌─────────┬─────────┐
│ Y1 Y2   │ Y3 Y4   │
│ Y5 Y6   │ Y7 Y8   │
├─────────┼─────────┤
│ Y9 Y10  │ Y11 Y12 │
│ Y13 Y14 │ Y15 Y16 │
└─────────┴─────────┘

U/V Plane (2×2 - Subsampled):
┌─────────┐
│ U1 V1   │  ← Shared by pixels 1,2,3,4
│ U2 V2   │  ← Shared by pixels 5,6,7,8
└─────────┘
```

### Why Process 2 Pixels Per Thread?

**1. Chroma Subsampling Efficiency**:
- **NV12 format**: Y (luma) is full resolution, but U/V (chroma) are **subsampled 2x2**
- Each 2×2 block of Y pixels shares the same U/V values
- Processing 2 pixels per thread means **both pixels can use the same chroma data**
- **No wasted chroma lookups** - perfect match for the data format

**2. Memory Bandwidth Optimization**:
- **Coalesced memory access**: Reading 2 consecutive pixels is more efficient than scattered reads
- **Cache utilization**: Better spatial locality in GPU cache
- **Reduced memory transactions**: Fewer overall memory operations

**3. Thread Utilization**:
- **Better occupancy**: More work per thread means fewer idle threads
- **Reduced context switching**: Higher compute-to-memory ratio
- **Balanced workload**: Matches the natural 2:1 ratio of luma to chroma data

### What "Subsampled" Means:

**1. Data Reduction**:
- **4 pixels** share **1 U/V pair**
- **75% less chroma data** than full resolution
- **File size reduction** without major quality loss

**2. Human Vision**:
- **Eyes are more sensitive to brightness** than color
- **Color can be blurred** without obvious quality degradation
- **Brightness needs full detail** to look sharp

**3. Memory Layout**:
- **Y plane**: `width × height` bytes
- **U/V plane**: `(width/2) × (height/2) × 2` bytes
- **Total**: `width × height × 1.5` bytes (vs 3 bytes for RGB)

### Why This Works:

**Chroma interpolation** reconstructs missing color data:
- **Even scanlines**: Use direct U/V values
- **Odd scanlines**: Interpolate between U/V rows for smoother color
- **Result**: Acceptable color quality with significant storage savings

This is why the kernel processes 2 pixels per thread - it perfectly matches the data layout where 2 pixels share chroma information.