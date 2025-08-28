/*
Shared memory enables cooperation between threads in a block. When multiple threads in a block use the same data from global memory, shared memory can be used to access the data from global memory only once. Shared memory can also be used to avoid uncoalesced memory accesses by loading and storing data in a coalesced pattern from global memory and then reordering it in shared memory. Aside from memory bank conflicts, there is no penalty for non-sequential or unaligned accesses by a warp in shared memory.

The use of shared memory is illustrated via the simple example of a matrix multiplication C = AB for the case with A of dimension Mxw, B of dimension wxN, and C of dimension MxN. To keep the kernels simple, M and N are multiples of 32, since the warp size (w) is 32 for current devices.

A natural decomposition of the problem is to use a block and tile size of wxw threads. Therefore, in terms of wxw tiles, A is a column matrix, B is a row matrix, and C is their outer product; see Figure 11. A grid of N/w by M/w blocks is launched, where each thread block calculates the elements of a different tile in C from a single tile of A and a single tile of B.
*/
const static int TILE_DIM = 32;

// float a is input matrix with size M x w, b is input with size w x N;
// this is a unoptimized kernel that repeatedly access the same memory address continusously
__global__ void coalescedMultiply(float *a, float *b, float *c, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockIdx.x + threadIdx.y;

    float sum = 0.0f;

    for (int i{0}; i < TILE_DIM; i++)
    {
        sum += a[row * TILE_DIM + i] * b[i * N + col];
    }
    c[row * N + col] = sum;
}

// This is a waste of bandwidth since only 4-byte word out of 8 words in a 32-byte

/*
Optimized Solution:

Use shared memory to improve the global memory load effciency in matrix multiplication
*/

__global__ void coalescedMultiply(float *a, float *b, float *c, int N)
{
    __shared__ float aTile[TILE_DIM][TILE_DIM];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    aTile[threadIdx.y][threadIdx.x] = a[row * TILE_DIM + threadIdx.x];
    __syncwarp();

    for (int i = 0; i < TILE_DIM; i++)
    {
        sum += aTile[threadIdx.y * TILE_DIM][i]
    }
    c[row * N + col] = sum;
}

/*
Further Optimized Solution:
Imporve the tile B reading by loading the Tile B matrix into the shared memory

https://docs.nvidia.com/cuda/archive/11.6.2/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab__using-shared-memory-improve-global-memory-load-efficiency-matrix-multiplication
*/

__global__ void sharedABMultiply(float *a, float *b, float *c, int N)
{
    __shared__ float aTile[TILE_DIM][TILE_DIM];
    __shared__ float bTile[TILE_DIM][TILE_DIM];

    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    float sum = 0.0f;

    //
    aTile[threadIdx.y][threadIdx.x] = a[row * TILE_DIM + threadIdx.x];
    bTile[threadIdx.y][threadIdx.x] = b[threadIdx.y * N + col];
    __syncthreads();

    for (int i{0}; i < TILE_DIM; i++)
    {
        sum += aTile[threadIdx.y][i] * bTile[i][threadIdx.x];
    }

    c[row * N + col] = sum;
}
