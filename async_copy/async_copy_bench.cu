// async_copy_bench.cu
// Benchmark synchronous vs. async (cp.async) global->shared copies using a ring buffer.
// Requires CUDA 11+ and SM80+ for async path. Synchronous path runs everywhere.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <iostream>
#include <iomanip>

#if __has_include(<cuda_pipeline.h>)
#include <cuda_pipeline.h>
#elif __has_include(<cuda_pipeline_primitives.h>)
#include <cuda_pipeline_primitives.h>
#else
// Older CUDA may still compile if you only use the sync benchmark.
// We'll gate usage at compile and runtime.
#endif

#define CUDA_CHECK(x)                                                                                              \
         do                                                                                                        \
         {                                                                                                         \
                  cudaError_t err = (x);                                                                           \
                  if (err != cudaSuccess)                                                                          \
                  {                                                                                                \
                           fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
                           std::exit(1);                                                                           \
                  }                                                                                                \
         } while (0)

template<typename T>
    __global__ void pipeline_kernel_sync(const T *__restrict__ global,
                                         uint64_t *__restrict__ clocks, // size = gridDim.x
                                         size_t elems_per_thread,
                                         int stages)
{
         extern __shared__ unsigned char s[];
         T *shared = reinterpret_cast<T *>(s);

         const size_t tid = threadIdx.x;
         const size_t lane_stride = blockDim.x;
         const T *base = global + (size_t)blockIdx.x * elems_per_thread * lane_stride;

         __syncthreads();
         uint64_t start = clock64();

         // Ring buffer in shared memory to stay within smem capacity
         for (size_t i = 0; i < elems_per_thread; ++i)
         {
                  const size_t stage = i % (size_t)stages;
                  const size_t smem_idx = stage * lane_stride + tid;
                  shared[smem_idx] = base[i * lane_stride + tid];
         }

         __syncthreads();
         uint64_t end = clock64();

         if (tid == 0)
         {
                  clocks[blockIdx.x] = end - start;
         }
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
template<typename T>
    __global__ void pipeline_kernel_async(const T *__restrict__ global,
                                          uint64_t *__restrict__ clocks, // size = gridDim.x
                                          size_t elems_per_thread,
                                          int stages)
{
         extern __shared__ unsigned char s[];
         T *shared = reinterpret_cast<T *>(s);

         const size_t tid = threadIdx.x;
         const size_t lane_stride = blockDim.x;
         const T *base = global + (size_t)blockIdx.x * elems_per_thread * lane_stride;

         __syncthreads();
         uint64_t start = clock64();

         // Issue all async copies into ring buffer slots
         for (size_t i = 0; i < elems_per_thread; ++i)
         {
                  const size_t stage = i % (size_t)stages;
                  const size_t smem_idx = stage * lane_stride + tid;
                  // One T per thread per iteration
                  __pipeline_memcpy_async(&shared[smem_idx],
                                          &base[i * lane_stride + tid],
                                          sizeof(T));
         }
         __pipeline_commit();
         __pipeline_wait_prior(0); // wait for all prior async copies

         __syncthreads();
         uint64_t end = clock64();

         if (tid == 0)
         {
                  clocks[blockIdx.x] = end - start;
         }
}
#else
// Fallback stub to keep host code linkable on pre-SM80 builds.
template<typename T>
    __global__ void pipeline_kernel_async(const T *, uint64_t *, size_t, int) { /* no-op */ }
#endif

struct Args
{
         int blocks = 80;
         int threads = 256;
         int stages = 8;                         // ring buffer depth in shared memory
         size_t min_bytes = 512;                 // per block
         size_t max_bytes = 48ull * 1024 * 1024; // per block
         int repeats = 50;
};

static bool parse_int(const char *s, long long &out)
{
         char *end = nullptr;
         long long v = std::strtoll(s, &end, 10);
         if (!end || *end != '\0')
                  return false;
         out = v;
         return true;
}

static Args parse_args(int argc, char **argv)
{
         Args a;
         for (int i = 1; i < argc; i++)
         {
                  std::string k = argv[i];
                  auto need = [&](int i)
                  { if(i+1>=argc) {fprintf(stderr,"Missing value for %s\n",k.c_str()); std::exit(2);} return argv[i+1]; };
                  if (k == "--blocks")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.blocks = (int)v;
                           i++;
                  }
                  else if (k == "--threads")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.threads = (int)v;
                           i++;
                  }
                  else if (k == "--stages")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.stages = (int)v;
                           i++;
                  }
                  else if (k == "--min")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.min_bytes = (size_t)v;
                           i++;
                  }
                  else if (k == "--max")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.max_bytes = (size_t)v;
                           i++;
                  }
                  else if (k == "--repeats")
                  {
                           long long v;
                           if (!parse_int(need(i), v))
                                    exit(2);
                           a.repeats = (int)v;
                           i++;
                  }
                  else
                  {
                           fprintf(stderr, "Unknown arg: %s\n", k.c_str());
                           std::exit(2);
                  }
         }
         if (a.min_bytes < 512)
                  a.min_bytes = 512;
         if (a.max_bytes < a.min_bytes)
                  a.max_bytes = a.min_bytes;
         return a;
}

static bool device_supports_async()
{
         cudaDeviceProp p{};
         CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
         // Ampere+ (SM80+) supports cp.async
         return (p.major > 8) || (p.major == 8 && p.minor >= 0);
}

static size_t next_sizes(size_t prev)
{
         // Grow roughly x2 each step but keep some density: 512B, 1KB, 2KB, 4KB, 8KB,... (power-of-two)
         return prev << 1;
}

template<typename T> void set_max_dynamic_smem(size_t dyn_bytes_needed)
{
         // Opt-in to larger dynamic smem if device allows (e.g., ~100KB on A100)
         int dev = 0;
         cudaDeviceProp p{};
         CUDA_CHECK(cudaGetDevice(&dev));
         CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
         size_t limit = p.sharedMemPerBlockOptin;

         int value = (int)std::min(dyn_bytes_needed, limit);
         // Set for both kernels (template ensures unique symbols)
         (void)cudaFuncSetAttribute(pipeline_kernel_sync<T>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, value);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
         (void)cudaFuncSetAttribute(pipeline_kernel_async<T>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, value);
#endif
}

template<typename T> struct TypeName;
template<> struct TypeName<int>
{
         static const char *name() { return "int"; }
};
template<> struct TypeName<int2>
{
         static const char *name() { return "int2"; }
};
template<> struct TypeName<int4>
{
         static const char *name() { return "int4"; }
};

template<typename T> void run_one_type(const Args &a, bool have_async)
{
         const int blocks = a.blocks;
         const int threads = a.threads;
         const int stages = a.stages;

         // sanity: required dynamic smem per block
         size_t dyn_smem = (size_t)stages * (size_t)threads * sizeof(T);
         set_max_dynamic_smem<T>(dyn_smem);

         printf("\n=== Element %s (size %zu B) | blocks=%d threads=%d stages=%d ===\n",
                TypeName<T>::name(), sizeof(T), blocks, threads, stages);
         printf("%12s %12s  |  %10s  %10s  |  %10s  %10s  |  %7s  %12s  %12s\n",
                "bytes/block", "elems/thr", "sync_ms", "async_ms", "sync_GB/s", "async_GB/s", "speedup", "sync_cycles", "async_cycles");
         printf("----------------------------------------------------------------------------------------------------------------------\n");

         for (size_t bytes = a.min_bytes; bytes <= a.max_bytes; bytes = next_sizes(bytes))
         {
                  // elems per thread for this target bytes/block
                  size_t elems_per_thread = bytes / (size_t(threads) * sizeof(T));
                  if (elems_per_thread == 0)
                           elems_per_thread = 1;

                  // Total bytes across grid:
                  size_t total_elems = (size_t)blocks * elems_per_thread * (size_t)threads;
                  size_t total_bytes = total_elems * sizeof(T);

                  // Allocate input + clocks
                  T *d_in = nullptr;
                  uint64_t *d_clk_sync = nullptr;
                  uint64_t *d_clk_async = nullptr;

                  CUDA_CHECK(cudaMalloc(&d_in, total_bytes));
                  CUDA_CHECK(cudaMalloc(&d_clk_sync, blocks * sizeof(uint64_t)));
                  if (have_async)
                           CUDA_CHECK(cudaMalloc(&d_clk_async, blocks * sizeof(uint64_t)));

                  // Init input
                  CUDA_CHECK(cudaMemset(d_in, 0xA5, total_bytes));
                  CUDA_CHECK(cudaMemset(d_clk_sync, 0, blocks * sizeof(uint64_t)));
                  if (have_async)
                           CUDA_CHECK(cudaMemset(d_clk_async, 0, blocks * sizeof(uint64_t)));

                  // Warm-up
                  pipeline_kernel_sync<T><<<blocks, threads, dyn_smem>>>(d_in, d_clk_sync, elems_per_thread, stages);
                  CUDA_CHECK(cudaGetLastError());
                  CUDA_CHECK(cudaDeviceSynchronize());

                  if (have_async)
                  {
                           pipeline_kernel_async<T><<<blocks, threads, dyn_smem>>>(d_in, d_clk_async, elems_per_thread, stages);
                           CUDA_CHECK(cudaGetLastError());
                           CUDA_CHECK(cudaDeviceSynchronize());
                  }

                  // Timed runs
                  cudaEvent_t e0, e1;
                  CUDA_CHECK(cudaEventCreate(&e0));
                  CUDA_CHECK(cudaEventCreate(&e1));

                  // sync timing
                  CUDA_CHECK(cudaEventRecord(e0));
                  for (int r = 0; r < a.repeats; ++r)
                  {
                           pipeline_kernel_sync<T><<<blocks, threads, dyn_smem>>>(d_in, d_clk_sync, elems_per_thread, stages);
                  }
                  CUDA_CHECK(cudaEventRecord(e1));
                  CUDA_CHECK(cudaEventSynchronize(e1));
                  float ms_sync = 0.f;
                  CUDA_CHECK(cudaEventElapsedTime(&ms_sync, e0, e1));
                  ms_sync /= a.repeats;

                  // async timing (if supported)
                  float ms_async = NAN;
                  if (have_async)
                  {
                           CUDA_CHECK(cudaEventRecord(e0));
                           for (int r = 0; r < a.repeats; ++r)
                           {
                                    pipeline_kernel_async<T><<<blocks, threads, dyn_smem>>>(d_in, d_clk_async, elems_per_thread, stages);
                           }
                           CUDA_CHECK(cudaEventRecord(e1));
                           CUDA_CHECK(cudaEventSynchronize(e1));
                           CUDA_CHECK(cudaEventElapsedTime(&ms_async, e0, e1));
                           ms_async /= a.repeats;
                  }

                  // Read back clocks for average per block
                  std::vector<uint64_t> clk_sync(blocks, 0), clk_async(blocks, 0);
                  CUDA_CHECK(cudaMemcpy(clk_sync.data(), d_clk_sync, blocks * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                  uint64_t avg_sync_cycles = 0;
                  for (int i = 0; i < blocks; i++)
                           avg_sync_cycles += clk_sync[i];
                  if (blocks > 0)
                           avg_sync_cycles /= (uint64_t)blocks;

                  uint64_t avg_async_cycles = 0;
                  if (have_async)
                  {
                           CUDA_CHECK(cudaMemcpy(clk_async.data(), d_clk_async, blocks * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                           for (int i = 0; i < blocks; i++)
                                    avg_async_cycles += clk_async[i];
                           if (blocks > 0)
                                    avg_async_cycles /= (uint64_t)blocks;
                  }

                  // GB/s (each kernel copies total_bytes from global -> shared once)
                  double gb = double(total_bytes) / 1e9;
                  double gbs_sync = gb / (ms_sync / 1e3);
                  double gbs_async = have_async ? (gb / (ms_async / 1e3)) : NAN;
                  double speedup = have_async ? (ms_sync / ms_async) : NAN;

                  // Print row
                  std::cout << std::setw(12) << bytes
                            << std::setw(12) << elems_per_thread << "  |  "
                            << std::setw(10) << std::fixed << std::setprecision(3) << ms_sync << "  "
                            << std::setw(10) << (have_async ? std::to_string(ms_async) : std::string("-")) << "  |  "
                            << std::setw(10) << std::fixed << std::setprecision(2) << gbs_sync << "  "
                            << std::setw(10) << (have_async ? std::to_string(gbs_async) : std::string("-")) << "  |  "
                            << std::setw(7) << (have_async ? std::to_string(speedup) : std::string("-"))
                            << std::setw(12) << avg_sync_cycles
                            << std::setw(12) << (have_async ? std::to_string(avg_async_cycles) : std::string("-"))
                            << "\n";

                  CUDA_CHECK(cudaEventDestroy(e0));
                  CUDA_CHECK(cudaEventDestroy(e1));
                  CUDA_CHECK(cudaFree(d_in));
                  CUDA_CHECK(cudaFree(d_clk_sync));
                  if (have_async)
                           CUDA_CHECK(cudaFree(d_clk_async));
         }
}

int main(int argc, char **argv)
{
         Args a = parse_args(argc, argv);

         int dev = 0;
         CUDA_CHECK(cudaGetDevice(&dev));
         cudaDeviceProp p{};
         CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

         const bool have_async = device_supports_async();
         if (!have_async)
         {
                  fprintf(stderr, "Note: Device %s (SM %d.%d) does NOT support cp.async; async path will be skipped.\n",
                          p.name, p.major, p.minor);
         }

         // Sanity check: dynamic shared memory footprint
         size_t worst_smem = (size_t)a.stages * (size_t)a.threads * sizeof(int4); // worst of the three
         if (worst_smem > p.sharedMemPerBlockOptin)
         {
                  fprintf(stderr, "Warning: stages*threads*sizeof(int4)=%zu exceeds device opt-in smem (%zu). "
                                  "Reduce --stages or --threads.\n",
                          worst_smem, (size_t)p.sharedMemPerBlockOptin);
         }

         // Print banner
         printf("Device: %s (SM %d.%d)  Max dyn smem opt-in: %zu bytes  L2: %zu KiB\n",
                p.name, p.major, p.minor, (size_t)p.sharedMemPerBlockOptin, (size_t)p.l2CacheSize / 1024);

         run_one_type<int>(a, have_async);
         run_one_type<int2>(a, have_async);
         run_one_type<int4>(a, have_async);

         CUDA_CHECK(cudaDeviceSynchronize());
         return 0;
}