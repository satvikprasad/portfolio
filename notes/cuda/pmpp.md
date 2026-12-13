# Programming Massively Parallel Processors
## CUDA
All the threads launched collectively in a kernel is called a grid. In current CUDA systems, cards have global memory DRAM.
- `cudaMalloc()` allocates object in the device global memory, takes in 
    - address of a pointer,
    - size of allocated object in terms of bytes
- `cudaFree()` frees object from device global memory
- `cudaMemcpy()` memory data transfer
    - pointer to dst
    - pointer to src
    - number of bytes copied
    - type/direction of transfer

### kernels
Each grid is organized into thread blocks, which have threads, i.e., hierarchy:
```
grid -> thread blocks -> threads
```
All blocks are of the same size, and contain up to 1024 threads. Number of threads in a block is given by `blockDim`, and the block's index in the grid is given by `blockIdx`. Similarly, `threadIdx` gives the index of a thread within a block.

#### execution configuration parameters
When launching a kernel, you can give configuration parameters within `<<<>>>`. First configuration parameter gives the number of blocks, second specifies the number of threads.

```cuda
%%writefile vec_add.cu
#include <stdio.h>

/*
__host__: callable from host, executable from host
__global__: callable from host, executable from device
__device__: callable from device, executable on device
*/

__global__ 
void vecAddKernel(float *A_d, float *B_d, float *C_d, int n) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;

  if (i < n) {
    C_d[i] = A_d[i] + B_d[i];
  }
}

void vecAdd(float *A_h, float *B_h, float *C_h, int n) {
  int bytes = sizeof(float) * n;
  float *A_d, *B_d, *C_d;

  cudaMalloc((void **) &A_d, bytes);
  cudaMalloc((void **) &B_d, bytes);
  cudaMalloc((void **) &C_d, bytes);

  cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice);

  vecAddKernel<<<ceil(n / 256.0), 256>>>(A_d, B_d, C_d, n);

  cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost);

  cudaFree(A_d);
  cudaFree(B_d);
  cudaFree(C_d);
}

int main() {
  float A_h[4] = {2.5f, 5.f, 3.67f, 0.f};
  float B_h[4] = {5.f, 6.f, 1023.f, 123.f};
  float C_h[4];

  vecAdd(A_h, B_h, C_h, 4);

  for (int i = 0; i < 4; ++i) {
    printf("%f ", C_h[i]);
  }

  printf("\n");

  return 0;
}
```

## architecture
From a logical standpoint, a GPU is organized into an array of SMs (streaming multiprocessors). Each SM has several processing units called cores or streaming processors. Cores share control logic and memory resources within a SM. Each SM also has it's own on-chip memory.

When a kernel is called, the CUDA runtime launches a grid of threads that execute kernel code. Assigned to SMs on a block-by-block basis. All threads in a thread block are assigned to the same SM (SIMT).

To ensure that all blocks in a grid get executed, the runtime system maintains a list of blocks that need to execute and assigns new blocks to SMs when previously assigned blocks complete execution.

### synchronization
CUDA allows threads in the same block to coordinate their activities using `__syncthreads()`, which is a barrier synchronization function. A thread will be held at this point of the program until every thread in the same block reaches the barrier. If a `__syncthreads()` is present, it must be executed by all threads in a block.

Once a block has been assigned to an SM, it is divided into 32-thread units called warps, size of warps is implementation-specific. A warp is a unit of thread scheduling.  Blocks are partitioned into warps based on thread indices, contiguous with row-major layout. All threads in a warp are designed to execute in SIMD. Cost of control hardware is shared across many execution units.

#### control divergence
When threads within a warp take different control flow paths, the SIMD hardware will take multiple passes through these paths, one pass for each path. One pass will execute all threads that entered the first branch, and another pass will execute threads that entered the second.

Warps are executed out of order.

`thread_block -> shared mem`
`thread -> registers`

Avoid context switching latency by keeping duplicate register files for all threads that are scheduled in a thread slot.
