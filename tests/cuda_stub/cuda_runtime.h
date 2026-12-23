#pragma once
// [dsv4-dspark-iq] Host-only stand-in for the CUDA headers, so that a CPU unit can include src/dsv4/dsv4.h (and
// gguf_iq.h) with plain g++ and no CUDA toolkit: the qualifiers expand to nothing and the few types dsv4.h names are
// plain structs. Only for tests that use the header's host code (no kernels, no CUDA calls). Used by
// tests/dspark_iq_unit.cpp and tests/dspark_args_unit.cpp (-Itests/cuda_stub).
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
typedef int cudaError_t;
enum { cudaSuccess = 0 };
inline const char* cudaGetErrorString(cudaError_t) { return "(cuda stub)"; }
inline const char* cudaGetErrorName(cudaError_t) { return "(cuda stub)"; }   // [dsv4-pf-band] (gpu_diag.h, the C API unit)
