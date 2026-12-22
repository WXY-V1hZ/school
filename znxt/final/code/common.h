#pragma once
#define BS 32
typedef void Kernel(const float *, const float *, float *, int);
extern Kernel combined, scalar, avx2, avx2_fma;
