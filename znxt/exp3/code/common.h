#pragma once

#define BS 32
typedef void Kernel(const float *, const float *, float *, int);
extern Kernel baseline, unroll, reg1, reg4, ikj, blocking, combined;
