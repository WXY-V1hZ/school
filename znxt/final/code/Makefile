CC = gcc
CFLAGS = -O3 -march=native -std=c11 -Wall -Wextra -ffp-contract=off
NV ?= $(abspath $(wildcard ../../exp4/.venv/lib/python*/site-packages/nvidia))
RT = $(NV)/cuda_nvrtc
all: cpu gpu
cpu: bench.c common.h combined.o scalar.o vector.o fma.o
	$(CC) $(CFLAGS) bench.c combined.o scalar.o vector.o fma.o -o $@
combined.o vector.o: common.h
scalar.o: combined.c common.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -Dcombined=scalar -c $< -o $@
fma.o: vector.c common.h
	$(CC) $(CFLAGS) -DUSE_FMA -c $< -o $@
gpu: bench.c gpu.h $(wildcard *.cu)
	$(CC) $(CFLAGS) -DUSE_GPU -I$(NV)/cuda_runtime/include -I$(RT)/include bench.c -o $@ -L$(RT)/lib -Wl,-rpath,$(RT)/lib -l:libnvrtc.so.12 -lcuda
.PHONY: all test
test: all
	cd .. && ./code/cpu && ./code/gpu
