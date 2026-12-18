NV := $(wildcard ../.venv/lib/python*/site-packages/nvidia)
RT := $(NV)/cuda_nvrtc
benchmark: main.c $(wildcard matmul_v*.cu)
	gcc -O3 -std=c11 -Wall -Wextra -I$(NV)/cuda_runtime/include -I$(RT)/include main.c -o $@ -L$(RT)/lib -Wl,-rpath,'$$ORIGIN/$(RT)/lib' -l:libnvrtc.so.12 -lcuda
