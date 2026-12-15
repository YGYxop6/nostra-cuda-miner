ARCH ?= sm_89
NVCC ?= nvcc
CFLAGS ?= -O3 -arch=$(ARCH)

all: nostra_gpu

nostra_gpu: src/nostra_gpu.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f nostra_gpu

.PHONY: all clean
