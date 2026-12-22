CC ?= cc
CFLAGS ?= -O3 -fopenmp -mavx2 -march=native -shared -fPIC

all: speedplus_quant.so

speedplus_quant.so: speedplus_quant.c
	$(CC) $(CFLAGS) $< -o $@ -lm

clean:
	rm -f speedplus_quant.so

.PHONY: all clean
