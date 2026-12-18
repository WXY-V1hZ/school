CC = gcc
CFLAGS = -O3 -march=native -std=c11 -Wall -Wextra -ffp-contract=off
SOURCES = main.c $(wildcard 0*.c)

benchmark: $(SOURCES) common.h
	$(CC) $(CFLAGS) $(SOURCES) -o $@
