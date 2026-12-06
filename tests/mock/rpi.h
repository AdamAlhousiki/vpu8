#ifndef VPU8_TEST_RPI_H
#define VPU8_TEST_RPI_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
void dsb(void);
void dev_barrier(void);
uint32_t timer_get_usec(void);
uint32_t GET32(unsigned);
void PUT32(unsigned, unsigned);
#endif
