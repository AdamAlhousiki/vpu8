CS240LX_2025_PATH ?= /Users/adamalhusaiki/Desktop/CS240LX/cs240lx-25spr
ifeq ($(VPU8_READONLY_INPUTS),)
.DEFAULT_GOAL := all
.PHONY: all $(MAKECMDGOALS)
all $(filter-out all,$(MAKECMDGOALS)):
	$(MAKE) VPU8_READONLY_INPUTS=1 --old-file=$(CS240LX_2025_PATH)/libpi/libpi.a --old-file=$(CS240LX_2025_PATH)/libpi/staff-start.o $(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)
else
PROGS = main.c
COMMON_SRC =
BOOTLOADER = my-install
OPT_LEVEL = -O3
RUN = 0
INC += -I../../pi/runtime
LIBS += ../../pi/runtime/libvpu8rt.a
CFLAGS_EXTRA += -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter $(EXTRA_DEFS)
_DEFS_STAMP := $(shell printf '%s\n' '$(EXTRA_DEFS)' > .defs.tmp && cmp -s .defs.tmp .defs || mv .defs.tmp .defs; rm -f .defs.tmp)
include $(CS240LX_2025_PATH)/libpi/mk/Makefile.robust-v2
$(prog_objs): .defs
../../pi/runtime/libvpu8rt.a: FORCE
	$(MAKE) -C ../../pi/runtime RUN=0
endif
