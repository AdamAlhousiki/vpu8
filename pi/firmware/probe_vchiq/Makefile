CS240LX_2025_PATH ?= /Users/adamalhusaiki/Desktop/CS240LX/cs240lx-25spr
# robust-v2 forcibly rebuilds external libpi inputs. Re-enter make with
# those files marked old, so this project never writes to the course tree.
ifeq ($(VPU8_READONLY_INPUTS),)
.DEFAULT_GOAL := all
.PHONY: all $(MAKECMDGOALS)
all $(filter-out all,$(MAKECMDGOALS)):
	$(MAKE) VPU8_READONLY_INPUTS=1 --old-file=$(CS240LX_2025_PATH)/libpi/libpi.a --old-file=$(CS240LX_2025_PATH)/libpi/staff-start.o $(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)
else
PROGS = probe_vchiq.c
COMMON_SRC =
BOOTLOADER = my-install
RUN = 0
INC += -I../../runtime
LIBS += ../../runtime/libvpu8rt.a
CFLAGS_EXTRA += -std=gnu11 -Wextra -Wno-unused-parameter
include $(CS240LX_2025_PATH)/libpi/mk/Makefile.robust-v2
../../runtime/libvpu8rt.a: FORCE
	$(MAKE) -C ../../runtime RUN=0
endif
