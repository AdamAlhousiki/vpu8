.DEFAULT_GOAL := check
CC = cc
CFLAGS = -std=gnu11 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -Imock -I../pi/runtime
.PHONY: check
check: objs/mailbox_model objs/runtime_model objs/hdmi_model
	python3 check_wire_abi.py
	./objs/mailbox_model
	./objs/runtime_model
	./objs/hdmi_model
objs/mailbox_model: mailbox_model.c mock/rpi.h ../pi/runtime/mbox.c ../pi/runtime/mbox.h
	@mkdir -p objs
	$(CC) $(CFLAGS) mailbox_model.c -o $@
objs/runtime_model: runtime_model.c mock/rpi.h ../pi/runtime/vchiq.c ../pi/runtime/vchiq.h ../pi/runtime/mmal.c ../pi/runtime/mmal.h ../pi/runtime/mmal-wire.h
	@mkdir -p objs
	$(CC) $(CFLAGS) runtime_model.c ../pi/runtime/vchiq.c ../pi/runtime/mmal.c -o $@
objs/hdmi_model: hdmi_model.c mock/rpi.h ../pi/runtime/hdmi.c ../pi/runtime/hdmi.h ../pi/runtime/mbox.h
	@mkdir -p objs
	$(CC) $(CFLAGS) hdmi_model.c ../pi/runtime/hdmi.c -o $@
