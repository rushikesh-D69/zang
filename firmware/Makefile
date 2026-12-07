# Zang firmware: ESP32-P4 main app + ESP32-C2 Wi-Fi co-processor. `make` lists the targets.
# Every IDF target sources the IDF environment itself, so no `source export.sh` is needed first.
SHELL := /bin/bash
IDF_ACTIVATE ?= $(HOME)/.espressif/tools/activate_idf_v5.5.6.sh
IDF := source $(IDF_ACTIVATE) >/dev/null &&
# parallel compile jobs (15 GB RAM: keep low)
JOBS ?= 2
# P4 USB-Serial-JTAG (GPIO24/25)
PORT ?= /dev/ttyACM0
# USB-UART adapter on the C2's U0TXD/U0RXD (the C2 is not reachable over the P4's USB)
C2_PORT ?= /dev/ttyUSB0
BAUD ?= 460800
P4 := zang_p4
C2 := zang_c2_hosted
TEST_BUILD := $(P4)/test_host/build
# processes that hold serial ports or JTAG, never the compilers (so `make stop` cannot break a running build).
# Passed through the environment, so the pattern never appears in a command line pgrep could match.
export ZANG_STOP_PATTERNS := idf_monitor|idf.py .*monitor|esptool|openocd

.DEFAULT_GOAL := help
.PHONY: demo demo-build demo-p4-build demo-p4-flash demo-p4-flash-monitor demo-p4-monitor demo-p4-menuconfig \
        demo-c2-build demo-c2-flash demo-p4-c2dl-flash demo-clean
.PHONY: help gen gen-check build test p4 p4-build p4-flash p4-monitor p4-flash-monitor p4-menuconfig p4-size \
        p4-erase p4-clean format format-check c2 c2-build c2-flash c2-menuconfig c2-clean goldens datasheets ports stop clean

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-18s %s\n", $$1, $$2}'
	@echo "  variables: PORT=$(PORT) C2_PORT=$(C2_PORT) JOBS=$(JOBS) IDF_ACTIVATE=$(IDF_ACTIVATE)"

# ---- generated sources (contracts live in ai_stack/config) --------------------------------------------------------
gen:  ## regenerate robot_joints, board pins and the face library from their sources
	python3 tools/gen_robot_joints.py
	python3 tools/gen_board_pins.py
	python3 tools/gen_faces.py
	python3 tools/gen_demo.py

gen-check:  ## fail if any generated file is stale (CI)
	python3 tools/gen_robot_joints.py --check
	python3 tools/gen_board_pins.py --check
	python3 tools/gen_faces.py --check
	python3 tools/gen_demo.py --check

goldens:  ## regenerate ZLink golden vectors + face goldens from the Python side (ai_stack)
	$(MAKE) -C ../ai_stack goldens

# ---- everything ----------------------------------------------------------------------------------------------------
build: p4-build c2-build  ## build the P4 app and the C2 co-processor

test: gen-check  ## host unit tests (ZLink vectors, servo packets, limiter, faces) with gcc + ctest
	cmake -S $(P4)/test_host -B $(TEST_BUILD)
	cmake --build $(TEST_BUILD) -j$(JOBS)
	ctest --test-dir $(TEST_BUILD) --output-on-failure

# ---- ESP32-P4 ----------------------------------------------------------------------------------------------------
p4: p4-build  ## = p4-build

p4-build: gen-check  ## build the P4 firmware
	cd $(P4) && $(IDF) idf.py build -- -j$(JOBS)

p4-flash:  ## flash the P4 over USB (PORT=)
	cd $(P4) && $(IDF) idf.py -p $(PORT) -b $(BAUD) flash

p4-monitor:  ## serial monitor of the P4 (Ctrl+] to quit)
	cd $(P4) && $(IDF) idf.py -p $(PORT) monitor

p4-flash-monitor:  ## flash, then monitor
	cd $(P4) && $(IDF) idf.py -p $(PORT) -b $(BAUD) flash monitor

p4-menuconfig:  ## board pins, display panel, network, ... (menuconfig)
	cd $(P4) && $(IDF) idf.py menuconfig

p4-size:  ## firmware size breakdown
	cd $(P4) && $(IDF) idf.py size

p4-erase:  ## erase the whole P4 flash (NVS calibration too!)
	cd $(P4) && $(IDF) idf.py -p $(PORT) erase-flash

p4-clean:  ## remove the P4 build directory
	cd $(P4) && $(IDF) idf.py fullclean

# ---- style ---------------------------------------------------------------------------------------------------------
format:  ## clang-format our P4 sources (Allman, 4 spaces, 120 columns); generated files and managed components are skipped
	tools/format.sh

format-check:  ## fail if any P4 source is not clang-formatted
	tools/format.sh --check

# ---- ESP32-C2 (ESP-Hosted slave) ---------------------------------------------------------------------------------
c2: c2-build  ## = c2-build

c2-build:  ## build the C2 ESP-Hosted firmware
	cd $(C2) && $(IDF) idf.py build -- -j$(JOBS)

c2-flash:  ## flash the C2 through a USB-UART adapter on its UART0 (C2_PORT=); hold BOOT_C2 low or let the P4 do it
	cd $(C2) && $(IDF) idf.py -p $(C2_PORT) -b $(BAUD) flash

c2-menuconfig:  ## ESP-Hosted transport settings (UART pins, baud)
	cd $(C2) && $(IDF) idf.py menuconfig

c2-clean:  ## remove the C2 build directory
	cd $(C2) && $(IDF) idf.py fullclean

# ---- demo build: torso + pelvis routines, pilot display, voice lines (ai_stack/config/demo.json) -----------------------
# Same sources, separate build dirs and sdkconfigs, so the normal images are never touched.
#   make demo                 Quad Robot Front v0.0.1 (the default board) + the C2 demo image
#   make demo BOARD=zang      the Zang humanoid main board instead
#   make demo P4REV=3         for rev v3.x P4 chips (the default P4REV=1 is for rev v1.x)
# The P4 build dir carries the board (build_demo_quad / build_demo_zang): an sdkconfig keeps the pin defaults it was
# created with, so one directory per board makes a stale pin table impossible.
BOARD ?= quad
# P4 silicon revision: 1 = rev v1.x (the Quad front's chip: esptool says "revision v1.3"), 3 = rev v3.x. An image for the wrong
# one is refused by esptool, and ESP-IDF cannot build for both.
P4REV ?= 1
DEMO_DIR := build_demo_$(BOARD)$(if $(filter 3,$(P4REV)),_v3)
DEMO_P4 := cd $(P4) && $(IDF) idf.py -B $(DEMO_DIR) -D ZANG_PROFILE=demo -D ZANG_BOARD=$(BOARD) -D ZANG_P4_REV=$(P4REV) -D SDKCONFIG=$(CURDIR)/$(P4)/$(DEMO_DIR)/sdkconfig
DEMO_C2 := cd $(C2) && $(IDF) idf.py -B build_demo -D ZANG_PROFILE=demo -D SDKCONFIG=$(CURDIR)/$(C2)/build_demo/sdkconfig
C2DL_DIR := build_c2dl$(if $(filter 3,$(P4REV)),_v3)
C2DL_P4 := cd $(P4) && $(IDF) idf.py -B $(C2DL_DIR) -D ZANG_PROFILE=demo -D ZANG_BOARD=$(BOARD) -D ZANG_P4_REV=$(P4REV) -D ZANG_C2_FLASH=1 -D SDKCONFIG=$(CURDIR)/$(P4)/$(C2DL_DIR)/sdkconfig
# warn (do not fail) when a build dir's sdkconfig no longer matches its overlays (ESP-IDF keeps the old values)
DEMO_OVERLAYS := $(P4)/sdkconfig.defaults $(P4)/sdkconfig.demo $(P4)/sdkconfig.board.$(BOARD) $(if $(filter 1,$(P4REV)),$(P4)/sdkconfig.p4rev1)
CHECK_DEMO := python3 tools/sdkconfig_stale.py $(P4)/$(DEMO_DIR) $(DEMO_OVERLAYS)

demo: demo-build  ## = demo-build

demo-build: demo-p4-build demo-c2-build  ## build the DEMO images of the P4 (BOARD=quad|zang) and the C2

demo-p4-build:  ## build the P4 demo firmware (pilot display, routines, soft-AP ZANG-DEMO) for BOARD
	python3 tools/gen_demo.py --check
	python3 tools/gen_board_pins.py --check
	@$(CHECK_DEMO)
	$(DEMO_P4) build -- -j$(JOBS)

demo-p4-flash:  ## flash the P4 demo firmware over USB (PORT=)
	@$(CHECK_DEMO)
	$(DEMO_P4) -p $(PORT) -b $(BAUD) flash

demo-p4-flash-monitor:  ## flash the P4 demo firmware, then monitor
	@$(CHECK_DEMO)
	$(DEMO_P4) -p $(PORT) -b $(BAUD) flash monitor

demo-p4-monitor:  ## serial monitor of the demo P4 (Ctrl+] to quit)
	$(DEMO_P4) -p $(PORT) monitor

demo-p4-menuconfig:  ## menuconfig of the demo build (Zang board pins, Zang display, Zang demo build, Zang network)
	$(DEMO_P4) menuconfig

demo-c2-build:  ## build the C2 demo co-processor image
	@python3 tools/sdkconfig_stale.py $(C2)/build_demo $(C2)/sdkconfig.defaults $(C2)/sdkconfig.defaults.esp32c2 $(C2)/sdkconfig.defaults.zang $(C2)/sdkconfig.defaults.zang_demo
	$(DEMO_C2) build -- -j$(JOBS)

demo-p4-c2dl-flash:  ## step 1 of flashing the C2: flash a P4 image that holds the C2 in ROM download mode (PORT=)
	python3 tools/gen_demo.py --check
	@python3 tools/sdkconfig_stale.py $(P4)/$(C2DL_DIR) $(DEMO_OVERLAYS) $(P4)/sdkconfig.c2dl
	$(C2DL_P4) build -- -j$(JOBS)
	$(C2DL_P4) -p $(PORT) -b $(BAUD) flash

demo-c2-flash:  ## step 2: flash the C2 demo image through a USB-UART adapter on JP2 (C2_PORT=); then `make demo-p4-flash`
	$(DEMO_C2) -p $(C2_PORT) -b $(BAUD) flash

demo-clean:  ## remove the demo build dirs (every board, the C2 helper image and the old build_demo)
	rm -rf $(P4)/build_demo $(P4)/build_demo_quad $(P4)/build_demo_zang $(P4)/build_demo_quad_v3 $(P4)/build_demo_zang_v3 $(P4)/build_c2dl $(P4)/build_c2dl_v3 $(C2)/build_demo

# ---- tools -----------------------------------------------------------------------------------------------------------
datasheets:  ## re-download the datasheets listed in docs/datasheets/INDEX.md
	tools/fetch_datasheets.sh

ports:  ## list serial ports and which process holds each
	@found=0; for p in /dev/ttyACM* /dev/ttyUSB*; do [ -e "$$p" ] || continue; found=1; \
	  pids=$$(fuser $$p 2>/dev/null | xargs); \
	  if [ -n "$$pids" ]; then echo "$$p: held by $$(ps -o pid=,comm= -p $${pids// /,} | xargs)"; else echo "$$p: free"; fi; \
	done; [ $$found = 1 ] || echo "no serial ports"

stop:  ## kill monitors / esptool / openocd and free the serial ports (builds are left alone)
	@pids=$$(pgrep -f "$$ZANG_STOP_PATTERNS" | xargs); \
	  if [ -n "$$pids" ]; then echo "killing: $$(ps -o pid=,args= -p $${pids// /,} | cut -c1-90)"; kill $$pids 2>/dev/null; sleep 0.5; fi
	@for p in $$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null); do \
	  if [ -n "$$(fuser $$p 2>/dev/null)" ]; then echo "$$p held by $$(fuser $$p 2>/dev/null | xargs) -> kill"; fuser -k $$p >/dev/null 2>&1; fi; done
	@echo "serial ports free"

clean: p4-clean c2-clean  ## remove all build directories (P4, C2, host tests)
	rm -rf $(TEST_BUILD)
