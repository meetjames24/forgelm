SHELL := /bin/bash
ROOT_DIR := $(shell pwd)

.PHONY: install up down status logs sync test clean

install:
	@"$(ROOT_DIR)/scripts/install.sh"

up:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" up

down:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" down

status:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" status

logs:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" logs

sync:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" sync

test:
	@"$(ROOT_DIR)/scripts/lab-ctl.sh" test
