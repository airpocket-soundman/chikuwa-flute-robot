#!/bin/bash
# On the UNO Q, with yamabiko_server.py stopped: build and flash stepper_jog
cd /home/arduino/yamabiko; export TMPDIR=/tmp; T=/home/arduino/.arduino15/packages/arduino
arduino-cli compile -b arduino:zephyr:unoq --output-dir build_stepper_jog stepper_jog 2>&1 | grep -E 'error|Sketch uses' 
[ "${PIPESTATUS[0]}" = 0 ] || exit 1
$T/tools/remoteocd/0.0.4-rc.4/remoteocd upload -f $T/hardware/zephyr/0.53.1/variants/arduino_uno_q_stm32u585xx/flash_sketch.cfg build_stepper_jog/stepper_jog.ino.elf-zsk.bin 2>&1 | tail -1
sleep 2
