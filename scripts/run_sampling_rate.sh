#!/bin/bash
# Trains the TDS model at lower sampling rates, one run after another.
# Each entry is: downsample factor, n_fft, hop_length, in_features
for cfg in "2 32 8 272" "4 16 4 144" "8 8 2 80"; do
  set -- $cfg
  python -m emg2qwerty.train user=single_user \
    trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 \
    downsample.factor=$1 logspec.n_fft=$2 logspec.hop_length=$3 \
    module.in_features=$4 2>&1 | tee ~/srate_$1.log
done
