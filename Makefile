# CallerID-AI: synthetic-voice detection for phone audio. Run from WSL2 Ubuntu with Docker Desktop.
# GPU work runs in the container (docker/Dockerfile); every target skips work whose outputs exist.
SHELL := /bin/bash
DK := scripts/dk.sh
RUN ?= r4_wavlm_asv5_tel
SET ?= eval
CALLS ?= 1 4 16

.PHONY: build shell fetch-data data-check test sanity train score score-mc eval eval-mc pgd ttd freshtts serve bench-serve layers aihub publish-dry report paper aug-demo env lint

build:            ## container image callerid:dev
	docker build -t callerid:dev -f docker/Dockerfile .

shell:            ## interactive GPU shell
	$(DK) -p -- bash

env:              ## record GPU, driver, image digest and pip freeze -> results/env/
	bash scripts/env_record.sh

fetch-data:       ## resumable ASVspoof 2019 LA + ASVspoof 5 download (run inside tmux)
	bash scripts/fetch_data.sh

data-check:       ## protocol counts and file presence -> results/env/data.json
	$(DK) -- python -m callerid.data.check

test:             ## CPU unit tests (no dataset, no GPU)
	$(DK) -- python -m pytest -q tests

lint:
	$(DK) -- ruff check callerid tests scripts

sanity:           ## gate G1: original AASIST released weights on 2019 LA eval
	$(DK) -- python -m callerid.score --config configs/r0_aasist_orig.yaml --set all
	$(DK) -- python -m callerid.evaluate --config configs/r0_aasist_orig.yaml

train:            ## make train RUN=r4_wavlm_asv5_tel
	$(DK) -- python -m callerid.train --config configs/$(RUN).yaml

score:            ## make score RUN=... SET=dev|eval
	$(DK) -- python -m callerid.score --config configs/$(RUN).yaml --set $(SET)

score-mc:         ## 3-crop test-time scoring (first/middle/last 4 s): make score-mc RUN=... SET=dev|eval|all
	$(DK) -- python -m callerid.score --config configs/$(RUN).yaml --set $(SET) --crops 3

eval-mc:          ## make eval on the 3-crop scores (subset full_mc3; does not touch the service calibration)
	$(DK) -- python -m callerid.evaluate --config configs/$(RUN).yaml --crops 3

eval:             ## calibrate on dev, metrics + breakdowns + CIs on eval -> results/results.csv
	$(DK) -- python -m callerid.evaluate --config configs/$(RUN).yaml

pgd:              ## white-box waveform PGD at the dev 1% FAR threshold: make pgd RUN=r4_wavlm_asv5_tel
	$(DK) -- python scripts/pgd_eval.py --config configs/$(RUN).yaml --ckpt best.pt --n 1000 --eps 0.001 0.003 0.01 --steps 10 --out results/raw/pgd_$(RUN).json

ttd:              ## offline time-to-detection, 200 spliced + 200 bona fide calls -> results/raw/ttd_$(RUN).json
	$(DK) -- python -m callerid.bench.ttd_batch --config configs/$(RUN).yaml

freshtts:         ## fresh-TTS set, one system per run: make freshtts SYSTEM=f5tts_v1 VENV=f5 (venvs in SYSTEMS.md)
	CALLERID_DATA=$${CALLERID_DATA:-$$HOME/data/asvspoof} PYTHONPATH=. $$HOME/venvs/tts-$(VENV)/bin/python \
		-m callerid.freshtts.build_set --system $(SYSTEM) --corpus asv5 --split eval --n 500

serve:            ## WebSocket service on :8000 with the headline checkpoint
	$(DK) -p -- python -m callerid.serve.app --checkpoint checkpoints/$(RUN)/best.pt --host 0.0.0.0 --port 8000

bench-serve:      ## L1 offline + L2/L3 replay at $(CALLS) concurrent calls (service must be running)
	$(DK) -- python -m callerid.bench.latency_offline --checkpoint checkpoints/$(RUN)/best.pt --out results/raw/latency_offline_$(RUN).json
	for c in $(CALLS); do $(DK) -- python -m callerid.bench.replay_client --url ws://host.docker.internal:8000/ws/twilio --calls $$c --duration 90 --out results/raw/replay_$(RUN)_c$$c.json; done

aug-demo:         ## 6 bona fide 2019 LA clips through the phone channel + spectrogram grid
	$(DK) -- python scripts/aug_demo.py

layers:           ## learned SSL layer weights per run -> results/raw/layer_weights_<run>.json + results/plots/layer_weights.png
	$(DK) -- env CUDA_VISIBLE_DEVICES= python -m callerid.report.layers

aihub:            ## Snapdragon compile+profile on Qualcomm AI Hub; dry run unless SUBMIT=--submit
	PYTHONPATH=. $$HOME/venvs/cid/bin/python scripts/aihub_profile.py --checkpoint checkpoints/$(RUN)/best.pt $(SUBMIT)

publish-dry:      ## list what scripts/publish_hf.py would upload for RUN (model repo + Space); uploads need --push
	$(DK) -- python scripts/publish_hf.py --run $(RUN)

report:           ## tables and plots from results/results.csv, README tables refreshed
	$(DK) -- python -m callerid.report.tables
	$(DK) -- python -m callerid.report.plots
	$(DK) -- python -m callerid.report.paper

paper:            ## preprint macros/tables from results/results.csv + static checks; PDF if latexmk is installed
	$(DK) -- python -m callerid.report.paper --check
	$(MAKE) -C paper pdf
