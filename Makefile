# CallerID-AI: synthetic-voice detection for phone audio. Run from WSL2 Ubuntu with Docker Desktop.
# GPU work runs in the container (docker/Dockerfile); every target skips work whose outputs exist.
SHELL := /bin/bash
DK := scripts/dk.sh
RUN ?= r4_wavlm_asv5_tel
SET ?= eval
CALLS ?= 1 4 16

.PHONY: build shell fetch-data data-check test sanity train score eval pgd serve bench-serve report aug-demo env lint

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

eval:             ## calibrate on dev, metrics + breakdowns + CIs on eval -> results/results.csv
	$(DK) -- python -m callerid.evaluate --config configs/$(RUN).yaml

pgd:              ## white-box waveform PGD at the dev 1% FAR threshold: make pgd RUN=r4_wavlm_asv5_tel
	$(DK) -- python scripts/pgd_eval.py --config configs/$(RUN).yaml --ckpt best.pt --n 1000 --eps 0.001 0.003 0.01 --steps 10 --out results/raw/pgd_$(RUN).json

serve:            ## WebSocket service on :8000 with the headline checkpoint
	$(DK) -p -- python -m callerid.serve.app --checkpoint checkpoints/$(RUN)/best.pt --host 0.0.0.0 --port 8000

bench-serve:      ## L1 offline + L2/L3 replay at $(CALLS) concurrent calls (service must be running)
	$(DK) -- python -m callerid.bench.latency_offline --checkpoint checkpoints/$(RUN)/best.pt --out results/raw/latency_offline_$(RUN).json
	for c in $(CALLS); do $(DK) -- python -m callerid.bench.replay_client --url ws://host.docker.internal:8000/ws/twilio --calls $$c --duration 90 --out results/raw/replay_$(RUN)_c$$c.json; done

aug-demo:         ## 6 bona fide 2019 LA clips through the phone channel + spectrogram grid
	$(DK) -- python scripts/aug_demo.py

report:           ## tables and plots from results/results.csv, README tables refreshed
	$(DK) -- python -m callerid.report.tables
	$(DK) -- python -m callerid.report.plots
