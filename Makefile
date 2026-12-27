.PHONY: up down smoke data collect train exp1 exp2 exp3 exp4 exp5 demo demo-check test

HW ?= source
ALLOC ?= S1
COMPOSE := docker compose -f docker/docker-compose.yml

up:
	@python -m bd04.common.config --emit-env configs/hw_$(HW).yaml --alloc $(ALLOC) > .env.bd04
	@set -a && . ./.env.bd04 && set +a && $(COMPOSE) up -d --scale spark-worker=$$BD04_NUM_EXECUTORS

down:
	@$(COMPOSE) down --remove-orphans

smoke:
	python -m bd04.common.spark_session --smoke --hw configs/hw_$(HW).yaml --alloc $(ALLOC)

test:
	pytest -q

data:
	python scripts/gen_tpc.py --bench tpch --sf 1 10 --out data/parquet/tpch
	python scripts/gen_tpc.py --bench tpcds --sf 1 10 --out data/parquet/tpcds
	bash scripts/get_job.sh data/raw/imdb
	python scripts/sample_job.py --fraction 100 50 --out data/parquet/job
	bash scripts/fetch_queries.sh
	python scripts/make_variants.py
	python scripts/load_tables.py --all
	python scripts/make_splits.py

collect:
	bash scripts/collect.sh

train:
	@echo "Implemented in Phases 2-4"

exp1:
	python experiments/exp1_base_reproduction.py --folds 0 1 2 3 4

exp2:
	python experiments/exp2_uncertainty_calibration.py --folds 0 1 2 3 4

exp3:
	python experiments/exp3_few_shot_adaptation.py --folds 0 1 2 3 4 --ks 0 5 10 20 --reps 5

exp4:
	python experiments/exp4_end_to_end_latency.py

exp5:
	python experiments/exp5_ablation_and_significance.py

demo:
	streamlit run demo/app.py

demo-check:
	python demo/cli.py --query tpch-sf1-q3-v0 --k 10 --replay
