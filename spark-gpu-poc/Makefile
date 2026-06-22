# =============================================================================
# Makefile - Convenient shortcuts for common operations
# =============================================================================
# Usage:
#   make build        Build Docker images
#   make up           Start cluster (auto GPU/CPU)
#   make down         Stop cluster
#   make example-01   Run example 01
#   make bundle       Build air-gapped bundle
#   make health       Check cluster health
# =============================================================================

.PHONY: build build-gpu build-cpu up up-gpu up-cpu down health bundle clean

# --- Build ---
build-gpu:
	docker build -t spark-gpu-poc:gpu -f Dockerfile .

build-cpu:
	docker build -t spark-gpu-poc:cpu -f Dockerfile.cpu-only .

build: build-gpu build-cpu

# --- Cluster Management ---
up:
	./scripts/start-cluster.sh

up-gpu:
	docker compose up -d

up-cpu:
	docker compose -f docker-compose.cpu.yml up -d

down:
	./scripts/stop-cluster.sh

health:
	./scripts/health-check.sh

# --- Run Examples ---
example-01:
	./scripts/run-example.sh 01

example-02:
	./scripts/run-example.sh 02

example-03:
	./scripts/run-example.sh 03

example-04:
	./scripts/run-example.sh 04

examples-all:
	./scripts/run-example.sh all

# --- Air-gapped Bundle ---
bundle:
	./scripts/build-airgapped.sh all

bundle-gpu:
	./scripts/build-airgapped.sh gpu

bundle-cpu:
	./scripts/build-airgapped.sh cpu

# --- Utilities ---
logs-master:
	docker logs -f spark-master

logs-worker1:
	docker logs -f spark-worker-1

logs-worker2:
	docker logs -f spark-worker-2

shell:
	docker exec -it spark-master bash

pyspark:
	docker exec -it spark-master pyspark --master spark://spark-master:7077

clean:
	docker compose down -v 2>/dev/null || true
	docker compose -f docker-compose.cpu.yml down -v 2>/dev/null || true
	rm -rf data/enriched_transactions data/fraud_scores data/model_checkpoint.pt
	rm -rf airgapped-bundle/

help:
	@echo ""
	@echo "  Spark GPU PoC - Available Commands"
	@echo "  ═══════════════════════════════════"
	@echo ""
	@echo "  Build:"
	@echo "    make build         Build both GPU and CPU images"
	@echo "    make build-gpu     Build GPU image only"
	@echo "    make build-cpu     Build CPU image only"
	@echo ""
	@echo "  Cluster:"
	@echo "    make up            Start cluster (auto-detect GPU)"
	@echo "    make up-gpu        Start with GPU mode"
	@echo "    make up-cpu        Start with CPU mode"
	@echo "    make down          Stop cluster"
	@echo "    make health        Run health checks"
	@echo ""
	@echo "  Examples:"
	@echo "    make example-01    Spark basics"
	@echo "    make example-02    GPU ETL with RAPIDS"
	@echo "    make example-03    Distributed training"
	@echo "    make example-04    Hybrid CPU+GPU pipeline"
	@echo "    make examples-all  Run all examples"
	@echo ""
	@echo "  Air-gapped:"
	@echo "    make bundle        Build full offline bundle"
	@echo "    make bundle-gpu    Build GPU-only bundle"
	@echo "    make bundle-cpu    Build CPU-only bundle"
	@echo ""
	@echo "  Utilities:"
	@echo "    make shell         Open bash in spark-master"
	@echo "    make pyspark       Open PySpark REPL"
	@echo "    make logs-master   Tail master logs"
	@echo "    make clean         Remove all containers and data"
	@echo ""
