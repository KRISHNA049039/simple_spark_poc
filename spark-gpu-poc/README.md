# Spark + GPU PoC for PyTorch Developers

**TL;DR:** This PoC shows how Apache Spark lets you use GPUs in a **distributed environment** for data processing and ML - without writing distributed systems code. If you know PyTorch, you already understand 80% of the concepts.

---

## Why Spark? (The 30-Second Pitch)

| What you do today (PyTorch) | What Spark adds |
|---|---|
| Train on 1 GPU or DDP on a few | Distribute across **any number** of GPUs/CPUs |
| `DataLoader(num_workers=8)` on one machine | Process TBs across a cluster automatically |
| Write custom DDP boilerplate | Parallelism is **built-in** - no code changes |
| Feature engineering in pandas (single machine) | Same pandas-like API on **1000x more data** |
| GPU sits idle during data preprocessing | GPU processes data AND trains models |

**Bottom line:** Spark handles the boring distributed systems stuff so you can focus on models and features.

---

## Concept Map: PyTorch → Spark

```
┌──────────────────────────────┬────────────────────────────────────────────┐
│ PyTorch                      │ Spark                                      │
├──────────────────────────────┼────────────────────────────────────────────┤
│ torch.distributed.init_      │ SparkSession (or DistributedContext)       │
│   process_group()            │                                            │
│ Dataset + DataLoader         │ DataFrame (structured, distributed)        │
│ DataLoader(batch_size)       │ Partitions (auto-split across workers)     │
│ .to("cuda")                  │ RAPIDS plugin (auto GPU acceleration)      │
│ DDP(model)                   │ Built-in - Spark distributes by default    │
│ tensor ops (lazy graph)      │ Transformations (lazy until action)        │
│ loss.backward() (triggers)   │ Actions (.count(), .show()) trigger work   │
│ torch.save / torch.load      │ df.write.parquet / spark.read.parquet      │
│ pin_memory()                 │ df.cache()                                 │
│ DistributedSampler           │ Automatic partitioning                     │
└──────────────────────────────┴────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Docker Engine 24.0+
- Docker Compose v2
- NVIDIA Container Toolkit + Driver 535+ (for GPU mode)
- 16 GB RAM minimum
- 30 GB disk space

### Start the Cluster

```bash
# GPU mode (auto-detects NVIDIA GPUs)
./scripts/start-cluster.sh

# Or explicitly:
./scripts/start-cluster.sh gpu    # Force GPU mode
./scripts/start-cluster.sh cpu    # Force CPU mode (no GPU needed)
```

### Access Points

| Service | URL | Purpose |
|---------|-----|---------|
| Spark Master UI | http://localhost:8080 | Monitor cluster & workers |
| Worker 1 UI | http://localhost:8081 | Worker details |
| Worker 2 UI | http://localhost:8082 | Worker details |
| Jupyter Lab | http://localhost:8888 | Interactive notebooks (token: `sparkgpu`) |
| Application UI | http://localhost:4040 | Active job progress |

### Run Examples

```bash
# Run individual examples
./scripts/run-example.sh 01    # Spark basics (PyTorch analogies)
./scripts/run-example.sh 02    # GPU-accelerated ETL with RAPIDS
./scripts/run-example.sh 03    # Distributed training via bridge
./scripts/run-example.sh 04    # Full hybrid CPU+GPU pipeline

# Run all
./scripts/run-example.sh all
```

### Stop Everything

```bash
./scripts/stop-cluster.sh
```

---

## Examples Overview

### Example 01: Spark Basics for PyTorch Developers
**File:** `examples/01_spark_basics_for_pytorch_devs.py`

Learn Spark concepts using PyTorch analogies:
- SparkSession = `init_process_group()`
- DataFrame = distributed Dataset
- Transformations are lazy (like computation graph)
- Actions trigger execution (like `.backward()`)
- Pandas UDFs = vectorized ops (like tensor ops vs loops)
- Caching = keeping hot data in memory

### Example 02: GPU-Accelerated ETL with RAPIDS
**File:** `examples/02_spark_gpu_rapids_etl.py`

RAPIDS is "cuDNN for data processing" - accelerates joins, aggregations, sorts on GPU with **zero code changes**:
- 5M row e-commerce dataset
- Joins, aggregations, window functions
- String operations, complex filtering
- Parquet I/O (GPU-accelerated compression)
- Benchmark: GPU vs CPU comparison

### Example 03: Distributed Training (Using the Bridge)
**File:** `examples/03_distributed_training_with_bridge.py`

Your team writes **pure PyTorch**. The bridge handles distribution:
```python
# This is ALL your team writes:
model = SimpleClassifier(input_dim=10)
optimizer = torch.optim.Adam(model.parameters())

ctx = DistributedContext(num_workers=4, gpus_per_worker=1)
pipeline = SparkDataPipeline(ctx)
trainer = SparkTrainer(ctx, model, optimizer, loss_fn)
trainer.fit(train_data, epochs=10)
```

### Example 04: Hybrid CPU + GPU Pipeline
**File:** `examples/04_hybrid_cpu_gpu_pipeline.py`

Real-world fraud detection showing when to use CPU vs GPU:
1. **Ingest & Clean** [CPU] - I/O bound, light transforms
2. **Feature Engineering** [CPU] - Complex logic, joins, windows
3. **Model Training** [GPU] - Matrix math, backprop
4. **Batch Inference** [GPU] - Parallel forward passes at scale
5. **Post-processing** [CPU] - Business rules, write output

---

## The Spark-PyTorch Bridge

The `spark_pytorch_bridge` package hides ALL Spark complexity:

```python
from spark_pytorch_bridge import DistributedContext, SparkDataPipeline, SparkTrainer, GPUAccelerator
```

### Components

| Component | What it replaces | PyTorch equivalent |
|-----------|-----------------|-------------------|
| `DistributedContext` | SparkSession + configs | `init_process_group()` |
| `SparkDataPipeline` | DataFrame operations | `DataLoader` + `transforms` |
| `SparkTrainer` | RDD training logic | PyTorch Lightning `Trainer` |
| `GPUAccelerator` | Pandas UDFs + GPU scheduling | Custom CUDA kernels at scale |

### Your Team's Workflow

```python
# 1. Connect (one line)
ctx = DistributedContext(num_workers=4, gpus_per_worker=1)

# 2. Load data (familiar API)
pipeline = SparkDataPipeline(ctx)
data = pipeline.load_parquet("s3://bucket/features/")
data = pipeline.normalize(data)

# 3. Define model (pure PyTorch - you know this!)
model = YourModel()
optimizer = torch.optim.Adam(model.parameters())

# 4. Train distributed (one line)
trainer = SparkTrainer(ctx, model, optimizer, nn.CrossEntropyLoss())
trainer.fit(data, epochs=20)

# 5. Inference at scale
gpu = GPUAccelerator(ctx)
predictions = gpu.inference(big_data, model_fn=lambda: model, input_columns=[...])

# 6. Done
ctx.stop()
```

---

## Air-Gapped Deployment

This system is designed for machines with **no internet access**.

### Step 1: Build on a Machine WITH Internet

```bash
# On your internet-connected build machine:
cd spark-gpu-poc

# Build and package everything
./scripts/build-airgapped.sh all    # Creates airgapped-bundle/

# This produces:
#   airgapped-bundle/
#   ├── images/spark-gpu-poc-gpu.tar.gz  (~8-12 GB)
#   ├── images/spark-gpu-poc-cpu.tar.gz  (~3-5 GB)
#   ├── docker-compose.yml
#   ├── docker-compose.cpu.yml
#   ├── examples/
#   ├── conf/
#   ├── scripts/
#   ├── load-images.sh
#   └── MANIFEST.txt
```

### Step 2: Transfer to Air-Gapped System

Transfer the `airgapped-bundle/` folder via:
- USB drive
- Internal network share
- Secure file transfer

### Step 3: Load and Run on Air-Gapped System

```bash
# On the air-gapped target:
cd airgapped-bundle

# Load Docker images from tar files
./load-images.sh

# Start cluster
./scripts/start-cluster.sh

# Verify
./scripts/health-check.sh

# Run examples
./scripts/run-example.sh 01
```

### What's Baked Into the Image

Everything is pre-installed - no downloads needed at runtime:
- Apache Spark 3.5.1
- Python 3.10 + all pip packages
- PyTorch 2.3.0 (CUDA 12.2)
- NVIDIA RAPIDS Spark plugin
- Java 17 (Spark runtime)
- All example code

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Docker Network                                │
│                                                                     │
│  ┌───────────────────┐  ┌──────────────────┐  ┌──────────────────┐ │
│  │   Spark Master    │  │  Spark Worker 1  │  │  Spark Worker 2  │ │
│  │                   │  │                  │  │                  │ │
│  │  • Coordinator    │  │  • 4 CPU cores   │  │  • 4 CPU cores   │ │
│  │  • Job scheduler  │  │  • 8 GB RAM      │  │  • 8 GB RAM      │ │
│  │  • Web UI :8080   │  │  • 1 GPU         │  │  • 1 GPU         │ │
│  │                   │  │  • Executes tasks │  │  • Executes tasks │ │
│  └───────┬───────────┘  └────────┬─────────┘  └────────┬─────────┘ │
│          │                       │                      │           │
│          └───────────────────────┼──────────────────────┘           │
│                                  │                                   │
│  ┌───────────────────────────────┴─────────────────────────────────┐ │
│  │                     Jupyter Lab (:8888)                          │ │
│  │            Interactive notebooks for exploration                  │ │
│  └─────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

---

## When to Use What

| Task | Use | Why |
|------|-----|-----|
| Data loading (CSV, Parquet, JSON) | Spark CPU | I/O bound |
| Cleaning (nulls, dedup, schema) | Spark CPU | Simple transforms |
| Joins & aggregations (<10M rows) | Spark CPU | Fast enough |
| Joins & aggregations (>10M rows) | Spark GPU (RAPIDS) | 5-20x faster |
| Feature engineering | Spark CPU or GPU | Depends on complexity |
| Model training | PyTorch GPU (via SparkTrainer) | What GPUs are for |
| Batch inference (millions of rows) | PyTorch GPU via Spark | Distributed forward passes |
| Business rules / post-processing | Spark CPU | Logic-heavy branching |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "No GPU found" | Install NVIDIA Container Toolkit: `nvidia-ctk runtime configure` |
| Workers not connecting | Wait 15s after start, check `docker logs spark-worker-1` |
| Out of memory | Reduce `spark.executor.memory` in conf or add `--driver-memory 2g` |
| "Connection refused" to master | Ensure spark-master container is running: `docker ps` |
| Slow performance | Check `df.rdd.getNumPartitions()` - aim for 2-4x your CPU cores |

---

## Project Structure

```
spark-gpu-poc/
├── Dockerfile                  # GPU image (CUDA + Spark + PyTorch + RAPIDS)
├── Dockerfile.cpu-only         # CPU-only image (for machines without GPU)
├── docker-compose.yml          # GPU cluster definition
├── docker-compose.cpu.yml      # CPU cluster definition
├── requirements.txt            # Python deps (GPU, pinned versions)
├── requirements-cpu.txt        # Python deps (CPU, pinned versions)
├── conf/
│   ├── spark-defaults.conf     # Spark config (GPU mode)
│   ├── spark-defaults-cpu.conf # Spark config (CPU mode)
│   └── spark-env.sh           # Environment variables
├── examples/
│   ├── 01_spark_basics_for_pytorch_devs.py
│   ├── 02_spark_gpu_rapids_etl.py
│   ├── 03_distributed_training_with_bridge.py
│   ├── 04_hybrid_cpu_gpu_pipeline.py
│   └── spark_pytorch_bridge/   # Abstraction layer
│       ├── __init__.py
│       ├── context.py          # DistributedContext
│       ├── data_pipeline.py    # SparkDataPipeline
│       ├── trainer.py          # SparkTrainer
│       └── gpu_ops.py          # GPUAccelerator
├── scripts/
│   ├── start-cluster.sh        # Start cluster (auto GPU/CPU)
│   ├── stop-cluster.sh         # Stop cluster
│   ├── run-example.sh          # Run examples by number
│   ├── health-check.sh         # Verify cluster health
│   ├── build-airgapped.sh      # Build offline bundle
│   └── download-deps-offline.sh # Download pip wheels
└── data/                       # Output directory
```

---

## Next Steps for Your Team

1. **Run Example 01** - Get familiar with Spark concepts (30 min)
2. **Run Example 03** - See how the bridge works with pure PyTorch (15 min)
3. **Run Example 04** - Understand real-world hybrid pipelines (20 min)
4. **Open Jupyter** - Experiment interactively at http://localhost:8888
5. **Adapt to your use case** - Swap synthetic data for your real data

The bridge API (`spark_pytorch_bridge`) is your starting point for production code. Extend it as needed - the examples show the patterns.
