# Architecture Documentation

## Table of Contents

1. [Conceptual High-Level Architecture](#1-conceptual-high-level-architecture)
2. [System Component Diagram](#2-system-component-diagram)
3. [Docker Environment Setup](#3-docker-environment-setup)
4. [Dependency Chain](#4-dependency-chain)
5. [Code Flow (Detailed)](#5-code-flow-detailed)
6. [Data Flow](#6-data-flow)
7. [GPU Scheduling & Resource Management](#7-gpu-scheduling--resource-management)
8. [Air-Gapped Deployment Architecture](#8-air-gapped-deployment-architecture)

---

## 1. Conceptual High-Level Architecture

### The Big Picture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          YOUR TEAM'S CODE                                        │
│                                                                                 │
│   model = MyModel()          # Pure PyTorch                                     │
│   trainer.fit(data, epochs)  # Familiar API                                     │
│                                                                                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│                      SPARK-PYTORCH BRIDGE (Abstraction Layer)                    │
│                                                                                 │
│   DistributedContext │ SparkDataPipeline │ SparkTrainer │ GPUAccelerator        │
│                                                                                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│                          APACHE SPARK (Orchestration Engine)                     │
│                                                                                 │
│   SparkSession → DAG Scheduler → Task Scheduler → Executors                    │
│                                                                                 │
├──────────────────┬────────────────────────────────────┬─────────────────────────┤
│   RAPIDS Plugin  │        PySpark / PyArrow           │    Spark SQL Engine     │
│   (GPU Accel)    │      (Python ↔ JVM bridge)         │   (Query Optimization)  │
│                  │                                    │                         │
├──────────────────┴────────────────────────────────────┴─────────────────────────┤
│                          COMPUTE RESOURCES                                       │
│                                                                                 │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│   │  CPU Cores  │  │  CPU Cores  │  │  GPU (CUDA) │  │  GPU (CUDA) │          │
│   │  Worker 1   │  │  Worker 2   │  │  Worker 1   │  │  Worker 2   │          │
│   └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘          │
│                                                                                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│                          STORAGE                                                 │
│                                                                                 │
│   Docker Volumes │ Shared Mounts │ Parquet Files │ Model Checkpoints            │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Design Philosophy

| Principle | Implementation |
|-----------|---------------|
| **Separation of concerns** | Team writes models → Bridge handles distribution → Spark handles resources |
| **Progressive disclosure** | Simple API by default, full Spark power available if needed |
| **GPU/CPU co-scheduling** | Right compute for right task (ETL on CPU, math on GPU) |
| **Air-gap first** | Everything baked into Docker images, zero runtime downloads |
| **PyTorch-native feel** | API mirrors PyTorch patterns (Trainer, DataLoader, .to(device)) |

### How Spark Differs from PyTorch DDP

```
PyTorch DDP:
  - You launch N processes manually (torchrun --nproc_per_node=4)
  - Each process loads the full dataset, uses DistributedSampler to shard
  - All-reduce syncs gradients after each backward pass
  - You manage NCCL, ranks, world_size

Spark Distributed:
  - Cluster is already running (Master + Workers)
  - Data is pre-sharded into partitions (automatic)
  - You submit a job → Spark schedules tasks across workers
  - No manual process management, no ranks, no world_size
  - Fault tolerance built-in (if a worker dies, Spark retries)
```

---

## 2. System Component Diagram

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                            DOCKER NETWORK (spark-network)                        │
│                                                                                │
│  ┌──────────────────────────────────────────────────────────────┐              │
│  │              SPARK MASTER (spark-master container)            │              │
│  │                                                              │              │
│  │  ┌────────────────┐  ┌─────────────────┐  ┌──────────────┐  │              │
│  │  │ Cluster Manager│  │  DAG Scheduler   │  │ Web UI :8080 │  │              │
│  │  │ (StandAlone)   │  │  (Job Planner)   │  │ (Monitoring) │  │              │
│  │  └───────┬────────┘  └────────┬─────────┘  └──────────────┘  │              │
│  │          │                    │                               │              │
│  │  ┌───────▼────────────────────▼─────────────────────────────┐ │              │
│  │  │           Task Scheduler (assigns tasks to workers)       │ │              │
│  │  └──────────────────────┬───────────────────────────────────┘ │              │
│  └─────────────────────────┼────────────────────────────────────┘              │
│                            │ RPC (port 7077)                                    │
│              ┌─────────────┼───────────────┐                                   │
│              ▼                             ▼                                    │
│  ┌─────────────────────────┐  ┌─────────────────────────┐                     │
│  │   WORKER 1 (container)  │  │   WORKER 2 (container)  │                     │
│  │                         │  │                         │                      │
│  │  ┌───────────────────┐  │  │  ┌───────────────────┐  │                     │
│  │  │ Executor (JVM)    │  │  │  │ Executor (JVM)    │  │                     │
│  │  │  • 4 CPU cores    │  │  │  │  • 4 CPU cores    │  │                     │
│  │  │  • 8 GB RAM       │  │  │  │  • 8 GB RAM       │  │                     │
│  │  │  • Tasks (slots)  │  │  │  │  • Tasks (slots)  │  │                     │
│  │  └──────┬────────────┘  │  │  └──────┬────────────┘  │                     │
│  │         │               │  │         │               │                      │
│  │  ┌──────▼────────────┐  │  │  ┌──────▼────────────┐  │                     │
│  │  │ Python Worker     │  │  │  │ Python Worker     │  │                     │
│  │  │  • PySpark        │  │  │  │  • PySpark        │  │                     │
│  │  │  • PyTorch        │  │  │  │  • PyTorch        │  │                     │
│  │  │  • NumPy/Pandas   │  │  │  │  • NumPy/Pandas   │  │                     │
│  │  └──────┬────────────┘  │  │  └──────┬────────────┘  │                     │
│  │         │               │  │         │               │                      │
│  │  ┌──────▼────────────┐  │  │  ┌──────▼────────────┐  │                     │
│  │  │ NVIDIA GPU        │  │  │  │ NVIDIA GPU        │  │                     │
│  │  │  • CUDA 12.2      │  │  │  │  • CUDA 12.2      │  │                     │
│  │  │  • RAPIDS kernels │  │  │  │  • RAPIDS kernels │  │                     │
│  │  │  • PyTorch CUDA   │  │  │  │  • PyTorch CUDA   │  │                     │
│  │  └───────────────────┘  │  │  └───────────────────┘  │                     │
│  └─────────────────────────┘  └─────────────────────────┘                     │
│                                                                                │
│  ┌─────────────────────────────────────────────────────────────┐              │
│  │               JUPYTER LAB (spark-jupyter container)          │              │
│  │               Port 8888 • Token: sparkgpu                   │              │
│  │               Acts as Spark Driver for interactive sessions  │              │
│  └─────────────────────────────────────────────────────────────┘              │
│                                                                                │
│  ┌─────────────────────────────────────────────────────────────┐              │
│  │               SHARED VOLUMES                                 │              │
│  │  /app/examples  (code)  │  /app/data (I/O)  │  spark-logs   │              │
│  └─────────────────────────────────────────────────────────────┘              │
└────────────────────────────────────────────────────────────────────────────────┘
```

### Component Roles

| Component | Role | Port | Analogy |
|-----------|------|------|---------|
| **Spark Master** | Cluster coordinator, job scheduler | 7077, 8080 | Like the `torchrun` launcher |
| **Worker 1** | Execute tasks on CPU/GPU partition data | 8081 | Like rank=0 process |
| **Worker 2** | Execute tasks on CPU/GPU partition data | 8082 | Like rank=1 process |
| **Jupyter** | Interactive driver for exploration | 8888 | Your notebook |
| **Shared Volumes** | Data + code accessible to all containers | — | Like a shared filesystem |

---

## 3. Docker Environment Setup

### Layer Stack (Inside Each Container)

```
┌─────────────────────────────────────────────────────────────┐
│  APPLICATION LAYER                                           │
│  /app/examples/ - Python scripts                            │
│  /app/scripts/  - Helper scripts                            │
│  /app/data/     - Input/output data                         │
├─────────────────────────────────────────────────────────────┤
│  PYTHON LAYER                                                │
│  Python 3.10 + pip packages:                                │
│    PySpark 3.5.1 │ PyTorch 2.3.0 │ NumPy │ Pandas │ PyArrow│
├─────────────────────────────────────────────────────────────┤
│  SPARK LAYER (/opt/spark/)                                   │
│  Apache Spark 3.5.1 (Scala 2.12)                            │
│  + RAPIDS Spark Plugin JAR (GPU acceleration)               │
│  + cuDF JAR (GPU DataFrame operations)                      │
├─────────────────────────────────────────────────────────────┤
│  JAVA LAYER                                                  │
│  OpenJDK 17 (Spark runtime)                                 │
├─────────────────────────────────────────────────────────────┤
│  CUDA LAYER (GPU image only)                                 │
│  NVIDIA CUDA 12.2 Runtime                                   │
│  cuBLAS, cuDNN, cuRAND, cuSOLVER                            │
├─────────────────────────────────────────────────────────────┤
│  OS LAYER                                                    │
│  Ubuntu 22.04 LTS                                           │
│  tini (init) │ procps │ net-tools                           │
├─────────────────────────────────────────────────────────────┤
│  NVIDIA CONTAINER RUNTIME (host-level)                       │
│  Maps host GPU driver into container                        │
└─────────────────────────────────────────────────────────────┘
```

### Docker Build Process

```
Dockerfile
│
├── FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04
│     └── Provides: CUDA runtime, GPU libs
│
├── RUN apt-get install openjdk-17, python3.10, tini...
│     └── System dependencies
│
├── RUN wget spark-3.5.1-bin-hadoop3.tgz
│     └── Downloads and installs Spark to /opt/spark
│
├── RUN wget rapids-4-spark.jar, cudf.jar
│     └── RAPIDS GPU plugin JARs into /opt/spark/jars/
│
├── COPY requirements.txt → RUN pip install
│     └── All Python packages (PyTorch, PySpark, etc.)
│
├── COPY conf/ → /opt/spark/conf/
│     └── Spark configuration (GPU settings, memory, etc.)
│
└── COPY examples/, scripts/ → /app/
      └── Application code
```

### Container Networking

```
Docker Network: spark-network (bridge mode)
│
├── spark-master:7077   ← Workers connect here
├── spark-master:8080   ← Master Web UI (exposed to host)
├── spark-worker-1:8081 ← Worker 1 UI
├── spark-worker-2:8081 ← Worker 2 UI (mapped to host:8082)
└── spark-jupyter:8888  ← Jupyter Lab

All containers resolve each other by hostname (Docker DNS).
No host networking needed - fully isolated.
```

### Volume Mounts

| Host Path | Container Path | Purpose |
|-----------|---------------|---------|
| `./examples/` | `/app/examples/` | Code (live-editable) |
| `./data/` | `/app/data/` | Input/output data |
| `./scripts/` | `/app/scripts/` | Helper scripts |
| `spark-logs` (named) | `/opt/spark/logs/` | Spark log persistence |

---

## 4. Dependency Chain

### Runtime Dependency Tree

```
Your Python Script
│
├── spark_pytorch_bridge (abstraction layer)
│   ├── pyspark 3.5.1
│   │   ├── py4j (Python ↔ JVM bridge)
│   │   ├── pyarrow 15.0.2 (columnar data transfer)
│   │   └── Apache Spark 3.5.1 (JVM)
│   │       ├── OpenJDK 17
│   │       ├── Hadoop 3.x client libs
│   │       ├── rapids-4-spark.jar (NVIDIA plugin)
│   │       │   └── cuDF (GPU DataFrames via CUDA)
│   │       └── Scala 2.12 runtime
│   │
│   ├── torch 2.3.0 (CUDA 12.1)
│   │   ├── CUDA 12.2 runtime
│   │   ├── cuDNN 8.x
│   │   └── NCCL (multi-GPU communication)
│   │
│   ├── numpy 1.26.4
│   ├── pandas 2.2.1
│   └── scikit-learn 1.4.2
│
└── Infrastructure
    ├── Docker Engine 24.0+
    ├── NVIDIA Container Toolkit
    ├── NVIDIA Driver 535+
    └── Linux kernel (GPU passthrough)
```

### Version Pinning Strategy

All versions are pinned for reproducibility in air-gapped environments:

| Package | Version | Why This Version |
|---------|---------|-----------------|
| CUDA | 12.2 | Latest stable with RAPIDS support |
| Spark | 3.5.1 | Latest with RAPIDS 24.04 compatibility |
| RAPIDS | 24.04.1 | Matches CUDA 12.2 + Spark 3.5 |
| PyTorch | 2.3.0 | Latest stable, CUDA 12.1 compatible with 12.2 runtime |
| Python | 3.10 | Required by PySpark 3.5 |
| Java | 17 | Required by Spark 3.5 |
| PyArrow | 15.0.2 | Required for Pandas UDFs and fast data transfer |

### How Components Interact

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Python Process (PySpark Driver or Worker)                               │
│                                                                         │
│  ┌──────────────┐    py4j    ┌──────────────────────────────┐          │
│  │  Python Code │◄──────────►│  JVM (Spark Executor)         │          │
│  │  • PyTorch   │   socket   │  • Catalyst Optimizer         │          │
│  │  • Pandas    │            │  • Tungsten Memory Manager    │          │
│  │  • NumPy     │            │  • Shuffle Manager            │          │
│  └──────┬───────┘            │  • RAPIDS SQL Plugin          │          │
│         │                    └──────────────┬───────────────┘          │
│         │                                   │                           │
│         ▼ PyTorch ops                       ▼ RAPIDS ops                │
│  ┌──────────────┐            ┌──────────────────────────────┐          │
│  │  CUDA/cuDNN  │            │  cuDF (GPU DataFrames)        │          │
│  │  (via torch) │            │  (via RAPIDS plugin)          │          │
│  └──────┬───────┘            └──────────────┬───────────────┘          │
│         │                                   │                           │
│         └──────────────┬────────────────────┘                           │
│                        ▼                                                │
│  ┌─────────────────────────────────────────────────────────┐           │
│  │              NVIDIA GPU (CUDA 12.2)                      │           │
│  │  Shared between PyTorch and RAPIDS                       │           │
│  │  Memory managed via CUDA memory pool                     │           │
│  └─────────────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Code Flow (Detailed)

### Flow A: Distributed Training via SparkTrainer

```
USER CODE                          BRIDGE                             SPARK
─────────                          ──────                             ─────

model = MyModel()                     │                                 │
optimizer = Adam(...)                  │                                 │
                                      │                                 │
ctx = DistributedContext(             │                                 │
  num_workers=2,                      │                                 │
  gpus_per_worker=1                   │                                 │
)                                     │                                 │
        │                             │                                 │
        └──────────────────────────►  │                                 │
          DistributedContext.__init__  │                                 │
            │                         │                                 │
            ├─ Build SparkSession ────┼───────────────────────────────► │
            │   .master("spark://..") │        Connect to cluster       │
            │   .config(RAPIDS...)    │        Register RAPIDS plugin   │
            │                         │                                 │
            └─ Print status           │                                 │
                                      │                                 │
pipeline = SparkDataPipeline(ctx)     │                                 │
data = pipeline.generate_synthetic(   │                                 │
  num_rows=100000                     │                                 │
)                                     │                                 │
        │                             │                                 │
        └──────────────────────────►  │                                 │
          SparkDataPipeline           │                                 │
            │                         │                                 │
            ├─ spark.range(100000) ───┼───────────────────────────────► │
            │                         │   Create distributed DataFrame  │
            ├─ .withColumn(features)──┼───────────────────────────────► │
            │                         │   Add columns (lazy)            │
            ├─ auto_partition() ──────┼───────────────────────────────► │
            │                         │   Repartition across workers    │
            └─ return DataFrame       │                                 │
                                      │                                 │
data = pipeline.normalize(data)       │                                 │
        │                             │                                 │
        └──────────────────────────►  │                                 │
            ├─ Compute mean/std ──────┼───────────────────────────────► │
            │   (distributed agg)     │   Runs on all workers           │
            ├─ Apply z-score ─────────┼───────────────────────────────► │
            │   (per-column)          │   Transform (lazy)              │
            └─ return normalized df   │                                 │
                                      │                                 │
train_data = pipeline                 │                                 │
  .to_spark_torch_dataset(data)       │                                 │
        │                             │                                 │
        └──────────────────────────►  │                                 │
            └─ Return metadata dict   │                                 │
               {dataframe, cols, ...} │                                 │
                                      │                                 │
trainer = SparkTrainer(ctx, model, optimizer, loss_fn)                   │
trainer.fit(train_data, epochs=5)     │                                 │
        │                             │                                 │
        └──────────────────────────►  │                                 │
          SparkTrainer.fit()           │                                 │
            │                         │                                 │
            ├─ Serialize model state ─┤                                 │
            │   (state_dict → bytes)  │                                 │
            │                         │                                 │
            ├─ sc.broadcast(state) ───┼───────────────────────────────► │
            │                         │   Send model to ALL workers     │
            │                         │   (like DDP initial sync)       │
            │                         │                                 │
            ├─ rdd.mapPartitions( ────┼───────────────────────────────► │
            │     train_partition)     │                                 │
            │                         │                                 │
            │   ┌─────────────────────┼───── ON EACH WORKER: ─────────┐│
            │   │                     │                                ││
            │   │  1. Collect local partition data                      ││
            │   │  2. Convert to PyTorch tensors                       ││
            │   │  3. Move to GPU (.to(device))                        ││
            │   │  4. Rebuild model from broadcast state               ││
            │   │  5. Train for N epochs on LOCAL data                 ││
            │   │  6. Return final state_dict + metrics                ││
            │   │                     │                                ││
            │   └─────────────────────┼────────────────────────────────┘│
            │                         │                                 │
            ├─ .collect() ────────────┼───────────────────────────────► │
            │                         │   Gather results from workers   │
            │                         │                                 │
            ├─ _aggregate_models()    │                                 │
            │   Weighted average of   │                                 │
            │   all worker state_dicts│                                 │
            │   (like all-reduce)     │                                 │
            │                         │                                 │
            └─ Update self.model      │                                 │
               with averaged weights  │                                 │
```

### Flow B: GPU-Accelerated ETL (RAPIDS)

```
USER CODE                              SPARK + RAPIDS
─────────                              ──────────────

df = spark.read.parquet("data/")            │
                                            │
# These look like normal DataFrame ops:    │
result = df                                 │
  .filter(col("amount") > 100)   ──────►  Catalyst optimizes query plan
  .groupBy("category")           ──────►  Plans hash aggregation
  .agg(sum("revenue"))           ──────►  Plans reduction
  .orderBy(desc("revenue"))      ──────►  Plans sort
                                            │
# ALL of this is still lazy!               │
# Nothing has executed yet.                │
                                            │
result.show()  ◄── ACTION triggers: ───────┤
                                            │
        ┌───────────────────────────────────┤
        │                                   │
        ▼ WITHOUT RAPIDS (CPU)              ▼ WITH RAPIDS (GPU)
        ┌───────────────────┐               ┌───────────────────────┐
        │ JVM Spark Engine  │               │ RAPIDS SQL Plugin     │
        │                   │               │  intercepts plan      │
        │ 1. Read Parquet   │               │                       │
        │    (CPU decode)   │               │ 1. Read Parquet       │
        │ 2. Filter rows    │               │    (GPU decompress!)  │
        │    (CPU scan)     │               │ 2. Filter rows        │
        │ 3. Hash aggregate │               │    (GPU parallel scan)│
        │    (CPU hash map) │               │ 3. Hash aggregate     │
        │ 4. Sort           │               │    (GPU hash table)   │
        │    (CPU timsort)  │               │ 4. Sort               │
        │                   │               │    (GPU radix sort)   │
        │ Time: 10-60s      │               │                       │
        └───────────────────┘               │ Time: 1-6s (5-20x!)  │
                                            └───────────────────────┘
```

**Key insight:** RAPIDS replaces CPU execution with GPU CUDA kernels at the Spark SQL level. Your code is identical - only the execution engine changes.

### Flow C: GPUAccelerator.inference() - Distributed Model Scoring

```
USER CODE                          BRIDGE                    WORKERS
─────────                          ──────                    ───────

predictions = gpu_ops.inference(      │                        │
  df=million_rows,                    │                        │
  model_fn=create_model,              │                        │
  input_columns=["f1","f2",...],      │                        │
)                                     │                        │
        │                             │                        │
        └──────────────────────────►  │                        │
          GPUAccelerator.inference()   │                        │
            │                         │                        │
            ├─ Create pandas_udf      │                        │
            │   (vectorized UDF       │                        │
            │    with model inside)   │                        │
            │                         │                        │
            ├─ df.withColumn( ────────┼──────────────────────► │
            │   "prediction",         │                        │
            │   predict_udf(cols))    │                        │
            │                         │   Spark distributes    │
            │                         │   UDF across workers   │
            │                         │                        │
            │                         │   ┌── Worker 1 ──────┐ │
            │                         │   │                  │ │
            │                         │   │ 1. Load model    │ │
            │                         │   │    (cached once) │ │
            │                         │   │ 2. model.cuda()  │ │
            │                         │   │ 3. For each batch│ │
            │                         │   │    of rows:      │ │
            │                         │   │    • to tensor   │ │
            │                         │   │    • to GPU      │ │
            │                         │   │    • forward()   │ │
            │                         │   │    • to CPU      │ │
            │                         │   │ 4. Return preds  │ │
            │                         │   └──────────────────┘ │
            │                         │                        │
            │                         │   ┌── Worker 2 ──────┐ │
            │                         │   │  (same as above) │ │
            │                         │   └──────────────────┘ │
            │                         │                        │
            └─ Return df with ────────┼────────────────────────┤
               "prediction" column    │   Results combined     │
```

---

## 6. Data Flow

### How Data Moves Through the System

```
                    DATA LIFECYCLE
                    ══════════════

    ┌───────────────────────────────────────────┐
    │  EXTERNAL SOURCE                           │
    │  (Parquet files, CSV, databases, etc.)     │
    └────────────────────┬──────────────────────┘
                         │
                         ▼ spark.read.parquet()
    ┌───────────────────────────────────────────┐
    │  DISTRIBUTED DATAFRAME                     │
    │                                           │
    │  Partition 0 ─── Worker 1                 │
    │  Partition 1 ─── Worker 1                 │
    │  Partition 2 ─── Worker 2                 │
    │  Partition 3 ─── Worker 2                 │
    │                                           │
    │  (Data lives IN MEMORY on workers)        │
    └────────────────────┬──────────────────────┘
                         │
                         ▼ Transformations (lazy)
    ┌───────────────────────────────────────────┐
    │  EXECUTION PLAN (DAG)                      │
    │                                           │
    │  Read → Filter → Join → GroupBy → Sort    │
    │  (Nothing executes until ACTION)          │
    └────────────────────┬──────────────────────┘
                         │
                         ▼ Action (count/show/write)
    ┌───────────────────────────────────────────┐
    │  TASKS DISTRIBUTED TO WORKERS              │
    │                                           │
    │  Worker 1: process partitions 0,1         │
    │  Worker 2: process partitions 2,3         │
    │                                           │
    │  GPU (RAPIDS): accelerates heavy ops      │
    │  CPU: handles logic and I/O               │
    └────────────────────┬──────────────────────┘
                         │
            ┌────────────┼────────────┐
            ▼            ▼            ▼
    ┌─────────────┐ ┌────────┐ ┌──────────────┐
    │  .show()    │ │.count()│ │.write.parquet│
    │  (to screen)│ │(number)│ │(to storage)  │
    └─────────────┘ └────────┘ └──────────────┘
```

### Data Format Choices

| Format | When to Use | GPU Benefit |
|--------|-------------|-------------|
| **Parquet** | Default for analytics. Columnar, compressed, splittable | GPU decompression, columnar scan |
| **CSV** | Raw ingestion from legacy systems | Minimal (CPU parse first) |
| **PyTorch Tensors** | Model training/inference | Native GPU memory |
| **Pandas DataFrame** | Pandas UDFs, vectorized operations | Bridge between Spark and PyTorch |

### Data Transfer Between Python and JVM

```
PySpark DataFrame operations:
  Python API → py4j → JVM Spark → Execute → py4j → Python result

Pandas UDF (vectorized):
  JVM data → PyArrow (zero-copy) → Pandas/NumPy → Process → PyArrow → JVM
  
  This is FAST because PyArrow uses columnar format
  and can do zero-copy transfers (no serialization overhead)
```

---

## 7. GPU Scheduling & Resource Management

### How Spark Allocates GPUs

```
Configuration:
  spark.executor.resource.gpu.amount = 1      (1 GPU per executor)
  spark.task.resource.gpu.amount = 0.25       (4 tasks can share 1 GPU)
  spark.rapids.sql.concurrentGpuTasks = 2     (2 concurrent GPU operations)

Result:
  ┌─── Executor (Worker 1) ───────────────────────────┐
  │                                                    │
  │  CPU: 4 cores → 4 task slots                      │
  │                                                    │
  │  GPU: 1 device                                     │
  │    ├── Task A: uses 25% GPU (RAPIDS filter)       │
  │    ├── Task B: uses 25% GPU (RAPIDS aggregate)    │
  │    ├── Task C: uses 25% GPU (PyTorch inference)   │
  │    └── Task D: waiting for GPU slot               │
  │                                                    │
  │  Memory:                                           │
  │    ├── JVM Heap: 4 GB (Spark data)                │
  │    ├── Python: ~2 GB (PyTorch + NumPy)            │
  │    └── GPU VRAM: shared between RAPIDS + PyTorch  │
  │                                                    │
  └────────────────────────────────────────────────────┘
```

### GPU Memory Sharing (RAPIDS + PyTorch)

```
GPU VRAM (e.g., 16 GB)
├── RAPIDS Pinned Pool: 2 GB (configured)
│   └── Used for: DataFrame operations, sorts, joins
├── PyTorch Allocator: dynamic
│   └── Used for: Model weights, activations, gradients
├── CUDA Context: ~500 MB
│   └── Used for: Driver overhead
└── Available: remainder
    └── Shared between RAPIDS spillover and PyTorch tensors

IMPORTANT: RAPIDS and PyTorch share the same GPU.
The pinnedPool.size config reserves memory for RAPIDS;
the rest is available for PyTorch operations.
Tune this based on your workload ratio (ETL vs training).
```

### CPU vs GPU Decision Matrix (Internal)

When RAPIDS is enabled, Spark automatically decides per-operation:

```
Operation received by Spark SQL:
  │
  ├── Can RAPIDS handle it? ──────── YES ──► Execute on GPU
  │                                            (hash join, agg, sort, etc.)
  │
  └── Fallback to CPU ──────────── NO ───► Execute on CPU
                                            (unsupported ops, UDFs without
                                             pandas_udf, complex string ops)

You can check what ran on GPU vs CPU in the Spark UI (SQL tab)
or via: spark.conf.set("spark.rapids.sql.explain", "ALL")
```

---

## 8. Air-Gapped Deployment Architecture

### Build vs Deploy Topology

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        BUILD ENVIRONMENT (has internet)                       │
│                                                                             │
│  Developer Machine                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. git clone spark-gpu-poc                                          │   │
│  │  2. ./scripts/build-airgapped.sh all                                │   │
│  │     ├── docker build -t spark-gpu-poc:gpu .     (downloads all)     │   │
│  │     ├── docker build -t spark-gpu-poc:cpu .     (downloads all)     │   │
│  │     ├── docker save → .tar.gz                   (package images)    │   │
│  │     └── Copy project files into bundle                              │   │
│  │  3. Output: airgapped-bundle/ (~10-15 GB)                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   │  Transfer via USB / network share
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      TARGET ENVIRONMENT (air-gapped)                          │
│                                                                             │
│  Production Server (NO internet)                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Prerequisites (pre-installed):                                      │   │
│  │    • Docker Engine 24.0+                                            │   │
│  │    • NVIDIA Driver 535+ (for GPU)                                   │   │
│  │    • NVIDIA Container Toolkit                                       │   │
│  │                                                                      │   │
│  │  1. Copy airgapped-bundle/ to server                                │   │
│  │  2. ./load-images.sh                                                │   │
│  │     └── docker load < images/spark-gpu-poc-gpu.tar.gz              │   │
│  │  3. ./scripts/start-cluster.sh                                      │   │
│  │     └── docker compose up -d (no pulls, images already local)      │   │
│  │  4. Run examples / your code                                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### What Gets Baked Into the Image (No Runtime Downloads)

| Layer | Contents | Size |
|-------|----------|------|
| Base OS | Ubuntu 22.04 packages | ~200 MB |
| CUDA Runtime | CUDA 12.2, cuBLAS, cuDNN | ~2.5 GB |
| Java | OpenJDK 17 | ~200 MB |
| Spark | Spark 3.5.1 + Hadoop 3 + RAPIDS JARs | ~500 MB |
| Python packages | PyTorch, PySpark, NumPy, Pandas, etc. | ~4 GB |
| Application | Examples + Bridge + Config | ~50 KB |
| **Total GPU image** | | **~8-10 GB** |
| **Total CPU image** | (no CUDA, CPU PyTorch) | **~3-4 GB** |

---

## Appendix: Key Configuration Files Explained

### spark-defaults.conf (GPU mode)

```properties
# RAPIDS activation - this single line enables GPU acceleration
spark.plugins=com.nvidia.spark.SQLPlugin

# Tell RAPIDS to actually use GPU for SQL operations
spark.rapids.sql.enabled=true

# Reserve 2GB of GPU memory for RAPIDS memory pool
# (prevents fragmentation, like PyTorch's caching allocator)
spark.rapids.memory.pinnedPool.size=2G

# Each executor gets 1 GPU
spark.executor.resource.gpu.amount=1

# Each task uses 25% of a GPU (4 tasks can share 1 GPU)
spark.task.resource.gpu.amount=0.25
```

### docker-compose.yml Key Decisions

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia       # Use NVIDIA runtime
          count: 1             # 1 GPU per container
          capabilities: [gpu]  # GPU compute capability
```

This tells Docker to:
1. Use the NVIDIA container runtime
2. Pass through 1 physical GPU to the container
3. Make CUDA available inside the container

Without this, the container would have no GPU access.

### The Bridge Pattern (Why It Exists)

```
WITHOUT BRIDGE (what Spark code normally looks like):
──────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("MyApp") \
    .master("spark://spark-master:7077") \
    .config("spark.executor.memory", "8g") \
    .config("spark.executor.cores", "4") \
    .config("spark.plugins", "com.nvidia.spark.SQLPlugin") \
    .config("spark.rapids.sql.enabled", "true") \
    .config("spark.rapids.memory.pinnedPool.size", "2G") \
    .config("spark.executor.resource.gpu.amount", "1") \
    .config("spark.task.resource.gpu.amount", "0.25") \
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
    .getOrCreate()

df = spark.read.parquet("data/")
# ... 50 lines of RDD/DataFrame manipulation ...

WITH BRIDGE (what your team writes):
──────────────────────────────────────────────────────
ctx = DistributedContext(num_workers=4, gpus_per_worker=1)
pipeline = SparkDataPipeline(ctx)
data = pipeline.load_parquet("data/")
```

---

## Appendix: Scaling Guide

### From PoC to Production

| PoC (this repo) | Production |
|-----------------|------------|
| 2 workers, 1 master | 10-100 workers + standby master |
| Docker Compose on 1 machine | Kubernetes (spark-on-k8s-operator) |
| Shared Docker volumes | HDFS / S3 / GCS |
| `spark://` standalone | YARN / Kubernetes scheduler |
| Single-run scripts | Airflow / Dagster orchestration |
| Local Parquet files | Delta Lake / Apache Iceberg |

### Horizontal Scaling

```
To add more workers:
  1. Copy docker-compose.yml worker service
  2. Change container_name and ports
  3. docker compose up -d

Spark Master auto-discovers new workers.
Your code doesn't change - Spark redistributes work automatically.
```

### Vertical Scaling

```
To give workers more resources:
  Edit .env:
    SPARK_WORKER_CORES=8      # More CPU parallelism
    SPARK_WORKER_MEMORY=16g   # Larger datasets in memory
  
  For GPU:
    Count: increase to 2+ GPUs per worker
    Or: use A100/H100 with more VRAM for larger models
```
