"""
=============================================================================
Example 1: Spark Basics for PyTorch Developers
=============================================================================

This script introduces Spark concepts using PyTorch analogies you already know.

CONCEPT MAP (PyTorch → Spark):
┌──────────────────────────┬──────────────────────────────────────────────────┐
│ PyTorch                  │ Spark                                            │
├──────────────────────────┼──────────────────────────────────────────────────┤
│ torch.Tensor             │ RDD (Resilient Distributed Dataset)              │
│ torch.utils.data.Dataset │ DataFrame (structured data, like pandas on       │
│                          │ steroids)                                        │
│ DataLoader (batching)    │ Partitions (splits data across workers)          │
│ .to(device)             │ Automatic - Spark handles data placement         │
│ DDP / DistributedData    │ Built-in - Spark is distributed by default      │
│   Parallel               │                                                  │
│ torch.save / torch.load  │ df.write / spark.read                           │
│ GPU memory management    │ Executor memory management                      │
│ model.train()           │ .transform() / .action()                         │
│ Loss backward (lazy)    │ Transformations are lazy (like computation graph) │
│ optimizer.step() (eager) │ Actions trigger computation (like .backward())   │
└──────────────────────────┴──────────────────────────────────────────────────┘

KEY INSIGHT: In PyTorch, you manually manage parallelism (DDP, DataParallel).
In Spark, parallelism is AUTOMATIC. You write code as if it's single-machine,
and Spark distributes it across your cluster.

Run: spark-submit --master spark://spark-master:7077 examples/01_spark_basics_for_pytorch_devs.py
"""

import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, FloatType, IntegerType, StringType
import numpy as np

# =============================================================================
# STEP 1: Create a SparkSession
# Think of this as: torch.distributed.init_process_group() + setting up your device
# =============================================================================
print("=" * 80)
print("STEP 1: Creating SparkSession (like torch.distributed.init_process_group)")
print("=" * 80)

spark = SparkSession.builder \
    .appName("Spark Basics for PyTorch Devs") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

# Show cluster info (like checking torch.cuda.device_count())
sc = spark.sparkContext
print(f"\n✓ Connected to Spark cluster!")
print(f"  Master: {sc.master}")
print(f"  App ID: {sc.applicationId}")
print(f"  Default Parallelism: {sc.defaultParallelism}")
print(f"  (This is like having {sc.defaultParallelism} 'workers' ready)\n")

# =============================================================================
# STEP 2: Creating Data - RDD vs DataFrame
# RDD ≈ raw tensor, DataFrame ≈ structured dataset with schema
# =============================================================================
print("=" * 80)
print("STEP 2: Creating Distributed Data (like creating a Dataset/DataLoader)")
print("=" * 80)

# --- Method A: From Python list (like torch.tensor([1,2,3])) ---
data_list = [(i, f"sample_{i}", np.random.randn(), int(np.random.randint(0, 10)))
             for i in range(10000)]

schema = StructType([
    StructField("id", IntegerType(), False),
    StructField("name", StringType(), False),
    StructField("feature_value", FloatType(), False),
    StructField("label", IntegerType(), False),
])

df = spark.createDataFrame(data_list, schema=schema)

print(f"\n✓ Created DataFrame with {df.count()} rows")
print(f"  Number of partitions: {df.rdd.getNumPartitions()}")
print(f"  (Partitions = how data is split across workers, like DataLoader batches)\n")
print("  Schema (like describing your tensor shapes):")
df.printSchema()
print("  First 5 rows:")
df.show(5)

# =============================================================================
# STEP 3: Transformations (LAZY) - Like building a computation graph
# In PyTorch: you define layers, but nothing runs until forward()
# In Spark: you chain transformations, nothing runs until an ACTION
# =============================================================================
print("=" * 80)
print("STEP 3: Transformations (LAZY - like PyTorch's computation graph)")
print("=" * 80)

# These are ALL lazy - no computation happens yet!
# Like defining: model = nn.Sequential(layer1, layer2, layer3)
transformed = (
    df
    # Filter: like masking invalid samples in your dataset
    .filter(F.col("feature_value") > -2.0)
    # Add column: like adding a derived feature
    .withColumn("feature_squared", F.col("feature_value") ** 2)
    # Group + aggregate: like computing per-class statistics
    .groupBy("label")
    .agg(
        F.count("*").alias("count"),
        F.mean("feature_value").alias("mean_feature"),
        F.stddev("feature_value").alias("std_feature"),
        F.mean("feature_squared").alias("mean_squared"),
    )
    .orderBy("label")
)

print("\n✓ Defined transformation pipeline (nothing executed yet!)")
print("  This is like defining your model architecture - no forward pass yet.")
print(f"\n  Execution Plan (like printing model summary):")
transformed.explain(mode="simple")

# =============================================================================
# STEP 4: Actions (EAGER) - Like calling model.forward() + loss.backward()
# This is when computation actually happens across the cluster
# =============================================================================
print("=" * 80)
print("STEP 4: Actions TRIGGER computation (like .backward() in PyTorch)")
print("=" * 80)

start_time = time.time()

# .show() is an ACTION - this triggers the entire pipeline!
# Like calling: output = model(input); loss = criterion(output, target)
print("\n  Per-label statistics (computed across the cluster):")
transformed.show()

elapsed = time.time() - start_time
print(f"  ⏱  Computation took {elapsed:.2f}s (distributed across all workers)")

# =============================================================================
# STEP 5: Scaling Demo - The Power of Distributed Computing
# This is where Spark shines: same code, but 100x more data
# =============================================================================
print("=" * 80)
print("STEP 5: Scaling Demo - Why Spark beats single-machine PyTorch data prep")
print("=" * 80)

# Generate a larger dataset (imagine this is your training data preprocessing)
NUM_ROWS = 1_000_000
print(f"\n  Generating {NUM_ROWS:,} rows of synthetic ML training data...")

large_data = spark.range(NUM_ROWS) \
    .withColumn("feature_1", F.rand() * 10) \
    .withColumn("feature_2", F.randn() + F.col("id") * 0.001) \
    .withColumn("feature_3", F.rand() * F.rand()) \
    .withColumn("category", (F.col("id") % 50).cast("int")) \
    .withColumn("label", (F.col("feature_1") + F.col("feature_2") > 5).cast("int"))

# Repartition to use all workers (like setting num_workers in DataLoader)
large_data = large_data.repartition(8)

print(f"  Partitions: {large_data.rdd.getNumPartitions()} (data splits across workers)")

# Complex aggregation - runs in PARALLEL across all workers
start_time = time.time()

stats = (
    large_data
    .groupBy("category", "label")
    .agg(
        F.count("*").alias("n_samples"),
        F.mean("feature_1").alias("avg_f1"),
        F.mean("feature_2").alias("avg_f2"),
        F.stddev("feature_1").alias("std_f1"),
        F.percentile_approx("feature_3", 0.5).alias("median_f3"),
    )
    .orderBy("category", "label")
)

# Trigger computation
result_count = stats.count()
elapsed = time.time() - start_time

print(f"\n  ✓ Computed statistics for {result_count} groups in {elapsed:.2f}s")
print(f"    ({NUM_ROWS:,} rows processed in parallel across the cluster)")
print(f"\n  Sample results:")
stats.show(10)

# =============================================================================
# STEP 6: User-Defined Functions (UDFs) - Like custom torch.autograd.Function
# =============================================================================
print("=" * 80)
print("STEP 6: UDFs - Custom Python functions distributed across cluster")
print("=" * 80)

from pyspark.sql.functions import udf, pandas_udf
import pandas as pd

# --- Regular UDF (like a custom activation function) ---
@udf(returnType=FloatType())
def custom_normalize(value):
    """Like a custom normalization layer - runs on each row across cluster."""
    if value is None:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-value)))  # sigmoid

# --- Pandas UDF (VECTORIZED - much faster, like batched operations in PyTorch) ---
@pandas_udf(FloatType())
def vectorized_normalize(series: pd.Series) -> pd.Series:
    """
    Like torch operations on batches - processes entire columns at once.
    This is 10-100x faster than regular UDFs!
    Think: tensor operations vs. Python loops
    """
    return 1.0 / (1.0 + np.exp(-series))

# Apply both and compare
sample = large_data.select("feature_1", "feature_2").limit(100000)

start_time = time.time()
result_regular = sample.withColumn("norm_f1", custom_normalize("feature_1"))
result_regular.count()  # trigger
regular_time = time.time() - start_time

start_time = time.time()
result_vectorized = sample.withColumn("norm_f1", vectorized_normalize("feature_1"))
result_vectorized.count()  # trigger
vectorized_time = time.time() - start_time

print(f"\n  Regular UDF (row-by-row, like Python loop):  {regular_time:.2f}s")
print(f"  Pandas UDF (vectorized, like torch ops):     {vectorized_time:.2f}s")
print(f"  Speedup: {regular_time/max(vectorized_time, 0.001):.1f}x")
print(f"\n  KEY LESSON: Always prefer Pandas UDFs (vectorized)")
print(f"  They work like PyTorch's batched tensor operations vs naive loops.")

# =============================================================================
# STEP 7: Caching (like pinning data in GPU memory)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 7: Caching - Like .pin_memory() or keeping tensors on GPU")
print("=" * 80)

# Without cache: recomputes from scratch each time (like reloading data from disk)
# With cache: keeps data in memory across actions (like pinned memory)

large_data.cache()  # Mark for caching

# First access: computes and caches
start_time = time.time()
large_data.count()
first_access = time.time() - start_time

# Second access: reads from cache (much faster!)
start_time = time.time()
large_data.count()
cached_access = time.time() - start_time

print(f"\n  First access (compute + cache):  {first_access:.2f}s")
print(f"  Cached access (from memory):     {cached_access:.2f}s")
print(f"  Speedup: {first_access/max(cached_access, 0.001):.1f}x")
print(f"\n  Like the difference between loading from disk vs. having data in GPU memory!")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY: Spark Concepts for PyTorch Developers")
print("=" * 80)
print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  What you just saw:                                                         │
│                                                                             │
│  1. SparkSession = distributed runtime (like init_process_group)            │
│  2. DataFrame = distributed dataset with schema (like Dataset + DataLoader) │
│  3. Transformations are LAZY (like building computation graph)              │
│  4. Actions TRIGGER computation (like .backward())                          │
│  5. Data is automatically partitioned across workers (like DDP sharding)    │
│  6. Pandas UDFs = vectorized ops (like tensor operations vs loops)          │
│  7. Caching = keeping hot data in memory (like pinned memory)              │
│                                                                             │
│  WHY THIS MATTERS for your ML workflows:                                    │
│  • Preprocess TBs of data in parallel without writing DDP code              │
│  • Feature engineering at scale with familiar pandas-like API               │
│  • Same code works on laptop and 1000-node cluster                         │
│  • Next: We'll add GPUs to accelerate everything 10-100x                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
""")

# Cleanup
large_data.unpersist()
spark.stop()
print("Done! Check http://localhost:8080 for the Spark Master UI.")
