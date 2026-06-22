"""
=============================================================================
Example 2: Spark + GPU with RAPIDS - Accelerated ETL
=============================================================================

This demonstrates how NVIDIA RAPIDS accelerates Spark operations on GPUs.

FOR PYTORCH DEVELOPERS:
Think of RAPIDS as "cuDNN but for data processing." Just like cuDNN accelerates
neural network operations behind the scenes, RAPIDS accelerates DataFrame 
operations (joins, aggregations, sorts) on GPU - with NO code changes.

HOW IT WORKS:
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  Normal Spark:   DataFrame ops → CPU execution (Java/Python)                │
│  RAPIDS Spark:   DataFrame ops → GPU execution (CUDA kernels)               │
│                                                                             │
│  Your code stays EXACTLY the same. RAPIDS is a Spark plugin that            │
│  intercepts operations and runs them on GPU automatically.                  │
│                                                                             │
│  It's like switching from CPU PyTorch to CUDA PyTorch:                      │
│    CPU: tensor = torch.randn(1000, 1000)                                    │
│    GPU: tensor = torch.randn(1000, 1000).cuda()  ← same ops, way faster    │
│                                                                             │
│  With RAPIDS, you don't even need the .cuda() call - it's automatic!       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

OPERATIONS ACCELERATED BY RAPIDS ON GPU:
  - Joins (hash join, sort-merge join)
  - Aggregations (group by, window functions)
  - Sorting
  - Filtering
  - Type casting
  - String operations
  - CSV/Parquet/ORC reading and writing

Run (GPU mode):
  spark-submit --master spark://spark-master:7077 \\
    --conf spark.plugins=com.nvidia.spark.SQLPlugin \\
    --conf spark.rapids.sql.enabled=true \\
    examples/02_spark_gpu_rapids_etl.py

Run (CPU fallback - for comparison):
  spark-submit --master spark://spark-master:7077 \\
    examples/02_spark_gpu_rapids_etl.py --cpu-only
"""

import sys
import time
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.window import Window

# =============================================================================
# Parse Arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--cpu-only", action="store_true", help="Run in CPU-only mode")
parser.add_argument("--rows", type=int, default=5_000_000, help="Number of rows to process")
args, _ = parser.parse_known_args()

USE_GPU = not args.cpu_only
NUM_ROWS = args.rows

# =============================================================================
# STEP 1: Initialize Spark with GPU configuration
# =============================================================================
print("=" * 80)
print(f"RAPIDS GPU-Accelerated ETL Pipeline")
print(f"Mode: {'GPU (RAPIDS)' if USE_GPU else 'CPU only'}")
print(f"Data size: {NUM_ROWS:,} rows")
print("=" * 80)

builder = SparkSession.builder \
    .appName(f"RAPIDS ETL Demo ({'GPU' if USE_GPU else 'CPU'})") \
    .config("spark.sql.adaptive.enabled", "true")

if USE_GPU:
    # These configs enable RAPIDS GPU acceleration
    # Think of this like setting CUDA_VISIBLE_DEVICES and enabling cuDNN
    builder = builder \
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin") \
        .config("spark.rapids.sql.enabled", "true") \
        .config("spark.rapids.memory.pinnedPool.size", "2G") \
        .config("spark.sql.files.maxPartitionBytes", "512m") \
        .config("spark.rapids.sql.concurrentGpuTasks", "2")

spark = builder.getOrCreate()

print(f"\n✓ SparkSession created ({'RAPIDS GPU plugin active' if USE_GPU else 'CPU mode'})")

# =============================================================================
# STEP 2: Generate Synthetic E-Commerce Dataset
# Simulates a real ETL pipeline (Extract-Transform-Load)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 2: Generating synthetic e-commerce data")
print("         (Like generating a large training dataset)")
print("=" * 80)

start_gen = time.time()

# --- Transactions table (main fact table) ---
transactions = spark.range(NUM_ROWS) \
    .withColumn("user_id", (F.rand() * 100000).cast("int")) \
    .withColumn("product_id", (F.rand() * 5000).cast("int")) \
    .withColumn("category_id", (F.col("product_id") % 50).cast("int")) \
    .withColumn("price", F.round(F.rand() * 500 + 5, 2)) \
    .withColumn("quantity", (F.rand() * 5 + 1).cast("int")) \
    .withColumn("total", F.round(F.col("price") * F.col("quantity"), 2)) \
    .withColumn("timestamp", F.from_unixtime(
        F.lit(1700000000) + (F.rand() * 86400 * 90).cast("long")
    )) \
    .withColumn("payment_method", 
        F.when(F.rand() < 0.4, "credit_card")
         .when(F.rand() < 0.6, "debit_card")
         .when(F.rand() < 0.8, "paypal")
         .otherwise("crypto")) \
    .withColumn("region",
        F.when(F.rand() < 0.3, "north")
         .when(F.rand() < 0.5, "south")
         .when(F.rand() < 0.7, "east")
         .otherwise("west"))

# --- Users dimension table ---
users = spark.range(100000) \
    .withColumnRenamed("id", "user_id") \
    .withColumn("user_name", F.concat(F.lit("user_"), F.col("user_id"))) \
    .withColumn("signup_days_ago", (F.rand() * 1000).cast("int")) \
    .withColumn("user_tier",
        F.when(F.col("signup_days_ago") > 365, "gold")
         .when(F.col("signup_days_ago") > 180, "silver")
         .otherwise("bronze"))

# --- Products dimension table ---
products = spark.range(5000) \
    .withColumnRenamed("id", "product_id") \
    .withColumn("product_name", F.concat(F.lit("product_"), F.col("product_id"))) \
    .withColumn("brand", F.concat(F.lit("brand_"), (F.col("product_id") % 100).cast("string"))) \
    .withColumn("weight_kg", F.round(F.rand() * 20 + 0.1, 2))

gen_time = time.time() - start_gen
print(f"\n  ✓ Generated data in {gen_time:.2f}s:")
print(f"    Transactions: {NUM_ROWS:,} rows")
print(f"    Users:        100,000 rows")
print(f"    Products:     5,000 rows")

# Cache for fair benchmarking
transactions.cache()
transactions.count()
users.cache()
users.count()
products.cache()
products.count()

# =============================================================================
# STEP 3: ETL Pipeline - Joins (GPU-accelerated with RAPIDS)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 3: JOIN Operations")
print("        (RAPIDS accelerates hash joins on GPU - like batched matrix ops)")
print("=" * 80)

start_time = time.time()

# Join transactions with users and products
# In PyTorch terms: like combining embeddings from different tables
enriched = transactions \
    .join(users, on="user_id", how="left") \
    .join(products, on="product_id", how="left")

# Force materialization
enriched_count = enriched.count()
join_time = time.time() - start_time

print(f"\n  ✓ Joined {NUM_ROWS:,} transactions with users + products")
print(f"    Result: {enriched_count:,} enriched rows")
print(f"    Time: {join_time:.2f}s")
print(f"    Throughput: {NUM_ROWS/join_time:,.0f} rows/sec")

# =============================================================================
# STEP 4: Complex Aggregations (massively parallel on GPU)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 4: Complex Aggregations")
print("        (Like computing batch statistics - but across millions of groups)")
print("=" * 80)

start_time = time.time()

# Multi-dimensional aggregation
# This is like computing per-class metrics in your model evaluation
revenue_analytics = enriched \
    .groupBy("region", "user_tier", "payment_method", "category_id") \
    .agg(
        F.count("*").alias("num_transactions"),
        F.sum("total").alias("total_revenue"),
        F.avg("total").alias("avg_order_value"),
        F.max("total").alias("max_order"),
        F.min("total").alias("min_order"),
        F.stddev("total").alias("std_order"),
        F.countDistinct("user_id").alias("unique_customers"),
        F.sum("quantity").alias("total_items_sold"),
    )

agg_count = revenue_analytics.count()
agg_time = time.time() - start_time

print(f"\n  ✓ Computed aggregations across {agg_count:,} groups")
print(f"    Time: {agg_time:.2f}s")
print(f"    (8 metrics × {agg_count:,} groups from {NUM_ROWS:,} rows)")

print("\n  Sample output:")
revenue_analytics.orderBy(F.desc("total_revenue")).show(10, truncate=False)

# =============================================================================
# STEP 5: Window Functions (GPU-accelerated ranking and running totals)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 5: Window Functions")
print("        (Like computing attention scores - relative to a context window)")
print("=" * 80)

start_time = time.time()

# Window: rank users by spending within each region
user_window = Window.partitionBy("region").orderBy(F.desc("total_spend"))

user_spending = enriched \
    .groupBy("region", "user_id", "user_tier") \
    .agg(
        F.sum("total").alias("total_spend"),
        F.count("*").alias("num_orders"),
    ) \
    .withColumn("rank_in_region", F.rank().over(user_window)) \
    .withColumn("percentile", F.percent_rank().over(user_window)) \
    .filter(F.col("rank_in_region") <= 10)  # Top 10 per region

window_count = user_spending.count()
window_time = time.time() - start_time

print(f"\n  ✓ Computed window functions (ranking {100000} users per region)")
print(f"    Time: {window_time:.2f}s")
print(f"    Top spenders per region:")
user_spending.orderBy("region", "rank_in_region").show(20)

# =============================================================================
# STEP 6: String Operations + Complex Filtering (GPU-accelerated)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 6: String & Filter Operations")
print("        (Text processing at scale - like tokenization but for structured data)")
print("=" * 80)

start_time = time.time()

# Complex filtering and string manipulation
high_value_analysis = enriched \
    .filter(
        (F.col("total") > 100) &
        (F.col("user_tier").isin("gold", "silver")) &
        (F.col("region") != "west")
    ) \
    .withColumn("order_category",
        F.when(F.col("total") > 1000, "premium")
         .when(F.col("total") > 500, "high")
         .when(F.col("total") > 200, "medium")
         .otherwise("standard")
    ) \
    .withColumn("brand_upper", F.upper(F.col("brand"))) \
    .withColumn("description", F.concat(
        F.col("user_name"), F.lit(" bought "),
        F.col("product_name"), F.lit(" ("),
        F.col("order_category"), F.lit(")")
    )) \
    .groupBy("order_category") \
    .agg(
        F.count("*").alias("count"),
        F.sum("total").alias("revenue"),
        F.avg("total").alias("avg_value"),
    )

high_value_analysis.show()
filter_time = time.time() - start_time

print(f"  ✓ Complex filter + string ops completed in {filter_time:.2f}s")

# =============================================================================
# STEP 7: Write Results (GPU-accelerated Parquet encoding)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 7: Write Results to Parquet")
print("        (Like torch.save but for DataFrames - columnar format, compressed)")
print("=" * 80)

start_time = time.time()

# Write enriched data to Parquet (columnar format, great for analytics)
enriched.write \
    .mode("overwrite") \
    .partitionBy("region") \
    .parquet("/app/data/enriched_transactions")

write_time = time.time() - start_time
print(f"\n  ✓ Wrote {enriched_count:,} rows to Parquet in {write_time:.2f}s")
print(f"    Partitioned by region (like sharding data for distributed training)")
print(f"    Output: /app/data/enriched_transactions/")

# =============================================================================
# BENCHMARK SUMMARY
# =============================================================================
total_time = join_time + agg_time + window_time + filter_time + write_time

print("\n" + "=" * 80)
print(f"BENCHMARK SUMMARY ({'GPU RAPIDS' if USE_GPU else 'CPU'})")
print("=" * 80)
print(f"""
┌─────────────────────────────────────────────────────────────────────────────┐
│  Operation                │  Time        │  Throughput                      │
├───────────────────────────┼──────────────┼──────────────────────────────────┤
│  Joins (3-way)            │  {join_time:>6.2f}s     │  {NUM_ROWS/join_time:>12,.0f} rows/s          │
│  Aggregations (8 metrics) │  {agg_time:>6.2f}s     │  {NUM_ROWS/agg_time:>12,.0f} rows/s          │
│  Window Functions         │  {window_time:>6.2f}s     │  computed rankings              │
│  Filters + Strings        │  {filter_time:>6.2f}s     │  {NUM_ROWS/filter_time:>12,.0f} rows/s          │
│  Write Parquet            │  {write_time:>6.2f}s     │  {enriched_count/write_time:>12,.0f} rows/s          │
├───────────────────────────┼──────────────┼──────────────────────────────────┤
│  TOTAL                    │  {total_time:>6.2f}s     │  {NUM_ROWS:,} rows processed     │
└─────────────────────────────────────────────────────────────────────────────┘

  Mode: {'RAPIDS GPU - Operations run on NVIDIA GPU via CUDA kernels' if USE_GPU else 'CPU only - Standard Spark execution'}
  
  TO COMPARE: Run this script with --cpu-only flag to see the difference!
  
  TYPICAL SPEEDUPS WITH RAPIDS GPU:
    • Joins:        3-10x faster
    • Aggregations: 5-20x faster  
    • Sorting:      3-8x faster
    • File I/O:     2-5x faster (GPU-accelerated decompression)
    
  WHY THIS MATTERS FOR ML:
    • Data preprocessing is often 80% of ML pipeline time
    • GPU-accelerated ETL means faster iteration on features
    • Same GPUs used for training can preprocess data between runs
""")

# Cleanup
transactions.unpersist()
users.unpersist()
products.unpersist()
spark.stop()
print("Done!")
