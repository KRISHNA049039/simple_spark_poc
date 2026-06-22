"""
=============================================================================
Example 4: Hybrid CPU + GPU Pipeline - Real-World ML Workflow
=============================================================================

This is the "full picture" example showing how CPU and GPU work TOGETHER
in a real ML pipeline. Not everything needs a GPU!

THE PATTERN:
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  STAGE 1 (CPU): Data Ingestion & Cleaning                                  │
│    → Read raw files, fix schema, handle nulls, deduplicate                 │
│    → WHY CPU: I/O bound, light transforms, huge data volume                │
│                                                                             │
│  STAGE 2 (CPU): Feature Engineering                                        │
│    → Joins, aggregations, window functions, string processing              │
│    → WHY CPU: Complex logic, many columns, SQL-like operations             │
│    → (Or GPU via RAPIDS if volume is massive - see example 02)             │
│                                                                             │
│  STAGE 3 (GPU): Model Training                                             │
│    → Train PyTorch model on prepared features                              │
│    → WHY GPU: Matrix math, backprop - what GPUs are built for             │
│                                                                             │
│  STAGE 4 (GPU): Batch Inference                                            │
│    → Score millions of rows with trained model                             │
│    → WHY GPU: Parallel forward passes on batches                           │
│                                                                             │
│  STAGE 5 (CPU): Post-processing & Storage                                  │
│    → Join predictions back, apply business rules, write output             │
│    → WHY CPU: Logic-heavy, I/O to storage                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

This mirrors real production ML systems at companies like Netflix, Uber, etc.

Run:
  spark-submit --master spark://spark-master:7077 \
    examples/04_hybrid_cpu_gpu_pipeline.py
"""

import sys
import time

sys.path.insert(0, "/app/examples")

import torch
import torch.nn as nn
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import FloatType

from spark_pytorch_bridge import DistributedContext, SparkDataPipeline, GPUAccelerator


# =============================================================================
# MODEL DEFINITION (Pure PyTorch - your team writes this)
# =============================================================================

class FraudDetector(nn.Module):
    """
    Simple fraud detection model.
    Your team designs the architecture - Spark handles scaling it.
    """

    def __init__(self, input_dim=15, hidden_dim=128, num_classes=2):
        super().__init__()
        self._init_args = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
        }
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_classes),
        )

    def forward(self, x):
        return self.network(x)


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    print("\n" + "=" * 70)
    print("  HYBRID CPU + GPU PIPELINE")
    print("  Real-world ML workflow: Ingest → Features → Train → Score → Store")
    print("=" * 70)

    timings = {}

    # -----------------------------------------------------------------
    # Initialize distributed context
    # -----------------------------------------------------------------
    ctx = DistributedContext(
        num_workers=2,
        gpus_per_worker=1,
        use_gpu=torch.cuda.is_available(),
        app_name="Hybrid CPU+GPU Pipeline",
    )
    pipeline = SparkDataPipeline(ctx)
    gpu_ops = GPUAccelerator(ctx)

    # =================================================================
    # STAGE 1: DATA INGESTION & CLEANING (CPU)
    # =================================================================
    print("\n" + "─" * 70)
    print("  STAGE 1: Data Ingestion & Cleaning [CPU]")
    print("  (I/O bound work - CPU is the right tool)")
    print("─" * 70)

    start = time.time()

    # Simulate raw transaction data (in production: read from S3/HDFS)
    spark = ctx.spark
    NUM_TRANSACTIONS = 500_000

    raw_transactions = spark.range(NUM_TRANSACTIONS) \
        .withColumn("user_id", (F.rand() * 50000).cast("int")) \
        .withColumn("merchant_id", (F.rand() * 2000).cast("int")) \
        .withColumn("amount", F.round(F.abs(F.randn() * 200 + 50), 2)) \
        .withColumn("hour_of_day", (F.rand() * 24).cast("int")) \
        .withColumn("day_of_week", (F.rand() * 7).cast("int")) \
        .withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int")) \
        .withColumn("is_international", (F.rand() < 0.15).cast("int")) \
        .withColumn("device_type",
            F.when(F.rand() < 0.6, "mobile")
             .when(F.rand() < 0.8, "desktop")
             .otherwise("tablet")) \
        .withColumn("country",
            F.when(F.rand() < 0.7, "US")
             .when(F.rand() < 0.85, "UK")
             .when(F.rand() < 0.95, "CA")
             .otherwise("OTHER")) \
        .withColumn("timestamp", F.from_unixtime(
            F.lit(1700000000) + (F.rand() * 86400 * 30).cast("long")
        ))

    # Inject some nulls (real data is messy!)
    raw_transactions = raw_transactions \
        .withColumn("amount",
            F.when(F.rand() < 0.01, None).otherwise(F.col("amount"))) \
        .withColumn("merchant_id",
            F.when(F.rand() < 0.005, None).otherwise(F.col("merchant_id")))

    # CLEANING (CPU operations - schema fixes, null handling, dedup)
    cleaned = raw_transactions \
        .dropna(subset=["amount", "merchant_id"]) \
        .filter(F.col("amount") > 0) \
        .filter(F.col("amount") < 10000) \
        .dropDuplicates(["user_id", "merchant_id", "timestamp"])

    cleaned.cache()
    clean_count = cleaned.count()
    timings["stage1_clean"] = time.time() - start

    print(f"\n  Raw records:     {NUM_TRANSACTIONS:,}")
    print(f"  After cleaning:  {clean_count:,}")
    print(f"  Removed:         {NUM_TRANSACTIONS - clean_count:,} invalid/duplicate rows")
    print(f"  Time: {timings['stage1_clean']:.2f}s [CPU]")

    # =================================================================
    # STAGE 2: FEATURE ENGINEERING (CPU - complex business logic)
    # =================================================================
    print("\n" + "─" * 70)
    print("  STAGE 2: Feature Engineering [CPU]")
    print("  (Joins, windows, aggregations - CPU handles complex logic)")
    print("─" * 70)

    start = time.time()

    # --- User-level features (historical behavior) ---
    user_window = Window.partitionBy("user_id")

    user_features = cleaned \
        .withColumn("user_avg_amount", F.avg("amount").over(user_window)) \
        .withColumn("user_max_amount", F.max("amount").over(user_window)) \
        .withColumn("user_txn_count", F.count("*").over(user_window)) \
        .withColumn("user_unique_merchants",
            F.approx_count_distinct("merchant_id").over(user_window))

    # --- Derived features (domain knowledge) ---
    features = user_features \
        .withColumn("amount_vs_avg",
            F.col("amount") / F.greatest(F.col("user_avg_amount"), F.lit(1.0))) \
        .withColumn("amount_vs_max",
            F.col("amount") / F.greatest(F.col("user_max_amount"), F.lit(1.0))) \
        .withColumn("is_high_amount",
            (F.col("amount") > F.col("user_avg_amount") * 3).cast("int")) \
        .withColumn("is_night", (
            (F.col("hour_of_day") < 6) | (F.col("hour_of_day") > 22)
        ).cast("int")) \
        .withColumn("risk_score_heuristic",
            F.col("amount_vs_avg") * 0.4 +
            F.col("is_international") * 0.3 +
            F.col("is_night") * 0.2 +
            F.col("is_weekend") * 0.1
        )

    # --- Generate synthetic labels (in prod: from fraud investigations) ---
    # Higher risk_score → more likely fraud (simplified)
    features = features.withColumn("is_fraud",
        (F.col("risk_score_heuristic") > 1.5).cast("int"))

    features.cache()
    features.count()
    timings["stage2_features"] = time.time() - start

    # Select model-ready columns
    FEATURE_COLUMNS = [
        "amount", "hour_of_day", "day_of_week", "is_weekend",
        "is_international", "user_avg_amount", "user_max_amount",
        "user_txn_count", "user_unique_merchants", "amount_vs_avg",
        "amount_vs_max", "is_high_amount", "is_night",
        "risk_score_heuristic",
    ]
    LABEL_COLUMN = "is_fraud"

    model_data = features.select(
        *[F.col(c).cast("float") for c in FEATURE_COLUMNS],
        F.col(LABEL_COLUMN).cast("int").alias(LABEL_COLUMN),
    )

    # Show class balance
    class_dist = model_data.groupBy(LABEL_COLUMN).count().collect()
    print(f"\n  Features engineered: {len(FEATURE_COLUMNS)}")
    print(f"  Class distribution:")
    for row in class_dist:
        label_name = "Fraud" if row[LABEL_COLUMN] == 1 else "Normal"
        print(f"    {label_name}: {row['count']:,}")
    print(f"  Time: {timings['stage2_features']:.2f}s [CPU]")

    # =================================================================
    # STAGE 3: MODEL TRAINING (GPU)
    # =================================================================
    print("\n" + "─" * 70)
    print("  STAGE 3: Model Training [GPU]")
    print("  (Matrix math + backprop - GPU territory)")
    print("─" * 70)

    start = time.time()

    # Split data
    train_df, test_df = model_data.randomSplit([0.8, 0.2], seed=42)
    train_df.cache()
    test_df.cache()

    # Convert to PyTorch (small enough to fit in memory for this demo)
    train_batches = list(pipeline.to_pytorch_batches(
        train_df, batch_size=256,
        feature_columns=FEATURE_COLUMNS,
        label_column=LABEL_COLUMN,
    ))

    # Train model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FraudDetector(input_dim=len(FEATURE_COLUMNS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 10
    print(f"\n  Training FraudDetector on {device}...")
    print(f"  Architecture: {sum(p.numel() for p in model.parameters()):,} parameters")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        n_batches = 0

        for features_batch, labels_batch in train_batches:
            features_batch = features_batch.to(device)
            labels_batch = labels_batch.to(device)

            optimizer.zero_grad()
            output = model(features_batch)
            loss = criterion(output, labels_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 2 == 0:
            avg_loss = epoch_loss / n_batches
            print(f"    Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

    timings["stage3_train"] = time.time() - start
    print(f"\n  Training complete in {timings['stage3_train']:.2f}s [GPU]")

    # =================================================================
    # STAGE 4: BATCH INFERENCE AT SCALE (GPU via Spark)
    # =================================================================
    print("\n" + "─" * 70)
    print("  STAGE 4: Batch Inference [GPU, distributed via Spark]")
    print("  (Score ALL transactions using trained model, across GPUs)")
    print("─" * 70)

    start = time.time()

    # This is where Spark + GPU really shines:
    # Score millions of rows using GPU, distributed across workers

    # Save model weights for distribution to workers
    model_state = model.state_dict()
    input_dim = len(FEATURE_COLUMNS)

    # Create a model factory for the GPU accelerator
    def create_model():
        m = FraudDetector(input_dim=input_dim)
        m.load_state_dict(model_state)
        return m

    # Use GPUAccelerator for distributed inference
    scored = gpu_ops.inference(
        df=model_data,
        model_fn=create_model,
        input_columns=FEATURE_COLUMNS,
        output_column="fraud_probability",
        batch_size=1024,
    )

    scored.cache()
    scored_count = scored.count()
    timings["stage4_inference"] = time.time() - start

    print(f"\n  Scored {scored_count:,} transactions")
    print(f"  Time: {timings['stage4_inference']:.2f}s [GPU distributed]")
    print(f"  Throughput: {scored_count/timings['stage4_inference']:,.0f} predictions/sec")

    # =================================================================
    # STAGE 5: POST-PROCESSING & BUSINESS RULES (CPU)
    # =================================================================
    print("\n" + "─" * 70)
    print("  STAGE 5: Post-processing & Business Rules [CPU]")
    print("  (Logic-heavy decisions - CPU handles branching well)")
    print("─" * 70)

    start = time.time()

    # Apply business rules on top of model predictions
    final_output = scored \
        .withColumn("risk_level",
            F.when(F.col("fraud_probability") > 0.9, "CRITICAL")
             .when(F.col("fraud_probability") > 0.7, "HIGH")
             .when(F.col("fraud_probability") > 0.4, "MEDIUM")
             .otherwise("LOW")) \
        .withColumn("action",
            F.when(F.col("risk_level") == "CRITICAL", "BLOCK_IMMEDIATELY")
             .when(F.col("risk_level") == "HIGH", "REQUIRE_2FA")
             .when(F.col("risk_level") == "MEDIUM", "FLAG_FOR_REVIEW")
             .otherwise("ALLOW"))

    # Summary statistics
    action_summary = final_output.groupBy("risk_level", "action") \
        .agg(
            F.count("*").alias("transaction_count"),
            F.sum("amount").alias("total_amount"),
            F.avg("fraud_probability").alias("avg_score"),
        ) \
        .orderBy(F.desc("avg_score"))

    print("\n  Risk Level Summary:")
    action_summary.show(truncate=False)

    # Write final output
    final_output.select(
        "user_id", "amount", "fraud_probability", "risk_level", "action"
    ).write.mode("overwrite").parquet("/app/data/fraud_scores")

    timings["stage5_postprocess"] = time.time() - start
    print(f"  Time: {timings['stage5_postprocess']:.2f}s [CPU]")
    print(f"  Output saved to /app/data/fraud_scores/")

    # =================================================================
    # PIPELINE SUMMARY
    # =================================================================
    total_time = sum(timings.values())

    print("\n" + "=" * 70)
    print("  PIPELINE EXECUTION SUMMARY")
    print("=" * 70)
    print(f"""
┌────────────────────────────────────────────────────────────────────────┐
│  Stage                      │ Device │ Time     │ % of Total          │
├─────────────────────────────┼────────┼──────────┼─────────────────────┤
│  1. Ingest & Clean          │  CPU   │ {timings['stage1_clean']:>6.2f}s  │ {timings['stage1_clean']/total_time*100:>5.1f}%              │
│  2. Feature Engineering     │  CPU   │ {timings['stage2_features']:>6.2f}s  │ {timings['stage2_features']/total_time*100:>5.1f}%              │
│  3. Model Training          │  GPU   │ {timings['stage3_train']:>6.2f}s  │ {timings['stage3_train']/total_time*100:>5.1f}%              │
│  4. Batch Inference         │  GPU   │ {timings['stage4_inference']:>6.2f}s  │ {timings['stage4_inference']/total_time*100:>5.1f}%              │
│  5. Post-process & Store    │  CPU   │ {timings['stage5_postprocess']:>6.2f}s  │ {timings['stage5_postprocess']/total_time*100:>5.1f}%              │
├─────────────────────────────┼────────┼──────────┼─────────────────────┤
│  TOTAL                      │  Both  │ {total_time:>6.2f}s  │ 100.0%              │
└────────────────────────────────────────────────────────────────────────┘

  KEY TAKEAWAYS:

  1. CPU stages (ingest, features, post-process) handle I/O and complex logic
  2. GPU stages (training, inference) handle heavy math on large batches
  3. Spark ORCHESTRATES both - distributes work across your cluster
  4. Same pipeline code runs on 1 machine or 100 machines

  FOR YOUR TEAM:
    ┌───────────────────────────────────────────────────────────────────┐
    │  You own: Model architecture + Feature logic + Business rules    │
    │  Spark handles: Distribution, parallelism, GPU scheduling,      │
    │                 fault tolerance, data movement                   │
    └───────────────────────────────────────────────────────────────────┘
""")

    # Cleanup
    cleaned.unpersist()
    features.unpersist()
    train_df.unpersist()
    test_df.unpersist()
    scored.unpersist()
    ctx.stop()


if __name__ == "__main__":
    main()
