"""
=============================================================================
Example 3: Distributed PyTorch Training via Spark (Using the Bridge)
=============================================================================

This example shows what YOUR TEAM writes. Notice:
  - No SparkSession, no RDDs, no partitions
  - Pure PyTorch model definition
  - Familiar Trainer pattern (like Lightning / HuggingFace)

Compare this to raw Spark code in example 01 - night and day.

Run:
  spark-submit --master spark://spark-master:7077 \
    examples/03_distributed_training_with_bridge.py
"""

import sys
sys.path.insert(0, "/app/examples")

import torch
import torch.nn as nn

from spark_pytorch_bridge import (
    DistributedContext,
    SparkDataPipeline,
    SparkTrainer,
)


# =============================================================================
# YOUR TEAM WRITES THIS: Normal PyTorch model (nothing Spark-related!)
# =============================================================================

class SimpleClassifier(nn.Module):
    """Standard PyTorch model - your team already knows how to write this."""

    def __init__(self, input_dim=10, hidden_dim=64, num_classes=2):
        super().__init__()
        # Store init args so the bridge can recreate on workers
        self._init_args = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
        }
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.network(x)


# =============================================================================
# MAIN: Look how clean this is!
# =============================================================================

def main():
    print("=" * 70)
    print("  Distributed Training - PyTorch + Spark Bridge")
    print("  (Your team writes pure PyTorch. Spark handles distribution.)")
    print("=" * 70)

    # -----------------------------------------------------------------
    # Step 1: Connect to cluster (one liner)
    # Like: torch.distributed.init_process_group("nccl")
    # -----------------------------------------------------------------
    ctx = DistributedContext(
        num_workers=2,
        gpus_per_worker=1,
        use_gpu=torch.cuda.is_available(),
        app_name="Distributed Training Demo",
    )

    # -----------------------------------------------------------------
    # Step 2: Load and prepare data (familiar pipeline)
    # Like: train_loader = DataLoader(dataset, ...)
    # -----------------------------------------------------------------
    pipeline = SparkDataPipeline(ctx)

    # Generate synthetic data (replace with pipeline.load_parquet in prod)
    train_df = pipeline.generate_synthetic(
        num_rows=100_000,
        num_features=10,
        num_classes=2,
    )

    # Normalize features (like transforms.Normalize)
    train_df = pipeline.normalize(train_df, method="standard")

    # Cache in memory (like pin_memory)
    train_df = pipeline.cache(train_df)

    # Prepare for distributed training
    train_data = pipeline.to_spark_torch_dataset(train_df)

    print(f"\n  Training data ready:")
    print(f"    Rows: {train_data['num_rows']:,}")
    print(f"    Features: {len(train_data['feature_columns'])}")
    print(f"    Partitions: {train_data['num_partitions']}")

    # -----------------------------------------------------------------
    # Step 3: Define model (pure PyTorch - nothing new!)
    # -----------------------------------------------------------------
    model = SimpleClassifier(input_dim=10, hidden_dim=64, num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\n  Model: {model.__class__.__name__}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Optimizer: Adam (lr=0.001)")

    # -----------------------------------------------------------------
    # Step 4: Train! (like trainer.fit in Lightning)
    # Spark distributes data, runs training on each worker's GPU,
    # then aggregates the models. Your team doesn't touch any of that.
    # -----------------------------------------------------------------
    trainer = SparkTrainer(
        ctx=ctx,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
    )

    history = trainer.fit(
        train_data=train_data,
        epochs=5,
        batch_size=128,
    )

    # -----------------------------------------------------------------
    # Step 5: Save checkpoint (standard PyTorch)
    # -----------------------------------------------------------------
    trainer.save_checkpoint("/app/data/model_checkpoint.pt")

    # -----------------------------------------------------------------
    # Step 6: Quick inference demo
    # -----------------------------------------------------------------
    print("\n  Running inference on test batch...")
    test_df = pipeline.generate_synthetic(
        num_rows=1000, num_features=10, num_classes=2
    )
    test_df = pipeline.normalize(test_df, method="standard")

    # Get predictions (small dataset - collect to driver)
    for features, labels in pipeline.to_pytorch_batches(
        test_df, batch_size=1000
    ):
        model.eval()
        with torch.no_grad():
            preds = model(features).argmax(dim=1)
            accuracy = (preds == labels).float().mean()
            print(f"  Test Accuracy: {accuracy:.4f}")
        break

    # -----------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------
    pipeline.uncache_all()
    ctx.stop()

    print("\n" + "=" * 70)
    print("  WHAT JUST HAPPENED (behind the scenes):")
    print("=" * 70)
    print("""
    1. DistributedContext set up a Spark cluster with GPU workers
    2. SparkDataPipeline distributed 100K rows across workers
    3. SparkTrainer:
       - Broadcast model weights to all workers
       - Each worker trained on its LOCAL data partition (on GPU)
       - After training, averaged all worker models together
       - Updated the driver model with averaged weights
    4. You wrote ZERO Spark code. Pure PyTorch.

    YOUR TEAM'S WORKFLOW:
      1. Define model (nn.Module)       - you already know this
      2. ctx = DistributedContext(...)   - one line
      3. pipeline = SparkDataPipeline() - load/transform data
      4. trainer.fit(data, epochs=10)   - train distributed
      5. ctx.stop()                     - cleanup
    """)


if __name__ == "__main__":
    main()
