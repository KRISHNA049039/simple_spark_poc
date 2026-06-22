"""
=============================================================================
Spark-PyTorch Bridge: Distributed Computing Made Familiar
=============================================================================

This package hides all Spark complexity behind a PyTorch-like API.
Your team writes normal PyTorch code. The bridge handles:
  - Cluster setup and teardown
  - Data distribution across workers
  - GPU allocation and scheduling
  - Collecting results back to driver

USAGE:
    from spark_pytorch_bridge import DistributedContext, SparkDataPipeline, SparkTrainer

    # 1. Create distributed context (like torch.distributed.init_process_group)
    ctx = DistributedContext(gpus_per_worker=1, num_workers=2)

    # 2. Build data pipeline (like DataLoader but distributed)
    pipeline = SparkDataPipeline(ctx)
    train_df = pipeline.load_parquet("data/train/")
    train_df = pipeline.transform(train_df, my_feature_fn)

    # 3. Distributed training (like Trainer in HuggingFace / PyTorch Lightning)
    trainer = SparkTrainer(ctx, model, optimizer, loss_fn)
    trainer.fit(train_df, epochs=10)

    # 4. Cleanup
    ctx.stop()
"""

from .context import DistributedContext
from .data_pipeline import SparkDataPipeline
from .trainer import SparkTrainer
from .gpu_ops import GPUAccelerator

__all__ = [
    "DistributedContext",
    "SparkDataPipeline", 
    "SparkTrainer",
    "GPUAccelerator",
]
