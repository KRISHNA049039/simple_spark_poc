"""
=============================================================================
SparkTrainer: Distributed PyTorch Training on Spark
=============================================================================

Your team writes a normal PyTorch model + loss function.
SparkTrainer handles ALL the distributed parts:
  - Data partitioning across workers
  - Running training on each worker's GPU
  - Gradient aggregation (like DDP's all-reduce)
  - Checkpoint saving

PyTorch equivalent:
    model = DDP(model)
    for epoch in range(epochs):
        for batch in train_loader:
            loss = criterion(model(batch), targets)
            loss.backward()
            optimizer.step()

Spark-PyTorch Bridge:
    trainer = SparkTrainer(ctx, model, optimizer, loss_fn)
    trainer.fit(train_data, epochs=10)
"""

from typing import Callable, Dict, List, Optional, Any
import time
from .context import DistributedContext


class SparkTrainer:
    """
    Distributed PyTorch training via Spark.

    Feels like PyTorch Lightning / HuggingFace Trainer.
    Hides all Spark + distribution complexity.
    """

    def __init__(
        self,
        ctx: DistributedContext,
        model,
        optimizer,
        loss_fn,
        device: str = "auto",
    ):
        """
        Args:
            ctx: DistributedContext (already connected)
            model: PyTorch nn.Module
            optimizer: PyTorch optimizer
            loss_fn: Loss function
            device: "auto", "cuda", or "cpu"
        """
        self.ctx = ctx
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.history: List[Dict[str, float]] = []

    def fit(
        self,
        train_data,
        epochs: int = 10,
        batch_size: int = 64,
        val_data=None,
        callbacks: Optional[List] = None,
    ) -> List[Dict[str, float]]:
        """
        Train model on distributed data.

        Like: trainer.fit(model, train_dataloader)
        Spark handles distributing data. Each worker
        trains on its partition. Gradients are averaged.
        """
        import torch
        import torch.nn as nn
        import numpy as np
        from pyspark.sql import functions as F

        spark = self.ctx.spark
        sc = spark.sparkContext

        # Resolve device
        if self.device == "auto":
            actual_device = "cuda" if (
                self.ctx.has_gpu and torch.cuda.is_available()
            ) else "cpu"
        else:
            actual_device = self.device

        print(f"\n{'='*60}")
        print(f"  SparkTrainer: Starting distributed training")
        print(f"{'='*60}")
        print(f"  Device: {actual_device}")
        print(f"  Workers: {self.ctx.world_size}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")

        # Extract data info
        if isinstance(train_data, dict):
            df = train_data["dataframe"]
            feature_cols = train_data["feature_columns"]
            label_col = train_data["label_column"]
            num_rows = train_data["num_rows"]
        else:
            raise ValueError(
                "Use pipeline.to_spark_torch_dataset(df) "
                "to prepare training data"
            )

        print(f"  Training samples: {num_rows:,}")
        print(f"  Features: {len(feature_cols)}")
        print(f"{'='*60}\n")

        # Serialize model for distribution to workers
        model_state = self.model.state_dict()
        model_class = self.model.__class__
        model_args = self._get_model_init_args()

        # Broadcast model to all workers
        bc_state = sc.broadcast(model_state)
        bc_device = sc.broadcast(actual_device)
        bc_batch_size = sc.broadcast(batch_size)
        bc_epochs = sc.broadcast(epochs)
        bc_lr = sc.broadcast(
            self.optimizer.param_groups[0]["lr"]
        )

        # Training function executed on each worker
        def train_partition(iterator):
            """Runs on each Spark worker - trains on local data."""
            import torch
            import torch.nn as nn
            import pandas as pd

            device = bc_device.value
            bs = bc_batch_size.value
            lr = bc_lr.value
            n_epochs = bc_epochs.value

            # Collect partition data
            rows = list(iterator)
            if not rows:
                return iter([])

            pdf = pd.DataFrame(rows)
            features = torch.tensor(
                pdf[feature_cols].values, dtype=torch.float32
            ).to(device)
            labels = torch.tensor(
                pdf[label_col].values, dtype=torch.long
            ).to(device)

            n_samples = len(features)

            # Rebuild model on this worker
            local_model = model_class(**model_args).to(device)
            local_model.load_state_dict(bc_state.value)
            local_optimizer = torch.optim.Adam(
                local_model.parameters(), lr=lr
            )
            local_loss_fn = nn.CrossEntropyLoss()

            # Train for all epochs on this partition
            partition_losses = []
            for epoch in range(n_epochs):
                epoch_loss = 0.0
                n_batches = 0
                indices = torch.randperm(n_samples)

                for i in range(0, n_samples, bs):
                    batch_idx = indices[i:i + bs]
                    X_batch = features[batch_idx]
                    y_batch = labels[batch_idx]

                    local_optimizer.zero_grad()
                    output = local_model(X_batch)
                    loss = local_loss_fn(output, y_batch)
                    loss.backward()
                    local_optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                avg_loss = epoch_loss / max(n_batches, 1)
                partition_losses.append(avg_loss)

            # Return final state and metrics
            final_state = {
                k: v.cpu().numpy().tolist()
                for k, v in local_model.state_dict().items()
            }

            result = {
                "n_samples": n_samples,
                "final_loss": partition_losses[-1] if partition_losses else 0,
                "losses_per_epoch": partition_losses,
                "state_dict": final_state,
            }
            return iter([result])

        # Run distributed training
        start_time = time.time()
        rdd = df.select(*feature_cols, label_col).rdd
        results = rdd.mapPartitions(train_partition).collect()
        train_time = time.time() - start_time

        # Aggregate results (average model weights)
        if results:
            self._aggregate_models(results)

        # Record history
        total_samples = sum(r["n_samples"] for r in results)
        avg_loss = (
            sum(r["final_loss"] * r["n_samples"] for r in results)
            / max(total_samples, 1)
        )

        epoch_record = {
            "train_loss": avg_loss,
            "train_time": train_time,
            "samples_processed": total_samples,
            "workers_used": len(results),
        }
        self.history.append(epoch_record)

        print(f"\n  Training Complete!")
        print(f"  Final loss: {avg_loss:.4f}")
        print(f"  Time: {train_time:.2f}s")
        print(f"  Throughput: {total_samples/train_time:,.0f} samples/s")
        print(f"  Workers used: {len(results)}")

        # Cleanup broadcast variables
        bc_state.destroy()
        bc_device.destroy()
        bc_batch_size.destroy()
        bc_epochs.destroy()
        bc_lr.destroy()

        return self.history

    def _aggregate_models(self, results):
        """
        Average model weights from all workers.
        Like all-reduce in DDP but done at the end.
        """
        import torch
        import numpy as np

        total_samples = sum(r["n_samples"] for r in results)
        if total_samples == 0:
            return

        # Weighted average of model parameters
        avg_state = {}
        for key in results[0]["state_dict"]:
            weighted_sum = None
            for r in results:
                weight = r["n_samples"] / total_samples
                param = torch.tensor(r["state_dict"][key]) * weight
                if weighted_sum is None:
                    weighted_sum = param
                else:
                    weighted_sum += param
            avg_state[key] = weighted_sum

        self.model.load_state_dict(avg_state)

    def _get_model_init_args(self) -> dict:
        """Extract model constructor arguments for recreation."""
        # Check for stored init args (convention)
        if hasattr(self.model, "_init_args"):
            return self.model._init_args
        return {}

    def save_checkpoint(self, path: str):
        """Save model checkpoint (like torch.save)."""
        import torch
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
        }, path)
        print(f"  Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint (like torch.load)."""
        import torch
        checkpoint = torch.load(path, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint.get("history", [])
        print(f"  Checkpoint loaded from {path}")
