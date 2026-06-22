"""
=============================================================================
SparkDataPipeline: Distributed Data Loading with a PyTorch-like API
=============================================================================

Replaces the need to understand Spark DataFrames, partitions, and shuffle.
Your team just thinks about: load → transform → feed to model.

PyTorch equivalent:
    dataset = MyDataset(root="data/")
    transforms = Compose([Normalize(), Augment(), ToTensor()])
    loader = DataLoader(dataset, batch_size=64, num_workers=8, shuffle=True)

Spark-PyTorch Bridge:
    pipeline = SparkDataPipeline(ctx)
    data = pipeline.load_parquet("data/")
    data = pipeline.transform(data, normalize_fn)
    batches = pipeline.to_pytorch_batches(data, batch_size=64)
"""

from typing import Callable, List, Optional, Union, Iterator
import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *

from .context import DistributedContext


class SparkDataPipeline:
    """
    Distributed data pipeline that feels like torch.utils.data.DataLoader.
    
    Handles:
      - Loading from any format (Parquet, CSV, JSON)
      - Automatic partitioning across workers
      - Transformation chaining (like torchvision.transforms.Compose)
      - Converting to PyTorch tensors for training
      - Caching hot data in memory
    
    Examples:
        pipeline = SparkDataPipeline(ctx)
        
        # Load data (like Dataset.__init__)
        df = pipeline.load_parquet("hdfs:///data/features/")
        
        # Transform (like transforms.Compose)
        df = pipeline.normalize(df, columns=["feature_1", "feature_2"])
        df = pipeline.filter_nulls(df)
        
        # Get PyTorch-ready batches
        for batch in pipeline.to_pytorch_batches(df, batch_size=256):
            features, labels = batch
            output = model(features)
    """
    
    def __init__(self, ctx: DistributedContext):
        self.ctx = ctx
        self.spark = ctx.spark
        self._cached_dfs: List[DataFrame] = []
    
    # =========================================================================
    # LOADING (like Dataset.__init__ or datasets.load_dataset)
    # =========================================================================
    
    def load_parquet(self, path: str, columns: Optional[List[str]] = None) -> DataFrame:
        """
        Load data from Parquet files (distributed across cluster).
        
        Like: dataset = datasets.load_dataset("parquet", data_files=path)
        But automatically distributed across all your workers.
        """
        df = self.spark.read.parquet(path)
        if columns:
            df = df.select(*columns)
        self._auto_partition(df)
        return df
    
    def load_csv(self, path: str, header: bool = True, infer_schema: bool = True) -> DataFrame:
        """Load CSV data distributed across cluster."""
        return self.spark.read.csv(path, header=header, inferSchema=infer_schema)
    
    def from_numpy(self, arrays: dict, num_partitions: Optional[int] = None) -> DataFrame:
        """
        Create distributed DataFrame from numpy arrays.
        
        Like: dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        But distributed across all workers.
        
        Args:
            arrays: Dict of column_name -> numpy array
            num_partitions: How many splits (like num_workers in DataLoader)
        """
        import pandas as pd
        
        pdf = pd.DataFrame(arrays)
        df = self.spark.createDataFrame(pdf)
        
        if num_partitions:
            df = df.repartition(num_partitions)
        else:
            df = self._auto_partition(df)
        
        return df
    
    def generate_synthetic(
        self,
        num_rows: int,
        num_features: int = 10,
        num_classes: int = 2,
        noise: float = 0.1,
    ) -> DataFrame:
        """
        Generate synthetic classification data (distributed).
        
        Like: sklearn.datasets.make_classification() but at any scale.
        Generates data in parallel across all workers.
        """
        df = self.spark.range(num_rows)
        
        # Generate features
        for i in range(num_features):
            df = df.withColumn(f"feature_{i}", F.randn() + noise * F.rand())
        
        # Generate label based on feature combination
        feature_sum = sum(F.col(f"feature_{i}") for i in range(min(3, num_features)))
        df = df.withColumn("label", (feature_sum > 0).cast("int"))
        
        return self._auto_partition(df)
    
    # =========================================================================
    # TRANSFORMS (like torchvision.transforms)
    # =========================================================================
    
    def normalize(
        self, 
        df: DataFrame, 
        columns: Optional[List[str]] = None,
        method: str = "standard",  # "standard" (z-score) or "minmax"
    ) -> DataFrame:
        """
        Normalize columns (like transforms.Normalize).
        
        Computes stats across entire distributed dataset, then applies.
        Like BatchNorm but for your raw features.
        """
        if columns is None:
            columns = [f.name for f in df.schema.fields 
                      if isinstance(f.dataType, (FloatType, DoubleType, IntegerType, LongType))
                      and f.name != "label"]
        
        if method == "standard":
            # Compute mean/std across entire dataset (distributed)
            stats = df.select([
                F.mean(c).alias(f"{c}_mean") for c in columns
            ] + [
                F.stddev(c).alias(f"{c}_std") for c in columns
            ]).collect()[0]
            
            for col in columns:
                mean_val = stats[f"{col}_mean"] or 0.0
                std_val = stats[f"{col}_std"] or 1.0
                df = df.withColumn(col, (F.col(col) - mean_val) / std_val)
        
        elif method == "minmax":
            stats = df.select([
                F.min(c).alias(f"{c}_min") for c in columns
            ] + [
                F.max(c).alias(f"{c}_max") for c in columns
            ]).collect()[0]
            
            for col in columns:
                min_val = stats[f"{col}_min"] or 0.0
                max_val = stats[f"{col}_max"] or 1.0
                range_val = max_val - min_val if max_val != min_val else 1.0
                df = df.withColumn(col, (F.col(col) - min_val) / range_val)
        
        return df
    
    def filter_nulls(self, df: DataFrame) -> DataFrame:
        """Drop rows with null values (like filtering invalid samples)."""
        return df.dropna()
    
    def transform(self, df: DataFrame, fn: Callable[[DataFrame], DataFrame]) -> DataFrame:
        """
        Apply a custom transformation function.
        
        Like: dataset = dataset.map(transform_fn)
        Your function receives a DataFrame and returns a DataFrame.
        Spark handles distributing it across workers.
        """
        return fn(df)
    
    def select_features_and_label(
        self,
        df: DataFrame,
        feature_columns: List[str],
        label_column: str = "label",
    ) -> DataFrame:
        """Select only the columns needed for training."""
        return df.select(*feature_columns, label_column)
    
    # =========================================================================
    # PYTORCH CONVERSION (like DataLoader iteration)
    # =========================================================================
    
    def to_pytorch_batches(
        self,
        df: DataFrame,
        batch_size: int = 64,
        feature_columns: Optional[List[str]] = None,
        label_column: str = "label",
    ) -> Iterator:
        """
        Convert distributed DataFrame to PyTorch tensor batches.
        
        Like: for batch in DataLoader(dataset, batch_size=64):
        
        Data flows: Spark Workers → Driver → PyTorch Tensors
        
        For large-scale training, use SparkTrainer instead (keeps data distributed).
        This method is for small-to-medium datasets that fit in driver memory.
        """
        import torch
        
        if feature_columns is None:
            feature_columns = [f.name for f in df.schema.fields 
                             if f.name != label_column 
                             and isinstance(f.dataType, (FloatType, DoubleType, IntegerType, LongType))]
        
        # Collect to driver as numpy (like .numpy() in PyTorch)
        pdf = df.select(*feature_columns, label_column).toPandas()
        
        features = torch.tensor(pdf[feature_columns].values, dtype=torch.float32)
        labels = torch.tensor(pdf[label_column].values, dtype=torch.long)
        
        # Yield batches (like DataLoader)
        num_samples = len(features)
        indices = torch.randperm(num_samples)
        
        for i in range(0, num_samples, batch_size):
            batch_idx = indices[i:i + batch_size]
            yield features[batch_idx], labels[batch_idx]
    
    def to_spark_torch_dataset(
        self,
        df: DataFrame,
        feature_columns: Optional[List[str]] = None,
        label_column: str = "label",
    ):
        """
        Get data reference for distributed training with SparkTrainer.
        Returns metadata needed for workers to read their partition.
        
        Unlike to_pytorch_batches(), data stays distributed on workers.
        Each worker trains on its local partition (like DDP).
        """
        if feature_columns is None:
            feature_columns = [f.name for f in df.schema.fields
                             if f.name != label_column
                             and isinstance(f.dataType, (FloatType, DoubleType, IntegerType, LongType))]
        
        return {
            "dataframe": df,
            "feature_columns": feature_columns,
            "label_column": label_column,
            "num_partitions": df.rdd.getNumPartitions(),
            "num_rows": df.count(),
        }
    
    # =========================================================================
    # CACHING (like pin_memory or keeping tensors on GPU)
    # =========================================================================
    
    def cache(self, df: DataFrame) -> DataFrame:
        """
        Cache DataFrame in cluster memory.
        Like: tensor.pin_memory() or keeping data on GPU between epochs.
        """
        df.cache()
        self._cached_dfs.append(df)
        return df
    
    def uncache_all(self):
        """Release all cached data (like torch.cuda.empty_cache())."""
        for df in self._cached_dfs:
            df.unpersist()
        self._cached_dfs.clear()
    
    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================
    
    def _auto_partition(self, df: DataFrame) -> DataFrame:
        """Automatically partition data across workers (like DistributedSampler)."""
        ideal_partitions = self.ctx.world_size * self.ctx.config.cores_per_worker
        current = df.rdd.getNumPartitions()
        if current < ideal_partitions:
            return df.repartition(ideal_partitions)
        return df
