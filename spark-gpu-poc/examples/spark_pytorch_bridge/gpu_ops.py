"""
=============================================================================
GPUAccelerator: Run GPU operations across the Spark cluster
=============================================================================

For when you want to run custom CUDA/PyTorch operations at scale
without thinking about Spark internals.

PyTorch equivalent:
    results = []
    for batch in dataloader:
        batch = batch.to("cuda")
        result = model(batch)
        results.append(result)

Spark-PyTorch Bridge:
    accelerator = GPUAccelerator(ctx)
    results = accelerator.map_gpu(data, my_torch_function)
"""

from typing import Callable, List, Optional, Any
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
from .context import DistributedContext


class GPUAccelerator:
    """
    Run arbitrary PyTorch GPU operations distributed across
    the Spark cluster.

    This is the escape hatch for custom GPU kernels, model
    inference, or any operation your team already has in
    PyTorch that you want to scale out.
    """

    def __init__(self, ctx: DistributedContext):
        self.ctx = ctx
        self.spark = ctx.spark

    def map_gpu(
        self,
        df: DataFrame,
        fn: Callable,
        input_columns: List[str],
        output_schema: StructType,
        batch_size: int = 1024,
    ) -> DataFrame:
        """
        Apply a PyTorch GPU function across all partitions.

        Like: results = [fn(batch.cuda()) for batch in loader]
        But distributed across the cluster's GPUs.

        Args:
            df: Input DataFrame
            fn: Function(pandas.DataFrame) -> pandas.DataFrame
                Receives a batch, should use torch ops on GPU
            input_columns: Columns to pass to fn
            output_schema: Schema of output DataFrame
            batch_size: Rows per GPU batch

        Example:
            def embed_text(pdf):
                import torch
                with torch.no_grad():
                    inputs = tokenizer(
                        pdf["text"].tolist(), return_tensors="pt"
                    ).to("cuda")
                    embeddings = model(**inputs).last_hidden_state
                pdf["embedding"] = embeddings.cpu().numpy().tolist()
                return pdf

            result = accelerator.map_gpu(
                df, embed_text,
                input_columns=["text"],
                output_schema=output_schema
            )
        """
        from pyspark.sql.functions import pandas_udf, PandasUDFType

        @pandas_udf(output_schema, PandasUDFType.GROUPED_MAP)
        def gpu_worker(pdf):
            return fn(pdf)

        # Group into chunks for GPU processing
        df_with_group = df.select(*input_columns).withColumn(
            "_batch_group",
            (F.monotonically_increasing_id() % (
                df.count() // batch_size + 1
            )).cast("int"),
        )

        return df_with_group.groupBy("_batch_group").apply(gpu_worker)

    def inference(
        self,
        df: DataFrame,
        model_fn: Callable,
        input_columns: List[str],
        output_column: str = "prediction",
        batch_size: int = 512,
    ) -> DataFrame:
        """
        Run model inference on GPU across the cluster.

        Like: predictions = model(inputs.cuda())
        But on millions of rows distributed across GPUs.

        Args:
            df: Input data
            model_fn: Function that returns a loaded model
                      (called once per worker)
            input_columns: Feature columns
            output_column: Name for prediction column
            batch_size: Rows per inference batch
        """
        from pyspark.sql.functions import pandas_udf
        import pandas as pd

        @pandas_udf(FloatType())
        def predict_udf(*cols):
            import torch
            import numpy as np

            # Load model once per worker (cached)
            if not hasattr(predict_udf, "_model"):
                predict_udf._model = model_fn()
                predict_udf._model.eval()
                if torch.cuda.is_available():
                    predict_udf._model = predict_udf._model.cuda()

            model = predict_udf._model
            device = next(model.parameters()).device

            # Stack input columns into tensor
            data = np.column_stack([c.values for c in cols])
            tensor = torch.tensor(data, dtype=torch.float32).to(device)

            # Batch inference
            results = []
            with torch.no_grad():
                for i in range(0, len(tensor), batch_size):
                    batch = tensor[i:i + batch_size]
                    output = model(batch)
                    if output.dim() > 1:
                        output = output.argmax(dim=1)
                    results.append(output.cpu().numpy())

            return pd.Series(np.concatenate(results).astype(float))

        col_refs = [F.col(c) for c in input_columns]
        return df.withColumn(output_column, predict_udf(*col_refs))

    def batch_transform(
        self,
        df: DataFrame,
        transform_fn: Callable,
        input_col: str,
        output_col: str,
        return_type=FloatType(),
    ) -> DataFrame:
        """
        Apply a vectorized GPU transform to a single column.

        Like: output = custom_kernel(input_tensor.cuda())
        But on a DataFrame column distributed across GPUs.
        """
        from pyspark.sql.functions import pandas_udf
        import pandas as pd

        @pandas_udf(return_type)
        def transform_udf(series: pd.Series) -> pd.Series:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tensor = torch.tensor(
                series.values, dtype=torch.float32
            ).to(device)
            result = transform_fn(tensor)
            return pd.Series(result.cpu().numpy())

        return df.withColumn(output_col, transform_udf(F.col(input_col)))
