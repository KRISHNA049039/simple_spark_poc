"""
=============================================================================
DistributedContext: One-liner cluster setup
=============================================================================

Replaces all the Spark boilerplate (SparkSession, configs, RAPIDS, etc.)
with a single familiar call.

PyTorch equivalent:
    torch.distributed.init_process_group(backend="nccl", world_size=4)

Spark-PyTorch Bridge:
    ctx = DistributedContext(num_workers=4, gpus_per_worker=1)
"""

from dataclasses import dataclass, field
from typing import Optional
from pyspark.sql import SparkSession


@dataclass
class ClusterConfig:
    """Configuration for the distributed cluster (sensible defaults included)."""
    
    # --- Resources (like setting CUDA_VISIBLE_DEVICES + num_workers) ---
    num_workers: int = 2
    gpus_per_worker: int = 1
    cores_per_worker: int = 4
    memory_per_worker: str = "4g"
    driver_memory: str = "4g"
    
    # --- GPU Settings ---
    use_gpu: bool = True
    gpu_memory_pool: str = "2G"
    
    # --- Master URL (auto-detected in Docker cluster) ---
    master_url: str = "spark://spark-master:7077"
    
    # --- App name (shows in Spark UI) ---
    app_name: str = "PyTorch-Spark-App"


class DistributedContext:
    """
    One-liner distributed environment setup.
    
    Think of this as combining:
      - torch.distributed.init_process_group()
      - torch.cuda.set_device()
      - Setting up NCCL backend
      
    All in one clean call.
    
    Examples:
        # GPU cluster (like DDP with NCCL)
        ctx = DistributedContext(num_workers=4, gpus_per_worker=1)
        
        # CPU-only cluster (like Gloo backend)
        ctx = DistributedContext(num_workers=8, use_gpu=False)
        
        # Local mode for debugging (like running without DDP)
        ctx = DistributedContext.local()
    """
    
    def __init__(
        self,
        num_workers: int = 2,
        gpus_per_worker: int = 1,
        cores_per_worker: int = 4,
        memory_per_worker: str = "4g",
        use_gpu: bool = True,
        master_url: str = "spark://spark-master:7077",
        app_name: str = "PyTorch-Spark-App",
    ):
        self.config = ClusterConfig(
            num_workers=num_workers,
            gpus_per_worker=gpus_per_worker,
            cores_per_worker=cores_per_worker,
            memory_per_worker=memory_per_worker,
            use_gpu=use_gpu,
            master_url=master_url,
            app_name=app_name,
        )
        self._spark: Optional[SparkSession] = None
        self._initialize()
    
    @classmethod
    def local(cls, use_gpu: bool = False, app_name: str = "PyTorch-Spark-Local"):
        """
        Local mode for quick testing (like running model on single GPU without DDP).
        No cluster required.
        """
        ctx = cls.__new__(cls)
        ctx.config = ClusterConfig(
            num_workers=1,
            gpus_per_worker=1 if use_gpu else 0,
            use_gpu=use_gpu,
            master_url="local[*]",
            app_name=app_name,
        )
        ctx._spark = None
        ctx._initialize()
        return ctx
    
    def _initialize(self):
        """Set up Spark session with all the complexity hidden."""
        builder = SparkSession.builder \
            .appName(self.config.app_name) \
            .master(self.config.master_url) \
            .config("spark.driver.memory", self.config.driver_memory) \
            .config("spark.executor.memory", self.config.memory_per_worker) \
            .config("spark.executor.cores", self.config.cores_per_worker) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        
        if self.config.use_gpu:
            builder = self._configure_gpu(builder)
        
        self._spark = builder.getOrCreate()
        self._print_status()
    
    def _configure_gpu(self, builder):
        """Configure RAPIDS GPU acceleration (hidden from user)."""
        return builder \
            .config("spark.plugins", "com.nvidia.spark.SQLPlugin") \
            .config("spark.rapids.sql.enabled", "true") \
            .config("spark.rapids.memory.pinnedPool.size", self.config.gpu_memory_pool) \
            .config("spark.executor.resource.gpu.amount", str(self.config.gpus_per_worker)) \
            .config("spark.task.resource.gpu.amount", "0.25") \
            .config("spark.rapids.sql.concurrentGpuTasks", "2")
    
    def _print_status(self):
        """Show cluster status (like printing CUDA device info)."""
        sc = self._spark.sparkContext
        mode = "GPU (RAPIDS)" if self.config.use_gpu else "CPU"
        print(f"\n{'='*60}")
        print(f"  Distributed Context Initialized")
        print(f"{'='*60}")
        print(f"  Mode:        {mode}")
        print(f"  Master:      {sc.master}")
        print(f"  Workers:     {self.config.num_workers}")
        print(f"  Cores/worker:{self.config.cores_per_worker}")
        print(f"  Memory/worker:{self.config.memory_per_worker}")
        if self.config.use_gpu:
            print(f"  GPUs/worker: {self.config.gpus_per_worker}")
        print(f"  Parallelism: {sc.defaultParallelism}")
        print(f"{'='*60}\n")
    
    @property
    def spark(self) -> SparkSession:
        """Access underlying SparkSession (for advanced users only)."""
        return self._spark
    
    @property
    def world_size(self) -> int:
        """Total number of workers (like torch.distributed.get_world_size())."""
        return self.config.num_workers
    
    @property
    def has_gpu(self) -> bool:
        """Whether GPU acceleration is enabled."""
        return self.config.use_gpu
    
    def stop(self):
        """Cleanup (like torch.distributed.destroy_process_group())."""
        if self._spark:
            self._spark.stop()
            self._spark = None
            print("✓ Distributed context stopped.")
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.stop()
