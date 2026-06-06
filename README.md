# GPU Memory Optimizer 🧠

Advanced GPU memory profiling, optimization, and management toolkit for ML/AI workloads on AMD ROCm and NVIDIA CUDA.

## Overview

This repository provides tools and utilities for profiling, analyzing, and optimizing GPU memory usage in machine learning workloads. Specifically designed for AMD Instinct GPUs (MI300X, MI250, MI210) with ROCm support.

## 🎯 Features

- **Real-time Memory Monitoring**: Track GPU memory usage with high precision
- **Memory Leak Detection**: Automatic detection of memory leaks in training/inference
- **Memory Optimization**: Suggestions for reducing memory footprint
- **Profiling Reports**: Detailed HTML/PDF reports with visualizations
- **Multi-GPU Support**: Monitor and optimize across multiple GPUs
- **ROCm Specific**: Optimizations for AMD memory hierarchy

## 📁 Repository Structure

```
gpu-memory-optimizer/
├── profiler/
│   ├── memory_profiler.py        # Core profiling engine
│   ├── leak_detector.py          # Memory leak detection
│   ├── allocation_tracker.py     # Track memory allocations
│   └── visualization.py          # Generate charts and graphs
├── optimizer/
│   ├── memory_optimizer.py       # Optimization suggestions
│   ├── gradient_checkpointing.py # Gradient checkpointing utils
│   ├── model_pruning.py          # Model pruning for memory
│   └── quantization_helper.py    # Quantization memory calculator
├── tools/
│   ├── monitor_cli.py            # CLI monitoring tool
│   ├── report_generator.py       # Generate HTML reports
│   ├── benchmark.py              # Memory benchmark suite
│   └── compare_runs.py           # Compare different runs
├── configs/
│   ├── profiling_config.yaml     # Profiling settings
│   └── optimization_config.yaml  # Optimization settings
├── examples/
│   ├── pytorch_profiling.py      # PyTorch profiling example
│   ├── tensorflow_profiling.py   # TensorFlow profiling example
│   └── vllm_profiling.py         # vLLM serving profiling
├── tests/
│   ├── test_profiler.py
│   ├── test_optimizer.py
│   └── test_leak_detector.py
├── requirements.txt
├── setup.py
└── LICENSE
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/mattew6866/gpu-memory-optimizer.git
cd gpu-memory-optimizer

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```python
from profiler import MemoryProfiler
from optimizer import MemoryOptimizer

# Start profiling
profiler = MemoryProfiler(device_id=0)
profiler.start()

# Your ML code here
model = load_model()
output = model(input_data)

# Stop profiling and get report
report = profiler.stop()
report.save("memory_report.html")

# Get optimization suggestions
optimizer = MemoryOptimizer(model)
suggestions = optimizer.analyze()
for suggestion in suggestions:
    print(f"- {suggestion.description}")
    print(f"  Potential savings: {suggestion.memory_saved_mb:.1f} MB")
```

### Command Line Interface

```bash
# Real-time monitoring
python tools/monitor_cli.py --device 0 --interval 0.5

# Profile a script
python tools/monitor_cli.py --profile script.py --output report.html

# Generate optimization report
python tools/report_generator.py --input profiling_data.json --output report.html

# Benchmark memory usage
python tools/benchmark.py --model meta-llama/Llama-3-8B --backend vllm
```

## 📊 Memory Profiling

### PyTorch Profiling

```python
from profiler import MemoryProfiler
import torch

profiler = MemoryProfiler(
    device_id=0,
    track_allocations=True,
    stack_trace_depth=10
)

with profiler.session() as session:
    model = torch.nn.Linear(1000, 1000).cuda()
    x = torch.randn(32, 1000).cuda()
    output = model(x)
    loss = output.sum()
    loss.backward()

# Generate report
report = session.get_report()
report.visualize("pytorch_memory.html")
```

### vLLM Serving Profiling

```python
from profiler import MemoryProfiler
from vllm import LLM

profiler = MemoryProfiler(device_id=0)

with profiler.session() as session:
    llm = LLM(
        model="meta-llama/Llama-3-8B",
        gpu_memory_utilization=0.95
    )
    
    outputs = llm.generate(["Hello, world!"] * 10)

report = session.get_report()
print(f"Peak memory: {report.peak_memory_gb:.2f} GB")
print(f"Average memory: {report.avg_memory_gb:.2f} GB")
```

## 🔍 Memory Leak Detection

```python
from profiler import LeakDetector

detector = LeakDetector(
    threshold_mb=10,  # Alert if memory increases by 10MB
    check_interval=5  # Check every 5 seconds
)

detector.start()

# Your training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        train_step(batch)
    
    # Check for leaks
    if detector.check():
        print(f"Memory leak detected at epoch {epoch}")
        print(detector.get_report())
        break

detector.stop()
```

## 💡 Optimization Suggestions

### Automatic Analysis

```python
from optimizer import MemoryOptimizer

optimizer = MemoryOptimizer(model)

# Get all suggestions
suggestions = optimizer.analyze()

# Categories of suggestions
for category in ["gradient_checkpointing", "mixed_precision", "model_pruning"]:
    cat_suggestions = optimizer.get_suggestions(category)
    for s in cat_suggestions:
        print(f"[{category}] {s.description}")
        print(f"  Potential savings: {s.memory_saved_mb:.1f} MB")
        print(f"  Implementation: {s.implementation}")
```

### Sample Optimization Report

```
=== GPU Memory Optimization Report ===

Model: Llama-3-8B
GPU: AMD MI300X (192GB HBM3)
Current memory usage: 16.2 GB

Optimization Suggestions:
1. Enable gradient checkpointing
   - Potential savings: 4.8 GB (29.6%)
   - Impact on speed: ~10% slower
   
2. Use mixed precision (FP16)
   - Potential savings: 8.1 GB (50.0%)
   - Impact on speed: ~5% faster
   
3. Apply activation checkpointing
   - Potential savings: 2.4 GB (14.8%)
   - Impact on speed: ~15% slower

4. Use Flash Attention 2
   - Potential savings: 1.2 GB (7.4%)
   - Impact on speed: ~20% faster

Total potential savings: 16.5 GB (101.9%)
Recommended configuration: Mixed precision + Flash Attention 2
Estimated final memory usage: 7.1 GB
```

## 📈 Memory Benchmarking

```python
from tools.benchmark import MemoryBenchmark

benchmark = MemoryBenchmark(
    model_name="meta-llama/Llama-3-8B",
    backend="vllm",
    batch_sizes=[1, 4, 8, 16, 32],
    sequence_lengths=[128, 256, 512, 1024, 2048, 4096]
)

results = benchmark.run()
results.plot("memory_benchmark.png")
results.save("benchmark_results.json")
```

## 🔧 ROCm-Specific Optimizations

### MI300X Memory Hierarchy

```python
# Optimize for MI300X's 192GB HBM3
from optimizer import ROCmOptimizer

rocm_optimizer = ROCmOptimizer(
    gpu_model="MI300X",
    total_memory_gb=192
)

# Get ROCm-specific suggestions
suggestions = rocm_optimizer.analyze(model)
for s in suggestions:
    print(f"- {s.description}")
```

### Environment Variables

```bash
# ROCm memory optimization
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export GPU_MAX_HW_QUEUES=2
```

## 🤝 Contributing

Contributions are welcome! Please read the [contribution guidelines](CONTRIBUTING.md) first.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- AMD ROCm team for GPU computing platform
- PyTorch team for memory profiling tools
- NVIDIA for CUDA memory optimization techniques
