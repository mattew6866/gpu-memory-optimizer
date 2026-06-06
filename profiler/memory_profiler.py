"""GPU Memory Profiler - Core profiling engine."""

import os
import sys
import time
import json
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict, field
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    """Single memory snapshot."""
    timestamp: str
    device_id: int
    allocated_gb: float
    reserved_gb: float
    free_gb: float
    total_gb: float
    utilization: float


@dataclass
class AllocationRecord:
    """Memory allocation record."""
    timestamp: str
    size_mb: float
    address: str
    stack_trace: List[str]
    is_allocated: bool  # True for allocation, False for free


@dataclass
class ProfilingReport:
    """Profiling report."""
    start_time: str
    end_time: str
    duration_seconds: float
    device_id: int
    device_name: str
    peak_memory_gb: float
    avg_memory_gb: float
    min_memory_gb: float
    total_allocations: int
    total_frees: int
    net_allocations: int
    snapshots: List[MemorySnapshot]
    allocations: List[AllocationRecord]
    leak_candidates: List[Dict[str, Any]]

    def save(self, output_path: str):
        """Save report to JSON."""
        with open(output_path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        logger.info(f"Report saved to {output_path}")

    def visualize(self, output_path: str):
        """Generate HTML visualization."""
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            logger.warning("Plotly not installed. Skipping visualization.")
            return

        # Create figure with secondary y-axis
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Memory Usage Over Time", "Memory Utilization"),
            vertical_spacing=0.15
        )

        # Extract data
        timestamps = [s.timestamp for s in self.snapshots]
        allocated = [s.allocated_gb for s in self.snapshots]
        reserved = [s.reserved_gb for s in self.snapshots]
        utilization = [s.utilization for s in self.snapshots]

        # Add memory usage traces
        fig.add_trace(
            go.Scatter(x=timestamps, y=allocated, name="Allocated",
                      line=dict(color="blue", width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=timestamps, y=reserved, name="Reserved",
                      line=dict(color="orange", width=2)),
            row=1, col=1
        )

        # Add utilization trace
        fig.add_trace(
            go.Scatter(x=timestamps, y=utilization, name="Utilization %",
                      line=dict(color="green", width=2)),
            row=2, col=1
        )

        # Update layout
        fig.update_layout(
            title=f"GPU Memory Profile - {self.device_name}",
            xaxis_title="Time",
            yaxis_title="Memory (GB)",
            yaxis2_title="Utilization (%)",
            height=800,
            showlegend=True
        )

        # Save to HTML
        fig.write_html(output_path)
        logger.info(f"Visualization saved to {output_path}")


class MemoryProfiler:
    """GPU Memory Profiler."""

    def __init__(
        self,
        device_id: int = 0,
        track_allocations: bool = False,
        stack_trace_depth: int = 5,
        sampling_interval: float = 0.1
    ):
        self.device_id = device_id
        self.track_allocations = track_allocations
        self.stack_trace_depth = stack_trace_depth
        self.sampling_interval = sampling_interval

        self.snapshots: List[MemorySnapshot] = []
        self.allocations: List[AllocationRecord] = []
        self.is_running = False
        self.start_time = None
        self.device_name = "Unknown"

        self._backend = self._detect_backend()

    def _detect_backend(self) -> str:
        """Detect GPU backend."""
        try:
            import torch
            if torch.cuda.is_available():
                self.device_name = torch.cuda.get_device_name(self.device_id)
                return "torch"
        except ImportError:
            pass

        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
            self.device_name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(self.device_name, bytes):
                self.device_name = self.device_name.decode()
            return "pynvml"
        except Exception:
            pass

        return "none"

    def _get_memory_info(self) -> MemorySnapshot:
        """Get current memory information."""
        if self._backend == "torch":
            import torch
            allocated = torch.cuda.memory_allocated(self.device_id) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(self.device_id) / (1024 ** 3)
            total = torch.cuda.get_device_properties(self.device_id).total_memory / (1024 ** 3)
            free = total - reserved
            utilization = (allocated / total) * 100 if total > 0 else 0

        elif self._backend == "pynvml":
            import pynvml
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total = mem_info.total / (1024 ** 3)
            allocated = mem_info.used / (1024 ** 3)
            free = mem_info.free / (1024 ** 3)
            reserved = allocated  # Approximation
            utilization = (allocated / total) * 100 if total > 0 else 0

        else:
            allocated = reserved = free = total = utilization = 0.0

        return MemorySnapshot(
            timestamp=datetime.now().isoformat(),
            device_id=self.device_id,
            allocated_gb=round(allocated, 4),
            reserved_gb=round(reserved, 4),
            free_gb=round(free, 4),
            total_gb=round(total, 4),
            utilization=round(utilization, 2)
        )

    def start(self):
        """Start profiling."""
        self.snapshots = []
        self.allocations = []
        self.start_time = datetime.now()
        self.is_running = True
        logger.info(f"Profiling started on device {self.device_id} ({self.device_name})")

    def stop(self) -> ProfilingReport:
        """Stop profiling and generate report."""
        self.is_running = False
        end_time = datetime.now()

        if not self.snapshots:
            logger.warning("No snapshots collected")
            return self._empty_report(end_time)

        # Calculate statistics
        allocated_values = [s.allocated_gb for s in self.snapshots]
        peak_memory = max(allocated_values)
        avg_memory = sum(allocated_values) / len(allocated_values)
        min_memory = min(allocated_values)

        # Detect potential leaks
        leak_candidates = self._detect_leaks()

        # Create report
        report = ProfilingReport(
            start_time=self.start_time.isoformat(),
            end_time=end_time.isoformat(),
            duration_seconds=(end_time - self.start_time).total_seconds(),
            device_id=self.device_id,
            device_name=self.device_name,
            peak_memory_gb=peak_memory,
            avg_memory_gb=avg_memory,
            min_memory_gb=min_memory,
            total_allocations=sum(1 for a in self.allocations if a.is_allocated),
            total_frees=sum(1 for a in self.allocations if not a.is_allocated),
            net_allocations=sum(1 for a in self.allocations if a.is_allocated) - 
                           sum(1 for a in self.allocations if not a.is_allocated),
            snapshots=self.snapshots,
            allocations=self.allocations,
            leak_candidates=leak_candidates
        )

        logger.info(f"Profiling stopped. Peak memory: {peak_memory:.2f} GB")
        return report

    @contextmanager
    def session(self):
        """Context manager for profiling session."""
        self.start()
        try:
            yield self
        finally:
            self.stop()

    def take_snapshot(self):
        """Take a memory snapshot."""
        if self.is_running:
            snapshot = self._get_memory_info()
            self.snapshots.append(snapshot)

    def _detect_leaks(self) -> List[Dict[str, Any]]:
        """Detect potential memory leaks."""
        if len(self.snapshots) < 10:
            return []

        # Simple leak detection: check if memory is consistently increasing
        recent = self.snapshots[-10:]
        allocated = [s.allocated_gb for s in recent]

        # Check if memory is monotonically increasing
        is_increasing = all(allocated[i] <= allocated[i+1] for i in range(len(allocated)-1))

        if is_increasing:
            increase = allocated[-1] - allocated[0]
            if increase > 0.1:  # More than 100MB increase
                return [{
                    "type": "potential_leak",
                    "description": "Memory consistently increasing",
                    "increase_gb": increase,
                    "start_memory": allocated[0],
                    "end_memory": allocated[-1]
                }]

        return []

    def _empty_report(self, end_time: datetime) -> ProfilingReport:
        """Create empty report."""
        return ProfilingReport(
            start_time=self.start_time.isoformat() if self.start_time else "",
            end_time=end_time.isoformat(),
            duration_seconds=0,
            device_id=self.device_id,
            device_name=self.device_name,
            peak_memory_gb=0,
            avg_memory_gb=0,
            min_memory_gb=0,
            total_allocations=0,
            total_frees=0,
            net_allocations=0,
            snapshots=[],
            allocations=[],
            leak_candidates=[]
        )
