"""GPU Monitor - Real-time GPU & system resource monitoring backend."""

import os
import json
import time
import asyncio
from datetime import datetime
from typing import Any
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import psutil

try:
    from pynvml import (
        nvmlInit, nvmlShutdown, nvmlDeviceGetCount,
        nvmlDeviceGetHandleByIndex, nvmlDeviceGetName,
        nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetTemperature, NVML_TEMPERATURE_GPU,
        nvmlDeviceGetPowerUsage, nvmlDeviceGetFanSpeed,
        nvmlDeviceGetClockInfo, NVML_CLOCK_GRAPHICS,
        nvmlDeviceGetPcieThroughput, NVML_PCIE_UTIL_TX_BYTES,
        nvmlDeviceGetEncoderUtilization, nvmlDeviceGetDecoderUtilization,
        nvmlDeviceGetComputeRunningProcesses, nvmlDeviceGetProcessUtilization,
        NVMLError
    )
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False

# State
_gpu_available = False
_gpu_info = []


def _bytes_to_gb(b: int) -> float:
    return round(b / (1024 ** 3), 2)


def _init_gpu() -> bool:
    """Try to initialize NVML and detect GPUs."""
    global _gpu_available, _gpu_info
    if not NVML_AVAILABLE:
        return False
    try:
        nvmlInit()
        count = nvmlDeviceGetCount()
        _gpu_info = []
        for i in range(count):
            handle = nvmlDeviceGetHandleByIndex(i)
            name = nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode('utf-8')
            _gpu_info.append({"index": i, "name": name, "handle": handle})
        _gpu_available = True
        return True
    except Exception:
        _gpu_available = False
        return False


def get_gpu_status() -> list[dict]:
    """Get real-time GPU metrics."""
    if not _gpu_available:
        return []
    results = []
    for info in _gpu_info:
        handle = info["handle"]
        gpu_data = {
            "index": info["index"],
            "name": info["name"],
            "available": True,
        }
        try:
            util = nvmlDeviceGetUtilizationRates(handle)
            gpu_data["gpu_utilization"] = util.gpu
            gpu_data["memory_utilization"] = util.memory
        except Exception:
            gpu_data["gpu_utilization"] = None
            gpu_data["memory_utilization"] = None

        try:
            mem = nvmlDeviceGetMemoryInfo(handle)
            gpu_data["memory_total_gb"] = _bytes_to_gb(mem.total)
            gpu_data["memory_used_gb"] = _bytes_to_gb(mem.used)
            gpu_data["memory_free_gb"] = _bytes_to_gb(mem.free)
            gpu_data["memory_used_percent"] = round(mem.used / mem.total * 100, 1) if mem.total > 0 else 0
        except Exception:
            gpu_data["memory_total_gb"] = None
            gpu_data["memory_used_gb"] = None
            gpu_data["memory_free_gb"] = None
            gpu_data["memory_used_percent"] = None

        try:
            gpu_data["temperature_c"] = nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU)
        except Exception:
            gpu_data["temperature_c"] = None

        try:
            gpu_data["power_draw_w"] = round(nvmlDeviceGetPowerUsage(handle) / 1000, 1)
        except Exception:
            gpu_data["power_draw_w"] = None

        try:
            gpu_data["fan_speed_percent"] = nvmlDeviceGetFanSpeed(handle)
        except Exception:
            gpu_data["fan_speed_percent"] = None

        try:
            gpu_data["clock_mhz"] = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_GRAPHICS)
        except Exception:
            gpu_data["clock_mhz"] = None

        try:
            procs = nvmlDeviceGetComputeRunningProcesses(handle)
            gpu_data["processes"] = len(procs)
        except Exception:
            gpu_data["processes"] = 0

        results.append(gpu_data)
    return results


def get_system_status() -> dict:
    """Get system-level metrics."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    net_io = psutil.net_io_counters()

    return {
        "cpu_percent": cpu_percent,
        "cpu_count": psutil.cpu_count(),
        "memory_total_gb": round(mem.total / (1024**3), 2),
        "memory_used_gb": round(mem.used / (1024**3), 2),
        "memory_percent": mem.percent,
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_used_gb": round(disk.used / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_percent": round(disk.used / disk.total * 100, 1),
        "network_sent_mb": round(net_io.bytes_sent / (1024**2), 2),
        "network_recv_mb": round(net_io.bytes_recv / (1024**2), 2),
        "boot_time": datetime.fromtimestamp(psutil.boot_time()).isoformat(),
    }


# FastAPI App
@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_gpu()
    yield
    if _gpu_available:
        try:
            nvmlShutdown()
        except Exception:
            pass

app = FastAPI(title="VideoGen Enhancer Monitor", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/dashboard")
def dashboard() -> dict:
    """Return full dashboard data."""
    gpus = get_gpu_status()
    system = get_system_status()

    # Count running tasks by scanning process list for training/inference
    running_tasks = 0
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = ' '.join(proc.info['cmdline'] or [])
            if 'train' in cmd.lower() or 'inference' in cmd.lower() or 'python' in cmd.lower():
                if any(x in cmd for x in ['video', 'avatar', 'ltx', 'diffusion', 'torch']):
                    running_tasks += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return {
        "gpus": gpus,
        "gpu_available": _gpu_available,
        "gpu_count": len(gpus),
        "system": system,
        "running_tasks": running_tasks,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/gpu")
def gpu_status() -> list[dict]:
    return get_gpu_status()


@app.get("/api/tasks")
def tasks() -> list[dict]:
    """Scan system for actual training/inference processes."""
    results = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time', 'cpu_percent', 'memory_info']):
        try:
            cmd = ' '.join(proc.info['cmdline'] or [])
            if not cmd:
                continue
            if any(k in cmd.lower() for k in ['train', 'inference', 'python']):
                if any(k in cmd.lower() for k in ['video', 'avatar', 'ltx', 'diffusion', 'torch', 'gen']):
                    results.append({
                        "id": str(proc.info['pid']),
                        "name": proc.info['name'] or "unknown",
                        "command": cmd[:120],
                        "pid": proc.info['pid'],
                        "started": datetime.fromtimestamp(proc.info['create_time']).isoformat() if proc.info['create_time'] else None,
                        "cpu_percent": proc.info['cpu_percent'],
                        "memory_mb": round(proc.info['memory_info'].rss / (1024**2), 1) if proc.info['memory_info'] else 0,
                        "status": "running",
                    })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return results


@app.get("/api/system")
def system_status() -> dict:
    return get_system_status()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
