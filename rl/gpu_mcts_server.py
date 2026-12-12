"""Background RTX 4060 FP16 CUDA-Graph inference server for C++ Virtual-Loss Batched MCTS.

Usage:
    with GpuMctsServer("policies/gpu_combat_net.pt") as srv:
        with ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(run_seed, seeds))
        print(srv.stats())
"""

import os
import threading
import time

if os.name == "nt" and os.path.isdir(r"C:\msys64\ucrt64\bin"):
    os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import slaythespire as sts
from rl.gpu_combat_net import GpuInferenceService


class GpuMctsServer:
    def __init__(self, checkpoint_path, max_batch=256, target_batch=128, wait_ms=0.35, use_fp16=True):
        self.checkpoint_path = str(checkpoint_path)
        self.max_batch = int(max_batch)
        self.target_batch = int(target_batch)
        self.wait_ms = float(wait_ms)
        self.service = GpuInferenceService(self.checkpoint_path, use_fp16=use_fp16, max_batch=self.max_batch)
        self._stop_evt = threading.Event()
        self._thread = None
        self.total_batches = 0
        self.total_evals = 0
        self.total_gpu_sec = 0.0

    def _loop(self):
        while not self._stop_evt.is_set():
            tok, ints_np, floats_np = sts.gpu_broker_poll_batch(
                self.max_batch, self.target_batch, self.wait_ms
            )
            if tok == 0 or ints_np.shape[0] == 0:
                continue
            t0 = time.perf_counter()
            out_np = self.service.eval_packed(ints_np, floats_np)
            self.total_gpu_sec += time.perf_counter() - t0
            self.total_batches += 1
            self.total_evals += int(ints_np.shape[0])
            sts.gpu_broker_complete_batch(tok, out_np)

    def start(self):
        self._stop_evt.clear()
        sts.gpu_broker_start()
        self._thread = threading.Thread(target=self._loop, name="RTX4060-MCTS-Server", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop_evt.set()
        sts.gpu_broker_stop()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def stats(self):
        avg_b = self.total_evals / max(1, self.total_batches)
        rate = self.total_evals / max(1e-6, self.total_gpu_sec)
        return {
            "batches": self.total_batches,
            "evals": self.total_evals,
            "avg_batch": round(avg_b, 1),
            "gpu_sec": round(self.total_gpu_sec, 2),
            "gpu_evals_per_sec": int(rate),
        }

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
