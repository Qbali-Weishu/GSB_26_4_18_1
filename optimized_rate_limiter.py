import threading
import time
import math
import collections
import queue
import sys
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import statistics


@dataclass
class SystemMetrics:
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    network_io_load: float = 0.0
    disk_io_load: float = 0.0
    gc_pause_time: float = 0.0
    active_threads: int = 0
    queue_depth: int = 0


class EWMA:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self._value = 0.0
        self._initialized = False

    def update(self, new_value: float) -> float:
        if not self._initialized:
            self._value = new_value
            self._initialized = True
        else:
            self._value = self.alpha * new_value + (1.0 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        return self._value

    def reset(self):
        self._value = 0.0
        self._initialized = False


class SlidingWindowStats:
    def __init__(self, window_size: int = 10000):
        self.window_size = window_size
        self._values = collections.deque(maxlen=window_size)
        self._lock = threading.Lock()

    def add(self, value: float):
        with self._lock:
            self._values.append(value)

    def get_stats(self) -> Dict[str, float]:
        with self._lock:
            if not self._values:
                return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'count': 0}
            values = list(self._values)
            return {
                'mean': statistics.mean(values),
                'std': statistics.stdev(values) if len(values) > 1 else 0.0,
                'min': min(values),
                'max': max(values),
                'count': len(values)
            }

    def clear(self):
        with self._lock:
            self._values.clear()


class PrometheusMetrics:
    def __init__(self):
        self._metrics: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, labels: Optional[Dict[str, str]] = None, value: float = 1.0):
        with self._lock:
            key = self._make_key(name, labels)
            if key not in self._metrics:
                self._metrics[key] = {'type': 'counter', 'value': 0.0, 'name': name, 'labels': labels or {}}
            self._metrics[key]['value'] += value

    def set(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        with self._lock:
            key = self._make_key(name, labels)
            if key not in self._metrics:
                self._metrics[key] = {'type': 'gauge', 'value': 0.0, 'name': name, 'labels': labels or {}}
            self._metrics[key]['value'] = value

    def observe(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        with self._lock:
            key = self._make_key(name, labels)
            if key not in self._metrics:
                self._metrics[key] = {'type': 'histogram', 'values': [], 'name': name, 'labels': labels or {}}
            self._metrics[key]['values'].append(value)

    def _make_key(self, name: str, labels: Optional[Dict[str, str]]) -> str:
        if labels:
            sorted_labels = sorted(labels.items())
            label_str = ','.join(f'{k}={v}' for k, v in sorted_labels)
            return f'{name}:{label_str}'
        return name

    def format_prometheus(self) -> str:
        with self._lock:
            lines = []
            for key, metric in self._metrics.items():
                name = metric['name']
                labels = metric['labels']
                label_str = ''
                if labels:
                    sorted_labels = sorted(labels.items())
                    label_str = '{' + ','.join(f'{k}="{v}"' for k, v in sorted_labels) + '}'
                
                if metric['type'] == 'counter':
                    lines.append(f'# HELP {name} Counter metric')
                    lines.append(f'# TYPE {name} counter')
                    lines.append(f'{name}{label_str} {metric["value"]}')
                elif metric['type'] == 'gauge':
                    lines.append(f'# HELP {name} Gauge metric')
                    lines.append(f'# TYPE {name} gauge')
                    lines.append(f'{name}{label_str} {metric["value"]}')
                elif metric['type'] == 'histogram':
                    values = metric['values']
                    if values:
                        lines.append(f'# HELP {name} Histogram metric')
                        lines.append(f'# TYPE {name} histogram')
                        for p in [0.5, 0.9, 0.95, 0.99]:
                            idx = int(len(values) * p)
                            val = sorted(values)[min(idx, len(values) - 1)]
                            lines.append(f'{name}_bucket{{quantile="{p}"}}{label_str} {val}')
                        lines.append(f'{name}_count{label_str} {len(values)}')
                        lines.append(f'{name}_sum{label_str} {sum(values)}')
            return '\n'.join(lines) + '\n'

    def reset(self):
        with self._lock:
            self._metrics.clear()


class MultiDimensionalLoadScorer:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or {
            'cpu': 0.35,
            'memory': 0.25,
            'network': 0.15,
            'disk': 0.10,
            'gc': 0.10,
            'threads': 0.05
        }
        self._normalize_weights()

    def _normalize_weights(self):
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def calculate_load_score(self, metrics: SystemMetrics) -> float:
        scores = {
            'cpu': self._score_cpu(metrics.cpu_usage),
            'memory': self._score_memory(metrics.memory_usage),
            'network': self._score_network(metrics.network_io_load),
            'disk': self._score_disk(metrics.disk_io_load),
            'gc': self._score_gc(metrics.gc_pause_time),
            'threads': self._score_threads(metrics.active_threads)
        }
        
        total_score = 0.0
        for dim, score in scores.items():
            total_score += score * self.weights.get(dim, 0.0)
        
        return max(0.0, min(1.0, total_score))

    def _score_cpu(self, cpu: float) -> float:
        if cpu < 50:
            return 0.0
        elif cpu < 70:
            return (cpu - 50) / 40.0
        elif cpu < 85:
            return 0.5 + (cpu - 70) / 60.0
        else:
            return 1.0

    def _score_memory(self, memory: float) -> float:
        if memory < 60:
            return 0.0
        elif memory < 80:
            return (memory - 60) / 40.0
        elif memory < 90:
            return 0.5 + (memory - 80) / 20.0
        else:
            return 1.0

    def _score_network(self, network: float) -> float:
        if network < 70:
            return 0.0
        elif network < 90:
            return (network - 70) / 40.0
        else:
            return 1.0

    def _score_disk(self, disk: float) -> float:
        if disk < 70:
            return 0.0
        elif disk < 90:
            return (disk - 70) / 40.0
        else:
            return 1.0

    def _score_gc(self, gc_time: float) -> float:
        if gc_time < 50:
            return 0.0
        elif gc_time < 200:
            return (gc_time - 50) / 300.0
        else:
            return 1.0

    def _score_threads(self, threads: int) -> float:
        max_threads = 1000
        if threads < max_threads * 0.5:
            return 0.0
        elif threads < max_threads * 0.8:
            return (threads - max_threads * 0.5) / (max_threads * 0.6)
        else:
            return 1.0


class AdaptiveController:
    def __init__(
        self,
        base_rate: float,
        base_capacity: int,
        min_rate_ratio: float = 0.2,
        min_capacity_ratio: float = 0.3,
        smoothing_alpha: float = 0.5,
        load_threshold: float = 0.4
    ):
        self.base_rate = base_rate
        self.base_capacity = base_capacity
        self.min_rate_ratio = min_rate_ratio
        self.min_capacity_ratio = min_capacity_ratio
        self.load_threshold = load_threshold
        
        self._rate_ewma = EWMA(alpha=smoothing_alpha)
        self._capacity_ewma = EWMA(alpha=smoothing_alpha)
        self._load_ewma = EWMA(alpha=smoothing_alpha)
        
        self.current_rate = base_rate
        self.current_capacity = base_capacity
        self.current_load_score = 0.0

    def update(self, load_score: float) -> tuple:
        smoothed_load = self._load_ewma.update(load_score)
        self.current_load_score = smoothed_load
        
        target_rate = self._calculate_target_rate(smoothed_load)
        target_capacity = self._calculate_target_capacity(smoothed_load)
        
        self.current_rate = self._rate_ewma.update(target_rate)
        self.current_capacity = max(1, int(round(self._capacity_ewma.update(target_capacity))))
        
        return self.current_rate, self.current_capacity, smoothed_load

    def _calculate_target_rate(self, load_score: float) -> float:
        if load_score <= self.load_threshold:
            return self.base_rate
        
        excess_load = (load_score - self.load_threshold) / (1.0 - self.load_threshold)
        reduction_factor = 1.0 - (excess_load * (1.0 - self.min_rate_ratio))
        
        target_rate = self.base_rate * max(self.min_rate_ratio, reduction_factor)
        
        return max(target_rate, self.base_rate * self.min_rate_ratio)

    def _calculate_target_capacity(self, load_score: float) -> float:
        if load_score <= 0.5:
            return self.base_capacity
        
        excess_load = (load_score - 0.5) / 0.5
        reduction_factor = 1.0 - (excess_load * (1.0 - self.min_capacity_ratio))
        
        target_capacity = self.base_capacity * max(self.min_capacity_ratio, reduction_factor)
        
        return max(target_capacity, self.base_capacity * self.min_capacity_ratio)

    def reset(self):
        self._rate_ewma.reset()
        self._capacity_ewma.reset()
        self._load_ewma.reset()
        self.current_rate = self.base_rate
        self.current_capacity = self.base_capacity
        self.current_load_score = 0.0


class OptimizedTokenBucket:
    def __init__(self, capacity: int, rate: float):
        self._capacity = capacity
        self._rate = rate
        
        self._token_scaling = 1000000
        self._scaled_tokens = capacity * self._token_scaling
        self._last_update_ns = time.perf_counter_ns()
        
        self._lock = threading.Lock()
        self._lock_contention_count = 0

    def _refill(self, current_time_ns: int):
        elapsed_ns = current_time_ns - self._last_update_ns
        if elapsed_ns <= 0:
            return
        
        elapsed_seconds = elapsed_ns / 1e9
        new_tokens = self._rate * elapsed_seconds * self._token_scaling
        self._scaled_tokens = min(
            self._capacity * self._token_scaling,
            self._scaled_tokens + new_tokens
        )
        self._last_update_ns = current_time_ns

    def acquire(self, tokens: int = 1, timeout: float = 0.0) -> tuple:
        scaled_tokens_needed = tokens * self._token_scaling
        deadline = time.perf_counter_ns() + int(timeout * 1e9) if timeout > 0 else None
        
        while True:
            current_time_ns = time.perf_counter_ns()
            if deadline and current_time_ns > deadline:
                return False, 0.0
            
            if not self._lock.acquire(blocking=False):
                self._lock_contention_count += 1
                self._lock.acquire(blocking=True)
            
            try:
                self._refill(current_time_ns)
                
                if self._scaled_tokens >= scaled_tokens_needed:
                    self._scaled_tokens -= scaled_tokens_needed
                    actual_tokens = scaled_tokens_needed / self._token_scaling
                    return True, actual_tokens
                else:
                    available_tokens = self._scaled_tokens / self._token_scaling
                    if timeout <= 0:
                        return False, available_tokens
                    
                    needed = tokens - available_tokens
                    wait_time = needed / self._rate if self._rate > 0 else 1.0
                    wait_time = min(wait_time, 0.005)
            finally:
                self._lock.release()
            
            time.sleep(wait_time)

    def try_acquire(self, tokens: int = 1) -> tuple:
        return self.acquire(tokens, timeout=0.0)

    def set_parameters(self, capacity: int, rate: float):
        with self._lock:
            old_capacity = self._capacity
            self._capacity = capacity
            self._rate = rate
            
            if capacity < old_capacity:
                self._scaled_tokens = min(
                    self._scaled_tokens,
                    capacity * self._token_scaling
                )

    def get_available_tokens(self) -> float:
        with self._lock:
            self._refill(time.perf_counter_ns())
            return self._scaled_tokens / self._token_scaling

    def get_capacity(self) -> int:
        return self._capacity

    def get_rate(self) -> float:
        return self._rate

    def get_lock_contention_count(self) -> int:
        return self._lock_contention_count


class AsyncMetricProcessor:
    def __init__(self, processor_func, queue_size: int = 10000):
        self._queue = queue.Queue(maxsize=queue_size)
        self._processor_func = processor_func
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._dropped_count = 0

    def start(self):
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def stop(self):
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)

    def submit(self, metrics):
        try:
            self._queue.put_nowait(metrics)
        except queue.Full:
            self._dropped_count += 1

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                batch = []
                try:
                    while len(batch) < 100:
                        metrics = self._queue.get(timeout=0.01)
                        batch.append(metrics)
                except queue.Empty:
                    pass
                
                if batch:
                    self._processor_func(batch)
            except Exception as e:
                print(f"[WARNING] AsyncMetricProcessor error: {e}", file=sys.stderr)

    def get_dropped_count(self) -> int:
        return self._dropped_count

    def flush(self, timeout: float = 2.0) -> bool:
        start_time = time.time()
        while not self._queue.empty():
            if time.time() - start_time > timeout:
                return False
            time.sleep(0.005)
        return True

    def process_immediately(self, metrics):
        self._processor_func([metrics])


class SystemMetricsCollector:
    def __init__(self, collect_interval: float = 1.0):
        self.collect_interval = collect_interval
        self._stop_event = threading.Event()
        self._collector_thread: Optional[threading.Thread] = None
        self._metrics_callback = None
        self._mock_mode = True

    def set_callback(self, callback):
        self._metrics_callback = callback

    def start(self):
        if self._collector_thread and self._collector_thread.is_alive():
            return
        self._stop_event.clear()
        self._collector_thread = threading.Thread(target=self._collect_loop, daemon=True)
        self._collector_thread.start()

    def stop(self):
        self._stop_event.set()
        if self._collector_thread:
            self._collector_thread.join(timeout=2.0)

    def _collect_loop(self):
        while not self._stop_event.is_set():
            try:
                metrics = self._collect_metrics()
                if self._metrics_callback:
                    self._metrics_callback(metrics)
            except Exception as e:
                print(f"[WARNING] SystemMetricsCollector error: {e}", file=sys.stderr)
            
            self._stop_event.wait(self.collect_interval)

    def _collect_metrics(self) -> SystemMetrics:
        import random
        
        if self._mock_mode:
            return SystemMetrics(
                cpu_usage=random.uniform(20, 90),
                memory_usage=random.uniform(40, 85),
                network_io_load=random.uniform(10, 95),
                disk_io_load=random.uniform(5, 70),
                gc_pause_time=random.uniform(10, 100),
                active_threads=threading.active_count(),
                queue_depth=0
            )
        
        return SystemMetrics()


class OptimizedAdaptiveRateLimiter:
    def __init__(
        self,
        capacity: int,
        rate: float,
        min_rate_ratio: float = 0.2,
        min_capacity_ratio: float = 0.3,
        load_weights: Optional[Dict[str, float]] = None,
        enable_metrics: bool = True,
        enable_auto_collect: bool = False,
        collect_interval: float = 1.0,
        smoothing_alpha: float = 0.5,
        load_threshold: float = 0.4
    ):
        self._base_capacity = capacity
        self._base_rate = rate
        
        self._token_bucket = OptimizedTokenBucket(capacity, rate)
        
        self._load_scorer = MultiDimensionalLoadScorer(load_weights)
        
        self._controller = AdaptiveController(
            base_rate=rate,
            base_capacity=capacity,
            min_rate_ratio=min_rate_ratio,
            min_capacity_ratio=min_capacity_ratio,
            smoothing_alpha=smoothing_alpha,
            load_threshold=load_threshold
        )
        
        self._metrics = PrometheusMetrics() if enable_metrics else None
        self._enable_metrics = enable_metrics
        
        self._metric_processor = AsyncMetricProcessor(
            processor_func=self._process_metric_batch
        )
        self._metric_processor.start()
        
        self._collector = SystemMetricsCollector(collect_interval) if enable_auto_collect else None
        if enable_auto_collect:
            self._collector.set_callback(self._on_collected_metrics)
            self._collector.start()
        
        self._latency_stats = SlidingWindowStats(window_size=10000)
        self._rejection_stats = SlidingWindowStats(window_size=1000)
        
        self._is_running = True
        self._state_lock = threading.Lock()

    def acquire(self, tokens: int = 1, timeout: float = 0.0) -> bool:
        start_time = time.perf_counter_ns()
        
        success, available = self._token_bucket.acquire(tokens, timeout)
        
        latency_us = (time.perf_counter_ns() - start_time) / 1000
        self._latency_stats.add(latency_us)
        
        if self._enable_metrics:
            self._metrics.increment(
                'rate_limiter_requests_total',
                labels={'result': 'allowed' if success else 'rejected'}
            )
            self._metrics.observe('rate_limiter_acquire_latency_us', latency_us)
            self._metrics.set('rate_limiter_current_tokens', available)
            self._metrics.set('rate_limiter_current_rate', self._token_bucket.get_rate())
            self._metrics.set('rate_limiter_current_capacity', self._token_bucket.get_capacity())
        
        if not success:
            self._rejection_stats.add(1.0)
        
        return success

    def acquire_blocking(self, tokens: int = 1, timeout: Optional[float] = None) -> bool:
        if timeout is None:
            timeout = float('inf')
        return self.acquire(tokens, timeout)

    def try_acquire(self, tokens: int = 1) -> bool:
        return self.acquire(tokens, timeout=0.0)

    def reportSystemLoad(self, cpu_usage: float, **kwargs):
        metrics = SystemMetrics(cpu_usage=cpu_usage)
        for key, value in kwargs.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)
        
        self._metric_processor.submit(metrics)

    def reportSystemMetrics(self, metrics: SystemMetrics):
        self._metric_processor.submit(metrics)

    def reportSystemLoadSync(self, cpu_usage: float, **kwargs):
        metrics = SystemMetrics(cpu_usage=cpu_usage)
        for key, value in kwargs.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)
        
        self._metric_processor.process_immediately(metrics)

    def reportSystemMetricsSync(self, metrics: SystemMetrics):
        self._metric_processor.process_immediately(metrics)

    def flush_metrics(self, timeout: float = 2.0) -> bool:
        return self._metric_processor.flush(timeout)

    def _process_metric_batch(self, batch):
        if not batch:
            return
        
        latest_metrics = batch[-1]
        
        load_score = self._load_scorer.calculate_load_score(latest_metrics)
        
        with self._state_lock:
            new_rate, new_capacity, smoothed_load = self._controller.update(load_score)
            
            old_rate = self._token_bucket.get_rate()
            old_capacity = self._token_bucket.get_capacity()
            
            if abs(new_rate - old_rate) > 0.01 or new_capacity != old_capacity:
                self._token_bucket.set_parameters(new_capacity, new_rate)
        
        if self._enable_metrics:
            self._metrics.set('rate_limiter_load_score', smoothed_load)
            self._metrics.set('rate_limiter_cpu_usage', latest_metrics.cpu_usage)
            self._metrics.set('rate_limiter_memory_usage', latest_metrics.memory_usage)

    def _on_collected_metrics(self, metrics: SystemMetrics):
        self.reportSystemMetrics(metrics)

    def get_stats(self) -> Dict[str, Any]:
        latency_stats = self._latency_stats.get_stats()
        rejection_stats = self._rejection_stats.get_stats()
        
        return {
            'current_tokens': self._token_bucket.get_available_tokens(),
            'current_rate': self._token_bucket.get_rate(),
            'current_capacity': self._token_bucket.get_capacity(),
            'base_rate': self._base_rate,
            'base_capacity': self._base_capacity,
            'load_score': self._controller.current_load_score,
            'latency_stats': latency_stats,
            'rejection_stats': rejection_stats,
            'lock_contention': self._token_bucket.get_lock_contention_count()
        }

    def get_prometheus_metrics(self) -> str:
        if self._metrics:
            return self._metrics.format_prometheus()
        return ''

    def reset(self):
        with self._state_lock:
            self._controller.reset()
            self._token_bucket.set_parameters(self._base_capacity, self._base_rate)
            self._latency_stats.clear()
            self._rejection_stats.clear()
            if self._metrics:
                self._metrics.reset()

    def shutdown(self):
        self._is_running = False
        self._metric_processor.stop()
        if self._collector:
            self._collector.stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False
