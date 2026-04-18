import threading
import time
import random
import statistics
import sys
import gc
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from optimized_rate_limiter import (
    OptimizedAdaptiveRateLimiter,
    SystemMetrics,
    EWMA,
    MultiDimensionalLoadScorer,
    AdaptiveController
)


@dataclass
class TestResult:
    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class AtomicCounter:
    def __init__(self):
        self._value = 0
        self._lock = threading.Lock()

    def increment(self, amount: int = 1) -> int:
        with self._lock:
            self._value += amount
            return self._value

    def get(self) -> int:
        with self._lock:
            return self._value

    def reset(self):
        with self._lock:
            self._value = 0


class TestSuite:
    def __init__(self):
        self.results: List[TestResult] = []
        self._print_lock = threading.Lock()

    def print(self, msg: str):
        with self._print_lock:
            print(msg)

    def add_result(self, result: TestResult):
        self.results.append(result)
        status = "✅ PASS" if result.passed else "❌ FAIL"
        self.print(f"\n[{status}] {result.name}")
        for key, value in result.details.items():
            self.print(f"   - {key}: {value}")
        for error in result.errors:
            self.print(f"   ❌ {error}")

    def get_summary(self) -> Dict[str, int]:
        passed = sum(1 for r in self.results if r.passed)
        failed = len(self.results) - passed
        return {"passed": passed, "failed": failed, "total": len(self.results)}


def test_ewma_smoothing() -> TestResult:
    result = TestResult(name="EWMA平滑算法测试", passed=True, details={}, errors=[])
    
    try:
        ewma = EWMA(alpha=0.5)
        
        values = [10, 20, 30, 40, 50]
        smoothed_values = []
        
        for v in values:
            smoothed = ewma.update(v)
            smoothed_values.append(smoothed)
        
        if len(smoothed_values) != len(values):
            result.passed = False
            result.errors.append("平滑值数量不匹配")
        
        raw_variance = statistics.variance(values) if len(values) > 1 else 0
        smooth_variance = statistics.variance(smoothed_values) if len(smoothed_values) > 1 else 0
        
        if smooth_variance >= raw_variance:
            result.passed = False
            result.errors.append("平滑后方差应小于原始方差")
        
        ewma.reset()
        
        test_values = [100, 100, 100, 100, 100]
        for v in test_values:
            ewma.update(v)
        
        if abs(ewma.value - 100) > 0.01:
            result.passed = False
            result.errors.append(f"恒定值输入后EWMA值不正确: {ewma.value}")
        
        result.details["原始值"] = values
        result.details["平滑后值"] = [round(v, 2) for v in smoothed_values]
        result.details["原始方差"] = round(raw_variance, 2)
        result.details["平滑后方差"] = round(smooth_variance, 2)
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"EWMA测试异常: {str(e)}")
        raise
    
    return result


def test_boundary_conditions() -> TestResult:
    result = TestResult(name="边界条件测试", passed=True, details={}, errors=[])
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(capacity=1, rate=1.0)
        
        success = limiter.try_acquire(1)
        if not success:
            result.passed = False
            result.errors.append("首次获取令牌应该成功")
        
        success = limiter.try_acquire(1)
        if success:
            result.passed = False
            result.errors.append("桶空时获取令牌应该失败")
        
        time.sleep(1.1)
        
        success = limiter.try_acquire(1)
        if not success:
            result.passed = False
            result.errors.append("等待后应该能获取令牌")
        
        limiter.shutdown()
        
        result.details["容量边界测试"] = "通过"
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"异常: {str(e)}")
        raise
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(capacity=1000, rate=10000.0)
        
        success_count = 0
        for _ in range(1000):
            if limiter.try_acquire(1):
                success_count += 1
        
        if success_count != 1000:
            result.passed = False
            result.errors.append(f"高容量高速率测试失败: 预期1000, 实际{success_count}")
        
        limiter.shutdown()
        result.details["高容量高速率测试"] = "通过"
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"高容量高速率测试异常: {str(e)}")
        raise
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(capacity=100, rate=10.0)
        
        success = limiter.try_acquire(150)
        if success:
            result.passed = False
            result.errors.append("请求超过容量的令牌应该失败")
        
        success = limiter.try_acquire(50)
        if not success:
            result.passed = False
            result.errors.append("请求部分令牌应该成功")
        
        limiter.shutdown()
        result.details["批量获取测试"] = "通过"
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"批量获取测试异常: {str(e)}")
        raise
    
    return result


def test_concurrent_safety() -> TestResult:
    result = TestResult(name="并发安全测试", passed=True, details={}, errors=[])
    
    try:
        capacity = 1000
        rate = 1000.0
        num_threads = 200
        requests_per_thread = 100
        
        limiter = OptimizedAdaptiveRateLimiter(capacity=capacity, rate=rate)
        
        total_requests = AtomicCounter()
        accepted_requests = AtomicCounter()
        rejected_requests = AtomicCounter()
        
        def worker():
            for _ in range(requests_per_thread):
                total_requests.increment()
                if limiter.try_acquire(1):
                    accepted_requests.increment()
                else:
                    rejected_requests.increment()
        
        threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=worker)
            threads.append(t)
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        total = total_requests.get()
        accepted = accepted_requests.get()
        rejected = rejected_requests.get()
        
        expected_total = num_threads * requests_per_thread
        
        if total != expected_total:
            result.passed = False
            result.errors.append(f"请求计数不一致: 预期{expected_total}, 实际{total}")
        
        if total != accepted + rejected:
            result.passed = False
            result.errors.append(f"计数不匹配: total={total}, accepted+rejected={accepted+rejected}")
        
        stats = limiter.get_stats()
        lock_contention = stats.get('lock_contention', 0)
        
        limiter.shutdown()
        
        result.details["总请求数"] = total
        result.details["接受数"] = accepted
        result.details["拒绝数"] = rejected
        result.details["并发线程数"] = num_threads
        result.details["锁竞争次数"] = lock_contention
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"并发测试异常: {str(e)}")
        raise
    
    return result


def test_smooth_adaptation() -> TestResult:
    result = TestResult(name="平滑自适应调节测试", passed=True, details={}, errors=[])
    
    try:
        base_rate = 100.0
        base_capacity = 100
        
        limiter = OptimizedAdaptiveRateLimiter(
            capacity=base_capacity,
            rate=base_rate,
            min_rate_ratio=0.2,
            min_capacity_ratio=0.3,
            smoothing_alpha=0.5,
            load_threshold=0.4
        )
        
        rate_history = []
        capacity_history = []
        
        limiter.reportSystemLoadSync(cpu_usage=20.0, memory_usage=30.0)
        
        stats = limiter.get_stats()
        if abs(stats['current_rate'] - base_rate) > 0.1:
            result.passed = False
            result.errors.append(f"低负载时速率应保持基础值: 预期{base_rate}, 实际{stats['current_rate']}")
        
        for _ in range(5):
            limiter.reportSystemLoadSync(
                cpu_usage=99.0, 
                memory_usage=95.0,
                network_io_load=95.0,
                disk_io_load=95.0,
                gc_pause_time=500.0,
                active_threads=900
            )
            stats = limiter.get_stats()
            rate_history.append(stats['current_rate'])
            capacity_history.append(stats['current_capacity'])
        
        if len(rate_history) >= 2:
            rate_diffs = [abs(rate_history[i] - rate_history[i-1]) for i in range(1, len(rate_history))]
            max_jump = max(rate_diffs) if rate_diffs else 0
            if max_jump > base_rate * 0.6:
                result.passed = False
                result.errors.append(f"速率跳变过大: 最大跳变{max_jump}, 不应超过基础速率的60%")
        
        final_stats = limiter.get_stats()
        if final_stats['current_rate'] >= base_rate:
            result.passed = False
            result.errors.append(f"高负载时速率应降低: 当前{final_stats['current_rate']} >= 基础{base_rate}")
        
        if final_stats['current_capacity'] >= base_capacity:
            result.passed = False
            result.errors.append(f"高负载时容量应收缩: 当前{final_stats['current_capacity']} >= 基础{base_capacity}")
        
        limiter.shutdown()
        
        result.details["基础速率"] = base_rate
        result.details["最终速率"] = round(final_stats['current_rate'], 2)
        result.details["基础容量"] = base_capacity
        result.details["最终容量"] = final_stats['current_capacity']
        result.details["速率历史"] = [round(r, 2) for r in rate_history]
        result.details["容量历史"] = capacity_history
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"平滑自适应测试异常: {str(e)}")
        raise
    
    return result


def test_multi_dimensional_scoring() -> TestResult:
    result = TestResult(name="多维度负载评分测试", passed=True, details={}, errors=[])
    
    try:
        scorer = MultiDimensionalLoadScorer()
        
        low_metrics = SystemMetrics(
            cpu_usage=20.0,
            memory_usage=30.0,
            network_io_load=20.0,
            disk_io_load=10.0,
            gc_pause_time=10.0,
            active_threads=10
        )
        
        low_score = scorer.calculate_load_score(low_metrics)
        if low_score > 0.3:
            result.passed = False
            result.errors.append(f"低负载评分过高: {low_score} > 0.3")
        
        high_metrics = SystemMetrics(
            cpu_usage=95.0,
            memory_usage=95.0,
            network_io_load=95.0,
            disk_io_load=95.0,
            gc_pause_time=500.0,
            active_threads=900
        )
        
        high_score = scorer.calculate_load_score(high_metrics)
        if high_score < 0.7:
            result.passed = False
            result.errors.append(f"高负载评分过低: {high_score} < 0.7")
        
        cpu_only_high = SystemMetrics(
            cpu_usage=99.0,
            memory_usage=30.0,
            network_io_load=20.0,
            disk_io_load=10.0,
            gc_pause_time=10.0,
            active_threads=10
        )
        
        cpu_score = scorer.calculate_load_score(cpu_only_high)
        if cpu_score <= low_score:
            result.passed = False
            result.errors.append(f"单维度高负载评分应高于低负载")
        
        custom_weights = {'cpu': 0.8, 'memory': 0.2}
        scorer_custom = MultiDimensionalLoadScorer(weights=custom_weights)
        
        cpu_heavy = SystemMetrics(cpu_usage=90.0, memory_usage=30.0)
        memory_heavy = SystemMetrics(cpu_usage=30.0, memory_usage=90.0)
        
        cpu_score_custom = scorer_custom.calculate_load_score(cpu_heavy)
        memory_score_custom = scorer_custom.calculate_load_score(memory_heavy)
        
        if cpu_score_custom <= memory_score_custom:
            result.passed = False
            result.errors.append(f"自定义权重下CPU高负载评分应更高")
        
        result.details["低负载评分"] = round(low_score, 3)
        result.details["高负载评分"] = round(high_score, 3)
        result.details["单维度CPU高负载评分"] = round(cpu_score, 3)
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"多维度评分测试异常: {str(e)}")
        raise
    
    return result


def test_blocking_non_blocking() -> TestResult:
    result = TestResult(name="阻塞/非阻塞双模式测试", passed=True, details={}, errors=[])
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(capacity=5, rate=10.0)
        
        for _ in range(5):
            if not limiter.try_acquire(1):
                result.passed = False
                result.errors.append("初始获取令牌失败")
        
        start = time.time()
        success = limiter.try_acquire(1)
        non_blocking_time = time.time() - start
        
        if success:
            result.passed = False
            result.errors.append("非阻塞模式桶空时应立即失败")
        
        if non_blocking_time > 0.01:
            result.passed = False
            result.errors.append(f"非阻塞模式返回过慢: {non_blocking_time}秒")
        
        start = time.time()
        success = limiter.acquire_blocking(1, timeout=0.5)
        blocking_time = time.time() - start
        
        if not success:
            result.passed = False
            result.errors.append("阻塞模式在timeout内应该能获取令牌")
        
        if blocking_time < 0.09 or blocking_time > 0.2:
            result.passed = False
            result.errors.append(f"阻塞模式等待时间异常: {blocking_time}秒 (预期约0.1秒)")
        
        start = time.time()
        success = limiter.acquire_blocking(100, timeout=0.1)
        timeout_time = time.time() - start
        
        if success:
            result.passed = False
            result.errors.append("获取超过容量的令牌应该失败")
        
        if timeout_time > 0.15:
            result.passed = False
            result.errors.append(f"超时返回过慢: {timeout_time}秒")
        
        limiter.shutdown()
        
        result.details["非阻塞返回时间"] = round(non_blocking_time, 4)
        result.details["阻塞等待时间"] = round(blocking_time, 4)
        result.details["超时等待时间"] = round(timeout_time, 4)
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"阻塞模式测试异常: {str(e)}")
        raise
    
    return result


def test_prometheus_metrics() -> TestResult:
    result = TestResult(name="Prometheus指标暴露测试", passed=True, details={}, errors=[])
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(
            capacity=100,
            rate=100.0,
            enable_metrics=True
        )
        
        for _ in range(50):
            limiter.try_acquire(1)
        
        for _ in range(100):
            limiter.try_acquire(1)
        
        limiter.reportSystemLoadSync(cpu_usage=85.0)
        
        metrics = limiter.get_prometheus_metrics()
        
        expected_metrics = [
            'rate_limiter_requests_total',
            'rate_limiter_acquire_latency_us',
            'rate_limiter_current_tokens',
            'rate_limiter_current_rate',
            'rate_limiter_current_capacity',
            'rate_limiter_load_score',
            'rate_limiter_cpu_usage'
        ]
        
        missing_metrics = []
        for metric in expected_metrics:
            if metric not in metrics:
                missing_metrics.append(metric)
        
        if missing_metrics:
            result.passed = False
            result.errors.append(f"缺少指标: {missing_metrics}")
        
        if 'result="allowed"' not in metrics:
            result.passed = False
            result.errors.append("缺少允许请求的指标")
        
        if 'result="rejected"' not in metrics:
            result.passed = False
            result.errors.append("缺少拒绝请求的指标")
        
        limiter_no_metrics = OptimizedAdaptiveRateLimiter(
            capacity=100,
            rate=100.0,
            enable_metrics=False
        )
        
        empty_metrics = limiter_no_metrics.get_prometheus_metrics()
        if empty_metrics != '':
            result.passed = False
            result.errors.append("禁用指标时应该返回空字符串")
        
        limiter.shutdown()
        limiter_no_metrics.shutdown()
        
        metrics_sample = metrics[:500] + "..." if len(metrics) > 500 else metrics
        result.details["指标示例"] = metrics_sample
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"Prometheus指标测试异常: {str(e)}")
        raise
    
    return result


def test_chaos_engineering() -> TestResult:
    result = TestResult(name="混沌测试", passed=True, details={}, errors=[])
    
    try:
        limiter = OptimizedAdaptiveRateLimiter(capacity=500, rate=500.0)
        
        total_requests = AtomicCounter()
        accepted_requests = AtomicCounter()
        rejected_requests = AtomicCounter()
        exceptions_caught = []
        
        def extreme_load_simulator():
            while not stop_event.is_set():
                try:
                    limiter.reportSystemLoadSync(
                        cpu_usage=100.0,
                        memory_usage=99.0,
                        network_io_load=100.0,
                        disk_io_load=100.0,
                        gc_pause_time=1000.0,
                        active_threads=999
                    )
                except Exception as e:
                    with threading.Lock():
                        exceptions_caught.append(f"Load sim error: {e}")
                time.sleep(0.01)
        
        def memory_stress():
            while not stop_event.is_set():
                try:
                    _ = [i for i in range(1000)]
                except Exception as e:
                    with threading.Lock():
                        exceptions_caught.append(f"Memory stress error: {e}")
                time.sleep(0.001)
        
        def gc_stress():
            while not stop_event.is_set():
                try:
                    gc.collect()
                except Exception as e:
                    with threading.Lock():
                        exceptions_caught.append(f"GC stress error: {e}")
                time.sleep(0.05)
        
        def chaotic_worker():
            while not stop_event.is_set():
                try:
                    operation = random.randint(0, 6)
                    
                    if operation == 0:
                        tokens = random.randint(1, 20)
                        total_requests.increment()
                        if limiter.try_acquire(tokens):
                            accepted_requests.increment()
                        else:
                            rejected_requests.increment()
                    
                    elif operation == 1:
                        cpu = random.uniform(0, 100)
                        memory = random.uniform(0, 100)
                        limiter.reportSystemLoad(cpu_usage=cpu, memory_usage=memory)
                    
                    elif operation == 2:
                        try:
                            timeout = random.uniform(0, 0.1)
                            tokens = random.randint(1, 5)
                            total_requests.increment()
                            if limiter.acquire(tokens, timeout=timeout):
                                accepted_requests.increment()
                            else:
                                rejected_requests.increment()
                        except:
                            pass
                    
                    elif operation == 3:
                        limiter.get_stats()
                    
                    elif operation == 4:
                        limiter.get_prometheus_metrics()
                    
                    elif operation == 5:
                        limiter.reportSystemLoadSync(
                            cpu_usage=random.uniform(90, 100),
                            memory_usage=random.uniform(90, 100)
                        )
                    
                    elif operation == 6:
                        if random.random() < 0.01:
                            limiter.flush_metrics(timeout=0.1)
                    
                    time.sleep(random.uniform(0, 0.002))
                    
                except Exception as e:
                    with threading.Lock():
                        exceptions_caught.append(f"Worker error: {e}")
        
        stop_event = threading.Event()
        
        threads = []
        for _ in range(100):
            t = threading.Thread(target=chaotic_worker)
            threads.append(t)
        
        for _ in range(5):
            t = threading.Thread(target=extreme_load_simulator)
            threads.append(t)
        
        for _ in range(3):
            t = threading.Thread(target=memory_stress)
            threads.append(t)
        
        for _ in range(2):
            t = threading.Thread(target=gc_stress)
            threads.append(t)
        
        for t in threads:
            t.start()
        
        time.sleep(5.0)
        
        stop_event.set()
        
        for t in threads:
            t.join(timeout=2.0)
        
        total = total_requests.get()
        accepted = accepted_requests.get()
        rejected = rejected_requests.get()
        
        if total != accepted + rejected:
            result.passed = False
            result.errors.append(f"计数不一致: total={total}, accepted+rejected={accepted+rejected}")
        
        stats = limiter.get_stats()
        
        if exceptions_caught:
            result.passed = False
            result.errors.extend(exceptions_caught[:10])
        
        limiter.shutdown()
        
        result.details["总请求数"] = total
        result.details["接受数"] = accepted
        result.details["拒绝数"] = rejected
        result.details["并发混沌线程数"] = len(threads)
        result.details["异常数"] = len(exceptions_caught)
        result.details["锁竞争次数"] = stats.get('lock_contention', 0)
        result.details["最终速率"] = round(stats['current_rate'], 2)
        result.details["最终容量"] = stats['current_capacity']
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"混沌测试异常: {str(e)}")
        raise
    
    return result


def test_normal_business_scenario() -> TestResult:
    result = TestResult(name="正常业务场景测试", passed=True, details={}, errors=[])
    
    try:
        base_rate = 50000.0
        base_capacity = 25000
        test_duration = 10.0
        
        limiter = OptimizedAdaptiveRateLimiter(
            capacity=base_capacity,
            rate=base_rate,
            min_rate_ratio=0.3,
            min_capacity_ratio=0.4,
            smoothing_alpha=0.5,
            load_threshold=0.4
        )
        
        total_requests = AtomicCounter()
        accepted_requests = AtomicCounter()
        rejected_requests = AtomicCounter()
        start_time = time.time()
        stop_event = threading.Event()
        
        latency_samples = []
        latency_lock = threading.Lock()
        
        def normal_worker():
            while not stop_event.is_set():
                req_start = time.perf_counter_ns()
                
                total_requests.increment()
                if limiter.try_acquire(1):
                    accepted_requests.increment()
                else:
                    rejected_requests.increment()
                
                latency_us = (time.perf_counter_ns() - req_start) / 1000
                with latency_lock:
                    if len(latency_samples) < 100000:
                        latency_samples.append(latency_us)
                
                time.sleep(0.0005)
        
        num_threads = 50
        threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=normal_worker)
            threads.append(t)
        
        load_running = True
        
        def load_simulator():
            nonlocal load_running
            phase = 0
            while load_running:
                if phase == 0:
                    limiter.reportSystemLoadSync(cpu_usage=30.0, memory_usage=40.0)
                elif phase == 1:
                    limiter.reportSystemLoadSync(cpu_usage=70.0, memory_usage=60.0)
                else:
                    limiter.reportSystemLoadSync(cpu_usage=50.0, memory_usage=50.0)
                
                time.sleep(3)
                phase = (phase + 1) % 3
        
        load_thread = threading.Thread(target=load_simulator)
        
        for t in threads:
            t.start()
        load_thread.start()
        
        time.sleep(test_duration)
        
        stop_event.set()
        load_running = False
        
        for t in threads:
            t.join(timeout=2.0)
        load_thread.join(timeout=2.0)
        
        elapsed = time.time() - start_time
        total = total_requests.get()
        accepted = accepted_requests.get()
        rejected = rejected_requests.get()
        
        actual_qps = total / elapsed
        rejection_rate = rejected / total if total > 0 else 0
        
        if total != accepted + rejected:
            result.passed = False
            result.errors.append(f"计数不一致: total={total}, accepted+rejected={accepted+rejected}")
        
        if rejection_rate > 0.30:
            result.passed = False
            result.errors.append(f"拒绝率过高: {rejection_rate*100:.2f}% > 30% (正常业务场景应该较低)")
        
        if rejection_rate < 0.05:
            result.passed = False
            result.errors.append(f"拒绝率过低: {rejection_rate*100:.2f}% < 5% (请求速率应该略高于限流器)")
        
        stats = limiter.get_stats()
        
        if latency_samples:
            latency_samples_sorted = sorted(latency_samples)
            p50 = latency_samples_sorted[int(len(latency_samples_sorted) * 0.5)]
            p99 = latency_samples_sorted[int(len(latency_samples_sorted) * 0.99)]
            avg_latency = statistics.mean(latency_samples)
            
            if p99 > 50000:
                result.passed = False
                result.errors.append(f"P99延迟过高: {p99:.2f}us > 50000us")
            
            result.details["平均延迟(us)"] = round(avg_latency, 2)
            result.details["P50延迟(us)"] = round(p50, 2)
            result.details["P99延迟(us)"] = round(p99, 2)
        
        limiter.shutdown()
        
        result.details["测试说明"] = "正常业务场景：请求速率略高于限流器速率"
        result.details["限流器速率"] = base_rate
        result.details["限流器容量"] = base_capacity
        result.details["测试时长(秒)"] = round(elapsed, 2)
        result.details["实际QPS"] = round(actual_qps, 2)
        result.details["总请求数"] = total
        result.details["接受数"] = accepted
        result.details["拒绝数"] = rejected
        result.details["拒绝率"] = f"{rejection_rate*100:.2f}%"
        result.details["并发线程数"] = num_threads
        result.details["锁竞争次数"] = stats.get('lock_contention', 0)
        result.details["最终速率"] = round(stats['current_rate'], 2)
        result.details["最终容量"] = stats['current_capacity']
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"正常业务场景测试异常: {str(e)}")
        raise
    
    return result


def test_extreme_overload_stress() -> TestResult:
    result = TestResult(name="极端过载压力测试", passed=True, details={}, errors=[])
    
    try:
        base_rate = 10000.0
        base_capacity = 5000
        test_duration = 10.0
        
        limiter = OptimizedAdaptiveRateLimiter(
            capacity=base_capacity,
            rate=base_rate,
            min_rate_ratio=0.3,
            min_capacity_ratio=0.4,
            smoothing_alpha=0.5,
            load_threshold=0.4
        )
        
        total_requests = AtomicCounter()
        accepted_requests = AtomicCounter()
        rejected_requests = AtomicCounter()
        start_time = time.time()
        stop_event = threading.Event()
        
        latency_samples = []
        latency_lock = threading.Lock()
        
        def high_qps_worker():
            while not stop_event.is_set():
                req_start = time.perf_counter_ns()
                
                total_requests.increment()
                if limiter.try_acquire(1):
                    accepted_requests.increment()
                else:
                    rejected_requests.increment()
                
                latency_us = (time.perf_counter_ns() - req_start) / 1000
                with latency_lock:
                    if len(latency_samples) < 100000:
                        latency_samples.append(latency_us)
        
        num_threads = 200
        threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=high_qps_worker)
            threads.append(t)
        
        load_running = True
        
        def load_simulator():
            nonlocal load_running
            phase = 0
            while load_running:
                if phase == 0:
                    limiter.reportSystemLoadSync(cpu_usage=20.0, memory_usage=30.0)
                elif phase == 1:
                    limiter.reportSystemLoadSync(cpu_usage=90.0, memory_usage=85.0)
                else:
                    limiter.reportSystemLoadSync(cpu_usage=50.0, memory_usage=50.0)
                
                time.sleep(2)
                phase = (phase + 1) % 3
        
        load_thread = threading.Thread(target=load_simulator)
        
        for t in threads:
            t.start()
        load_thread.start()
        
        time.sleep(test_duration)
        
        stop_event.set()
        load_running = False
        
        for t in threads:
            t.join(timeout=2.0)
        load_thread.join(timeout=2.0)
        
        elapsed = time.time() - start_time
        total = total_requests.get()
        accepted = accepted_requests.get()
        rejected = rejected_requests.get()
        
        actual_qps = total / elapsed
        rejection_rate = rejected / total if total > 0 else 0
        
        if total != accepted + rejected:
            result.passed = False
            result.errors.append(f"计数不一致: total={total}, accepted+rejected={accepted+rejected}")
        
        if rejection_rate > 0.90:
            result.passed = False
            result.errors.append(f"拒绝率过高: {rejection_rate*100:.2f}% > 90% (极端过载场景拒绝率不应超过90%)")
        
        stats = limiter.get_stats()
        
        if latency_samples:
            latency_samples_sorted = sorted(latency_samples)
            p50 = latency_samples_sorted[int(len(latency_samples_sorted) * 0.5)]
            p99 = latency_samples_sorted[int(len(latency_samples_sorted) * 0.99)]
            avg_latency = statistics.mean(latency_samples)
            
            if p99 > 100000:
                result.passed = False
                result.errors.append(f"P99延迟过高: {p99:.2f}us > 100000us")
            
            result.details["平均延迟(us)"] = round(avg_latency, 2)
            result.details["P50延迟(us)"] = round(p50, 2)
            result.details["P99延迟(us)"] = round(p99, 2)
        
        limiter.shutdown()
        
        result.details["测试说明"] = "极端过载场景：请求速率远超限流器速率"
        result.details["限流器速率"] = base_rate
        result.details["限流器容量"] = base_capacity
        result.details["测试时长(秒)"] = round(elapsed, 2)
        result.details["实际QPS"] = round(actual_qps, 2)
        result.details["请求/限流比例"] = f"{actual_qps/base_rate:.1f}倍"
        result.details["总请求数"] = total
        result.details["接受数"] = accepted
        result.details["拒绝数"] = rejected
        result.details["拒绝率"] = f"{rejection_rate*100:.2f}%"
        result.details["并发线程数"] = num_threads
        result.details["锁竞争次数"] = stats.get('lock_contention', 0)
        result.details["最终速率"] = round(stats['current_rate'], 2)
        result.details["最终容量"] = stats['current_capacity']
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"极端过载压力测试异常: {str(e)}")
        raise
    
    return result


def test_long_term_stability_with_adaptation() -> TestResult:
    result = TestResult(name="长期稳定性测试(含自适应调节)", passed=True, details={}, errors=[])
    
    try:
        base_rate = 500.0
        base_capacity = 500
        test_duration = 20.0
        
        limiter = OptimizedAdaptiveRateLimiter(
            capacity=base_capacity,
            rate=base_rate,
            enable_metrics=True,
            smoothing_alpha=0.5,
            load_threshold=0.4
        )
        
        total_requests = AtomicCounter()
        accepted_requests = AtomicCounter()
        rejected_requests = AtomicCounter()
        stop_event = threading.Event()
        
        periodic_stats = []
        stats_lock = threading.Lock()
        
        def stable_worker():
            while not stop_event.is_set():
                total_requests.increment()
                if limiter.try_acquire(1):
                    accepted_requests.increment()
                else:
                    rejected_requests.increment()
                
                time.sleep(0.001)
        
        def stats_collector():
            interval = 1.0
            while not stop_event.is_set():
                time.sleep(interval)
                stats = limiter.get_stats()
                with stats_lock:
                    periodic_stats.append({
                        'time': time.time(),
                        'rate': stats['current_rate'],
                        'capacity': stats['current_capacity'],
                        'tokens': stats['current_tokens'],
                        'load_score': stats['load_score']
                    })
        
        num_threads = 100
        threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=stable_worker)
            threads.append(t)
        
        stats_thread = threading.Thread(target=stats_collector)
        
        load_phases = [
            {'cpu': 20, 'memory': 30, 'duration': 3.0},
            {'cpu': 95, 'memory': 95, 'duration': 5.0},
            {'cpu': 50, 'memory': 50, 'duration': 3.0},
            {'cpu': 90, 'memory': 85, 'duration': 4.0},
            {'cpu': 10, 'memory': 20, 'duration': 3.0},
        ]
        
        def load_variator():
            elapsed = 0.0
            for phase in load_phases:
                if stop_event.is_set():
                    break
                
                for _ in range(int(phase['duration'] * 10)):
                    if stop_event.is_set():
                        break
                    limiter.reportSystemLoadSync(
                        cpu_usage=float(phase['cpu']),
                        memory_usage=float(phase['memory']),
                        network_io_load=90.0 if phase['cpu'] > 70 else 30.0,
                        disk_io_load=85.0 if phase['cpu'] > 70 else 20.0,
                        gc_pause_time=300.0 if phase['cpu'] > 70 else 20.0,
                        active_threads=800 if phase['cpu'] > 70 else 100
                    )
                    time.sleep(0.1)
        
        load_thread = threading.Thread(target=load_variator)
        
        for t in threads:
            t.start()
        stats_thread.start()
        load_thread.start()
        
        time.sleep(test_duration)
        
        stop_event.set()
        
        for t in threads:
            t.join(timeout=2.0)
        stats_thread.join(timeout=2.0)
        load_thread.join(timeout=2.0)
        
        total = total_requests.get()
        accepted = accepted_requests.get()
        rejected = rejected_requests.get()
        
        if total != accepted + rejected:
            result.passed = False
            result.errors.append(f"长期测试计数不一致: total={total}, accepted+rejected={accepted+rejected}")
        
        if periodic_stats:
            rates = [s['rate'] for s in periodic_stats]
            capacities = [s['capacity'] for s in periodic_stats]
            load_scores = [s['load_score'] for s in periodic_stats]
            
            rate_changes = sum(1 for i in range(1, len(rates)) if abs(rates[i] - rates[i-1]) > 0.1)
            capacity_changes = sum(1 for i in range(1, len(capacities)) if capacities[i] != capacities[i-1])
            
            min_rate = min(rates)
            max_rate = max(rates)
            min_capacity = min(capacities)
            max_capacity = max(capacities)
            
            if rate_changes == 0:
                result.passed = False
                result.errors.append("长期测试中速率没有变化，自适应调节未生效")
            
            if min_rate >= base_rate:
                result.passed = False
                result.errors.append(f"长期测试中速率从未降低: 最小{min_rate} >= 基础{base_rate}")
            
            recovery_verified = False
            high_load_rates = []
            low_load_rates = []
            
            for i, stats in enumerate(periodic_stats):
                if stats['load_score'] > 0.5:
                    high_load_rates.append(stats['rate'])
                elif stats['load_score'] < 0.3:
                    low_load_rates.append(stats['rate'])
            
            if high_load_rates and low_load_rates:
                avg_high_load_rate = sum(high_load_rates) / len(high_load_rates)
                avg_low_load_rate = sum(low_load_rates) / len(low_load_rates)
                
                if avg_low_load_rate <= avg_high_load_rate:
                    result.passed = False
                    result.errors.append(f"渐进恢复未生效: 低负载平均速率{avg_low_load_rate:.2f} 不大于 高负载平均速率{avg_high_load_rate:.2f}")
                else:
                    recovery_verified = True
                    result.details["高负载平均速率"] = round(avg_high_load_rate, 2)
                    result.details["低负载平均速率"] = round(avg_low_load_rate, 2)
            
            final_rate = rates[-1] if rates else 0
            if final_rate < base_rate * 0.8:
                result.passed = False
                result.errors.append(f"测试结束时速率未充分恢复: 最终{final_rate:.2f} < 基础的80% ({base_rate*0.8:.2f})")
            
            result.details["速率变化次数"] = rate_changes
            result.details["容量变化次数"] = capacity_changes
            result.details["统计采样次数"] = len(periodic_stats)
            result.details["最小速率"] = round(min_rate, 2)
            result.details["最大速率"] = round(max_rate, 2)
            result.details["最小容量"] = int(min_capacity)
            result.details["最大容量"] = int(max_capacity)
            result.details["负载评分范围"] = f"{min(load_scores):.2f} - {max(load_scores):.2f}"
            result.details["渐进恢复验证"] = "通过" if recovery_verified else "未验证"
        
        final_stats = limiter.get_stats()
        prometheus_metrics = limiter.get_prometheus_metrics()
        
        if not prometheus_metrics:
            result.passed = False
            result.errors.append("长期测试后Prometheus指标为空")
        
        limiter.shutdown()
        
        result.details["测试时长(秒)"] = test_duration
        result.details["总请求数"] = total
        result.details["接受数"] = accepted
        result.details["拒绝数"] = rejected
        result.details["最终速率"] = round(final_stats['current_rate'], 2)
        result.details["最终容量"] = final_stats['current_capacity']
        result.details["并发线程数"] = num_threads
        result.details["锁竞争次数"] = final_stats.get('lock_contention', 0)
        
    except Exception as e:
        result.passed = False
        result.errors.append(f"长期稳定性测试异常: {str(e)}")
        raise
    
    return result


def run_all_tests():
    print("=" * 80)
    print("优化版自适应令牌桶限流器 - 全面测试套件")
    print("=" * 80)
    print(f"\n开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    suite = TestSuite()
    
    tests = [
        ("EWMA平滑算法", test_ewma_smoothing),
        ("边界条件", test_boundary_conditions),
        ("多维度负载评分", test_multi_dimensional_scoring),
        ("平滑自适应调节", test_smooth_adaptation),
        ("阻塞/非阻塞双模式", test_blocking_non_blocking),
        ("Prometheus指标暴露", test_prometheus_metrics),
        ("并发安全", test_concurrent_safety),
        ("混沌测试(增强版)", test_chaos_engineering),
        ("正常业务场景测试", test_normal_business_scenario),
        ("极端过载压力测试", test_extreme_overload_stress),
        ("长期稳定性测试(含自适应)", test_long_term_stability_with_adaptation),
    ]
    
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        print(f"运行测试: {test_name}")
        print('='*60)
        
        result = test_func()
        suite.add_result(result)
    
    print("\n" + "=" * 80)
    print("测试结果汇总")
    print("=" * 80)
    
    summary = suite.get_summary()
    
    print(f"\n总测试数: {summary['total']}")
    print(f"✅ 通过: {summary['passed']}")
    print(f"❌ 失败: {summary['failed']}")
    
    if summary['failed'] > 0:
        print("\n失败的测试:")
        for result in suite.results:
            if not result.passed:
                print(f"  ❌ {result.name}")
                for error in result.errors:
                    print(f"     - {error}")
    
    print(f"\n结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    if summary['failed'] == 0:
        print("\n🎉 所有测试通过！优化版限流器工作正常。")
        return True
    else:
        print(f"\n⚠️ {summary['failed']} 个测试失败，请检查。")
        return False


if __name__ == "__main__":
    run_all_tests()
