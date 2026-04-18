import threading
import time
from adaptive_token_bucket import AdaptiveTokenBucket


class TestResult:
    def __init__(self):
        self.total_requests = 0
        self.accepted_requests = 0
        self.rejected_requests = 0
        self.lock = threading.Lock()

    def increment_total(self):
        with self.lock:
            self.total_requests += 1

    def increment_accepted(self):
        with self.lock:
            self.accepted_requests += 1

    def increment_rejected(self):
        with self.lock:
            self.rejected_requests += 1

    def get_stats(self):
        with self.lock:
            return {
                'total': self.total_requests,
                'accepted': self.accepted_requests,
                'rejected': self.rejected_requests,
                'rejection_rate': self.rejected_requests / max(1, self.total_requests)
            }


def worker(limiter, result, stop_event, request_interval):
    while not stop_event.is_set():
        result.increment_total()
        if limiter.acquire():
            result.increment_accepted()
        else:
            result.increment_rejected()
        time.sleep(request_interval)


def cpu_load_simulator(limiter, stop_event, test_duration):
    start_time = time.time()
    while not stop_event.is_set():
        elapsed = time.time() - start_time
        if elapsed < test_duration * 0.5:
            limiter.reportSystemLoad(20.0)
        else:
            limiter.reportSystemLoad(90.0)
        time.sleep(0.1)


def run_test():
    capacity = 100
    refill_rate = 100.0
    num_threads = 100
    test_duration = 10.0

    qps_per_thread = (3 * capacity) / num_threads
    request_interval = 1.0 / qps_per_thread

    limiter = AdaptiveTokenBucket(capacity, refill_rate)
    result = TestResult()
    stop_event = threading.Event()

    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=worker, args=(limiter, result, stop_event, request_interval))
        threads.append(t)

    cpu_thread = threading.Thread(target=cpu_load_simulator, args=(limiter, stop_event, test_duration))

    print(f"测试配置:")
    print(f"  - 令牌桶容量: {capacity}")
    print(f"  - 基础填充速率: {refill_rate} tokens/秒")
    print(f"  - 并发线程数: {num_threads}")
    print(f"  - 目标QPS: {3 * capacity} (桶容量的3倍)")
    print(f"  - 测试时长: {test_duration} 秒")
    print(f"  - CPU负载: 前50%时间 20%，后50%时间 90%\n")

    print("=" * 60)
    print("开始测试...\n")

    for t in threads:
        t.start()
    cpu_thread.start()

    phase1_stats = None
    phase2_stats = None

    for phase in range(2):
        phase_start = time.time()
        initial_stats = result.get_stats()
        initial_tokens = limiter.get_current_tokens()
        initial_rate = limiter.get_current_rate()
        initial_cpu = limiter.get_cpu_usage()

        print(f"阶段 {phase + 1}: CPU负载 {initial_cpu}%")
        print(f"  - 初始令牌数: {initial_tokens:.2f}")
        print(f"  - 当前填充速率: {initial_rate:.2f} tokens/秒")

        time.sleep(test_duration / 2)

        final_stats = result.get_stats()
        final_tokens = limiter.get_current_tokens()
        final_rate = limiter.get_current_rate()

        phase_stats = {
            'total': final_stats['total'] - initial_stats['total'],
            'accepted': final_stats['accepted'] - initial_stats['accepted'],
            'rejected': final_stats['rejected'] - initial_stats['rejected'],
            'rejection_rate': (final_stats['rejected'] - initial_stats['rejected']) / max(1, final_stats['total'] - initial_stats['total']),
            'final_tokens': final_tokens,
            'final_rate': final_rate
        }

        if phase == 0:
            phase1_stats = phase_stats
        else:
            phase2_stats = phase_stats

        print(f"  - 结束令牌数: {final_tokens:.2f}")
        print(f"  - 结束填充速率: {final_rate:.2f} tokens/秒")
        print(f"  - 阶段请求数: {phase_stats['total']}")
        print(f"  - 阶段接受数: {phase_stats['accepted']}")
        print(f"  - 阶段拒绝数: {phase_stats['rejected']}")
        print(f"  - 阶段拒绝率: {phase_stats['rejection_rate']:.2%}\n")

    stop_event.set()

    for t in threads:
        t.join()
    cpu_thread.join()

    final_stats = result.get_stats()

    print("=" * 60)
    print("测试完成!\n")

    print(f"总统计:")
    print(f"  - 总请求数: {final_stats['total']}")
    print(f"  - 总接受数: {final_stats['accepted']}")
    print(f"  - 总拒绝数: {final_stats['rejected']}")
    print(f"  - 总拒绝率: {final_stats['rejection_rate']:.2%}\n")

    print(f"阶段1 (CPU 20%):")
    print(f"  - 预期拒绝率: ~{(3 * capacity - refill_rate) / (3 * capacity):.2%} (因为QPS是桶容量3倍，而填充速率等于桶容量)")
    print(f"  - 实际拒绝率: {phase1_stats['rejection_rate']:.2%}")
    print(f"  - 填充速率保持: {phase1_stats['final_rate'] == refill_rate}\n")

    print(f"阶段2 (CPU 90%):")
    expected_reduction = (90.0 - 80.0) / 20.0
    expected_rate = refill_rate * (1.0 - 0.5 * expected_reduction)
    print(f"  - 预期填充速率: {expected_rate:.2f} tokens/秒 (因CPU 90%，降低50%的超额部分)")
    print(f"  - 实际填充速率: {phase2_stats['final_rate']:.2f} tokens/秒")
    print(f"  - 预期拒绝率: ~{(3 * capacity - expected_rate) / (3 * capacity):.2%}")
    print(f"  - 实际拒绝率: {phase2_stats['rejection_rate']:.2%}\n")

    print("验证结果:")
    valid = True

    if phase1_stats['final_rate'] != refill_rate:
        print("  ❌ 阶段1填充速率未保持基础速率")
        valid = False
    else:
        print("  ✅ 阶段1填充速率保持基础速率")

    if abs(phase2_stats['final_rate'] - expected_rate) > 0.01:
        print("  ❌ 阶段2填充速率未按预期降低")
        valid = False
    else:
        print("  ✅ 阶段2填充速率按预期降低")

    if final_stats['total'] != final_stats['accepted'] + final_stats['rejected']:
        print("  ❌ 并发计数失效：总请求数 != 接受数 + 拒绝数")
        valid = False
    else:
        print("  ✅ 并发计数正确：总请求数 == 接受数 + 拒绝数")

    print()
    if valid:
        print("✅ 所有验证通过！限流器工作正常。")
    else:
        print("❌ 部分验证失败！")

    return valid


if __name__ == "__main__":
    run_test()
