import threading
import time


class AdaptiveTokenBucket:
    def __init__(self, capacity, refill_rate):
        self.capacity = capacity
        self.base_refill_rate = refill_rate
        self.current_refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill_time = time.time()
        self.cpu_usage = 0.0
        self.lock = threading.Lock()

    def _refill(self):
        now = time.time()
        elapsed = now - self.last_refill_time
        if elapsed > 0:
            new_tokens = elapsed * self.current_refill_rate
            self.tokens = min(self.capacity, self.tokens + new_tokens)
            self.last_refill_time = now

    def acquire(self, tokens=1):
        with self.lock:
            self._refill()
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    def reportSystemLoad(self, cpuUsage):
        with self.lock:
            self.cpu_usage = cpuUsage
            if cpuUsage > 80.0:
                reduction_factor = (cpuUsage - 80.0) / 20.0
                self.current_refill_rate = self.base_refill_rate * (1.0 - 0.5 * reduction_factor)
            else:
                self.current_refill_rate = self.base_refill_rate

    def get_current_tokens(self):
        with self.lock:
            self._refill()
            return self.tokens

    def get_current_rate(self):
        with self.lock:
            return self.current_refill_rate

    def get_cpu_usage(self):
        with self.lock:
            return self.cpu_usage
