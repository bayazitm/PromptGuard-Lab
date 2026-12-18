from collections import OrderedDict, deque
from math import ceil
from threading import Lock
from time import monotonic

from starlette.types import ASGIApp, Receive, Scope, Send

from promptguard.api.exception_handlers import (
    HTTP_ERRORS,
    create_error_response,
)


WINDOW_SECONDS = 60
MAX_TRACKED_KEYS = 10_000


RATE_LIMITS = {
    ("POST", "/api/v1/predict"): 60,
    ("POST", "/api/v1/explain"): 30,
    ("POST", "/api/v1/batch"): 10,
    ("GET", "/api/v1/model"): 60,
    ("GET", "/api/v1/metrics"): 60,
}


RateLimitKey = tuple[str, str, str]


class SlidingWindowRateLimiter:
    """Thread-safe, in-memory sliding window rate limiter."""

    def __init__(
        self,
        window_seconds: int = WINDOW_SECONDS,
        max_keys: int = MAX_TRACKED_KEYS,
    ) -> None:
        if window_seconds <= 0 or max_keys <= 0:
            raise ValueError(
                "Window duration and maximum keys must be positive."
            )

        self.window_seconds = window_seconds
        self.max_keys = max_keys

        self._requests: OrderedDict[
            RateLimitKey, deque[float]
        ] = OrderedDict()

        self._lock = Lock()

    def _remove_expired_keys(self, cutoff: float) -> None:
        """Remove clients with no requests in the active window."""

        while self._requests:
            oldest_key = next(iter(self._requests))
            timestamps = self._requests[oldest_key]

            if timestamps[-1] > cutoff:
                break

            self._requests.popitem(last=False)

    def check(
        self,
        key: RateLimitKey,
        limit: int,
    ) -> int:
        """
        Record an accepted request.

        Return zero when allowed, otherwise return
        the number of seconds until retry.
        """

        if limit <= 0:
            raise ValueError("Request limit must be positive.")

        with self._lock:
            now = monotonic()
            cutoff = now - self.window_seconds

            self._remove_expired_keys(cutoff)

            timestamps = self._requests.get(key)

            if timestamps is None:
                if len(self._requests) >= self.max_keys:
                    oldest = next(iter(self._requests.values()))

                    return max(
                        1,
                        ceil(
                            oldest[-1]
                            + self.window_seconds
                            - now
                        ),
                    )

                timestamps = deque()
                self._requests[key] = timestamps

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= limit:
                return max(
                    1,
                    ceil(
                        timestamps[0]
                        + self.window_seconds
                        - now
                    ),
                )

            timestamps.append(now)
            self._requests.move_to_end(key)

            return 0


class RateLimitMiddleware:
    """Apply per-client and per-endpoint request limits."""

    def __init__(
        self,
        app: ASGIApp,
        limiter: SlidingWindowRateLimiter | None = None,
    ) -> None:
        self.app = app
        self.limiter = limiter or SlidingWindowRateLimiter()

    @staticmethod
    def get_client_ip(scope: Scope) -> str:
        client = scope.get("client")

        if client is None:
            return "unknown"

        return client[0]

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope["method"]
        path = scope["path"]

        limit = RATE_LIMITS.get((method, path))

        if limit is None:
            await self.app(scope, receive, send)
            return

        client_ip = self.get_client_ip(scope)

        key = (client_ip, method, path)

        retry_after = self.limiter.check(
            key=key,
            limit=limit,
        )

        if retry_after > 0:
            code, message = HTTP_ERRORS[429]

            response = create_error_response(
                status_code=429,
                code=code,
                message=message,
                headers={
                    "Retry-After": str(retry_after),
                },
            )

            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)