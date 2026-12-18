import os

from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from promptguard.api.rate_limit import RateLimitMiddleware


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": (
        "camera=(), microphone=(), geolocation=()"
    ),
    "Cache-Control": "no-store",
}


DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def get_allowed_origins() -> list[str]:
    raw_origins = os.getenv("PROMPTGUARD_ALLOWED_ORIGINS")

    if raw_origins is None:
        return list(DEFAULT_ALLOWED_ORIGINS)

    origins = [
        origin.strip()
        for origin in raw_origins.split(",")
        if origin.strip()
    ]

    if "*" in origins:
        raise ValueError(
            "Wildcard CORS origins are not permitted."
        )

    return list(dict.fromkeys(origins))


class SecurityHeadersMiddleware:
    """Apply security headers to HTTP responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)

                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value

            await send(message)

        await self.app(scope, receive, send_with_headers)


def configure_security(app: ASGIApp) -> ASGIApp:
    """Configure rate limiting, CORS and security headers."""

    rate_limited_app = RateLimitMiddleware(app)

    cors_app = CORSMiddleware(
        app=rate_limited_app,
        allow_origins=get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept"],
        expose_headers=["Retry-After"],
        max_age=600,
    )

    return SecurityHeadersMiddleware(cors_app)