"""Request/Response middleware for the Flask API."""

import time
import logging
from flask import Flask, request, g

logger = logging.getLogger(__name__)


def setup_middleware(app: Flask):
    """Register before/after request hooks."""

    @app.before_request
    def before_request():
        g.start_time = time.time()
        logger.debug(f"→ {request.method} {request.path}")

    @app.after_request
    def after_request(response):
        elapsed = (time.time() - g.get("start_time", time.time())) * 1000
        response.headers["X-Processing-Time-Ms"] = str(round(elapsed, 1))
        response.headers["X-Request-Id"] = request.headers.get("X-Request-Id", "")

        logger.info(
            f"← {request.method} {request.path} "
            f"[{response.status_code}] {elapsed:.1f}ms"
        )
        return response

    @app.errorhandler(404)
    def not_found(e):
        return {"error": "Endpoint not found"}, 404

    @app.errorhandler(500)
    def internal_error(e):
        logger.error(f"Internal error: {e}", exc_info=True)
        return {"error": "Internal server error"}, 500

    @app.errorhandler(429)
    def rate_limited(e):
        return {"error": "Rate limit exceeded"}, 429
