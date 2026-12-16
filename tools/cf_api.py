"""Minimal Codeforces API client with rate limiting and signed requests."""

import hashlib
import logging
import secrets
import time
from threading import Lock
from typing import Optional
from urllib.parse import quote, urlencode

import requests

logger = logging.getLogger(__name__)


class CodeforcesAPIError(RuntimeError):
    pass


class CodeForcesAPI:
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        rate_limit: float = 2.0,
        proxy: Optional[dict] = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.rate_limit = rate_limit
        self.last_req_time = 0.0
        self.lock = Lock()
        self.session = requests.Session()
        if proxy:
            self.session.proxies.update(proxy)

    def _signed_params(self, method: str, params: dict) -> dict:
        if not self.api_key or not self.api_secret:
            raise CodeforcesAPIError("requires_auth=True but api_key/api_secret are not set")
        signed = dict(params)
        signed["apiKey"] = self.api_key
        signed["time"] = str(int(time.time()))
        rand = "".join(secrets.choice("0123456789") for _ in range(6))
        # https://codeforces.com/apiHelp -- params sorted by name, URL-encoded
        query = urlencode(sorted(signed.items()), quote_via=quote)
        digest = hashlib.sha512(f"{rand}/{method}?{query}#{self.api_secret}".encode()).hexdigest()
        signed["apiSig"] = rand + digest
        return signed

    def request(
        self,
        method: str,
        params: Optional[dict] = None,
        requires_auth: bool = False,
        timeout: float = 15,
        retry: int = 0,
    ):
        """Call a Codeforces API method and return its ``result``.

        Retries (with backoff) only transient failures: network errors and
        HTTP 429/5xx.  A ``FAILED`` status (e.g. unknown handle) is raised
        immediately instead of being retried pointlessly.
        """
        base_params = dict(params) if params else {}
        last_error: Exception | None = None
        for attempt in range(retry + 1):
            local_params = self._signed_params(method, base_params) if requires_auth else dict(base_params)
            with self.lock:
                delay = self.rate_limit - (time.monotonic() - self.last_req_time)
                if delay > 0:
                    time.sleep(delay)
                self.last_req_time = time.monotonic()
            try:
                response = self.session.get(
                    "https://codeforces.com/api/" + method,
                    params=local_params,
                    timeout=timeout,
                )
            except requests.RequestException as e:
                last_error = e
                logger.warning("CF API %s network error (attempt %d): %s", method, attempt + 1, e)
            else:
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = CodeforcesAPIError(f"HTTP {response.status_code}")
                    logger.warning("CF API %s HTTP %d (attempt %d)", method, response.status_code, attempt + 1)
                else:
                    try:
                        payload = response.json()
                    except ValueError as e:
                        raise CodeforcesAPIError(f"CF API {method} returned non-JSON: {response.text[:200]}") from e
                    if payload.get("status") == "FAILED":
                        raise CodeforcesAPIError(
                            f"Codeforces API {method} failed: {payload.get('comment')}"
                        )
                    if "result" not in payload:
                        raise CodeforcesAPIError(f"CF API {method} response has no result: {payload}")
                    return payload["result"]
            if attempt < retry:
                time.sleep(min(30.0, 2.0**attempt))
        raise CodeforcesAPIError(f"Codeforces API {method} failed after {retry + 1} attempts: {last_error}")
