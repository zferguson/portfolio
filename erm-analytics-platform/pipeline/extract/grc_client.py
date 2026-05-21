"""GRC API client with mock and live modes.

In mock mode (GRC_MODE=mock, the default), data is loaded from Parquet files
in data/synthetic/. This makes the repository self-contained without requiring
a live GRC system.

In live mode (GRC_MODE=live), the client authenticates with a Bearer token and
calls the configured REST API endpoints with retry logic.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# Resolve project root relative to this file: pipeline/extract/grc_client.py → project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class GRCClient:
    """Client for retrieving risk, assessment, and action plan records.

    Args:
        mode: "mock" (load from Parquet) or "live" (call REST API).
              Defaults to the GRC_MODE environment variable, or "mock" if unset.
    """

    def __init__(self, mode: str | None = None) -> None:
        self.mode = mode or os.environ.get("GRC_MODE", "mock")
        self.base_url = os.environ.get("GRC_API_BASE_URL", "").rstrip("/")
        self.api_token = os.environ.get("GRC_API_TOKEN", "")
        self.timeout = int(os.environ.get("GRC_API_TIMEOUT", "30"))
        self._data_dir = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data" / "synthetic")))

        if self.mode == "live":
            self._session = self._build_session()
            logger.info("GRCClient initialized in LIVE mode: %s", self.base_url)
        else:
            self._session = None
            logger.info("GRCClient initialized in MOCK mode: loading from %s", self._data_dir)

    def _build_session(self) -> requests.Session:
        retry = Retry(
            total=3,
            backoff_factor=2,  # retries at 2s, 4s, 8s
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry)
        session = requests.Session()
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "Authorization": f"Bearer {self.api_token}",
            "Accept": "application/json",
        })
        return session

    def _load_mock(self, filename: str) -> pd.DataFrame:
        path = self._data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Mock data not found: {path}. Run `make generate-data` first."
            )
        start = time.monotonic()
        df = pd.read_parquet(path)
        elapsed = time.monotonic() - start
        logger.debug("Loaded %d rows from %s in %.3fs", len(df), path.name, elapsed)
        return df

    def _get_live(self, endpoint: str) -> pd.DataFrame:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        start = time.monotonic()
        response = self._session.get(url, timeout=self.timeout)
        elapsed = time.monotonic() - start
        response.raise_for_status()
        logger.debug("GET %s → %d in %.3fs", url, response.status_code, elapsed)
        return pd.DataFrame(response.json())

    def get_risks(self) -> pd.DataFrame:
        """Retrieve all active risk records."""
        if self.mode == "mock":
            return self._load_mock("risks.parquet")
        return self._get_live("/risks")

    def get_assessments(self) -> pd.DataFrame:
        """Retrieve all risk assessment records."""
        if self.mode == "mock":
            return self._load_mock("assessments.parquet")
        return self._get_live("/assessments")

    def get_action_plans(self) -> pd.DataFrame:
        """Retrieve all action plan records."""
        if self.mode == "mock":
            return self._load_mock("action_plans.parquet")
        return self._get_live("/action-plans")
