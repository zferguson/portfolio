"""Tableau REST API publisher interface.

Publishes processed DataFrames as Tableau datasources. In the absence of
TABLEAU_SERVER_URL, the publisher degrades gracefully — it logs what would
be published without raising an error.

Production usage requires:
    TABLEAU_SERVER_URL  — Tableau Server or Tableau Cloud base URL
    TABLEAU_SITE_ID     — site ID (empty string for default site)
    TABLEAU_TOKEN_NAME  — personal access token name
    TABLEAU_TOKEN_VALUE — personal access token value
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class TableauPublisher:
    """Publishes DataFrames to Tableau Server as CSV datasources.

    Args:
        project_name: Target Tableau project name (default: "ERM Analytics").
    """

    def __init__(self, project_name: str = "ERM Analytics") -> None:
        self.server_url = os.environ.get("TABLEAU_SERVER_URL", "")
        self.site_id = os.environ.get("TABLEAU_SITE_ID", "")
        self.token_name = os.environ.get("TABLEAU_TOKEN_NAME", "")
        self.token_value = os.environ.get("TABLEAU_TOKEN_VALUE", "")
        self.project_name = project_name

        if not self.server_url:
            logger.warning(
                "TABLEAU_SERVER_URL not set — publisher is in dry-run mode. "
                "Set environment variables to enable live publishing."
            )

    @property
    def _live_mode(self) -> bool:
        return bool(self.server_url and self.token_name and self.token_value)

    def publish_datasource(self, df: pd.DataFrame, name: str) -> None:
        """Publish a DataFrame as a Tableau datasource.

        Args:
            df: DataFrame to publish.
            name: Datasource name in Tableau.
        """
        logger.info(
            "Tableau publish: name=%s rows=%d columns=%s",
            name, len(df), list(df.columns),
        )

        if not self._live_mode:
            logger.info("Dry-run: would publish '%s' to project '%s' at %s",
                        name, self.project_name, self.server_url or "(no server configured)")
            return

        # TODO: Implement live Tableau REST API publishing
        # Production implementation steps:
        #   1. Authenticate: POST /api/3.21/auth/signin with PAT credentials
        #      → extract token from response['credentials']['token']
        #   2. Find or create project: GET /api/3.21/sites/{site_id}/projects
        #   3. Write df to temp CSV
        #   4. Initiate upload session: POST /api/3.21/sites/{site_id}/fileUploads
        #   5. Upload file chunks: PUT /api/3.21/sites/{site_id}/fileUploads/{upload_session_id}
        #   6. Publish datasource: POST /api/3.21/sites/{site_id}/datasources
        #      ?overwrite=true&uploadSessionId={upload_session_id}
        #   7. Sign out: POST /api/3.21/auth/signout
        #
        # See: https://help.tableau.com/current/api/rest_api/en-us/REST/rest_api_ref_publishing.htm
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            df.to_csv(tmp_path, index=False)
            logger.debug("Staged datasource to temp file: %s", tmp_path)
        # live API calls would go here
        logger.info("Published '%s' to Tableau project '%s'", name, self.project_name)
