"""Small synchronous FaceFusion v4 API adapter.

Network calls should be run with asyncio.to_thread by the Whirl client so
slow GPU uploads and HTTP negotiations do not block its WebRTC event loop.
"""
import os
import threading
from urllib.parse import urlsplit

import requests


class FaceFusionBackend:
    def __init__(self, base_url, api_key=""):
        url = base_url.strip().rstrip("/")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("FaceFusion URL must be an http:// or https:// URL")
        self.base_url = url
        self.api_key = api_key
        self.session = requests.Session()
        self._lock = threading.RLock()
        self.refresh_token = None
        self.stream_open = False

    def _request(self, method, path, *, authenticated=True, timeout=20, **kwargs):
        with self._lock:
            if authenticated and not self.refresh_token:
                raise RuntimeError("FaceFusion session has not been opened")
            response = self.session.request(
                method, self.base_url + path, timeout=timeout, **kwargs
            )
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                detail = response.text[:300].strip()
                raise RuntimeError(
                    f"FaceFusion {method} {path} returned HTTP {response.status_code}: {detail}"
                ) from exc
            return response

    def open(self, source_path, model):
        """Open one API session, upload and select its source, select a model."""
        if not os.path.isfile(source_path):
            raise FileNotFoundError(f"Source image not found: {source_path}")
        with self._lock:
            body = {"api_key": self.api_key} if self.api_key else {}
            reply = self._request(
                "POST", "/session", authenticated=False, json=body
            ).json()
            access = reply["access_token"]
            self.refresh_token = reply["refresh_token"]
            self.session.headers.update({"Authorization": f"Bearer {access}"})
            try:
                # A file needs an image extension; the v4 API validates content.
                with open(source_path, "rb") as image:
                    uploaded = self._request(
                        "POST", "/assets?type=source",
                        files={"file": (os.path.basename(source_path), image)},
                        timeout=60
                    ).json()
                source_ids = uploaded.get("asset_ids", [])
                if not source_ids:
                    raise RuntimeError("FaceFusion did not return a source asset ID")
                self._request(
                    "PUT", "/state?action=select&type=source",
                    json={"asset_ids": source_ids}
                )
                self._request(
                    "PUT", "/state",
                    json={"processors": ["face_swapper"], "face_swapper_model": model}
                )
            except Exception:
                self.close()
                raise

    def offer(self, sdp):
        """Negotiate v4's separate send-only and receive-only video tracks."""
        response = self._request(
            "POST", "/stream", data=sdp.encode("utf-8"),
            headers={"Content-Type": "application/sdp"}, timeout=40
        )
        self.stream_open = True
        return response.text

    def refresh(self):
        """Tokens rotate; the session remains alive for another 10 minutes."""
        with self._lock:
            if not self.refresh_token:
                return
            response = self._request(
                "PUT", "/session", authenticated=False,
                json={"refresh_token": self.refresh_token}
            ).json()
            self.refresh_token = response["refresh_token"]
            self.session.headers.update(
                {"Authorization": "Bearer " + response["access_token"]}
            )

    def close(self):
        """Best-effort cleanup, including after a partial negotiation."""
        with self._lock:
            if self.refresh_token:
                if self.stream_open:
                    try:
                        self._request("DELETE", "/stream", timeout=5)
                    except Exception:
                        pass
                try:
                    self._request("DELETE", "/session", timeout=5)
                except Exception:
                    pass
            self.stream_open = False
            self.refresh_token = None
            self.session.headers.pop("Authorization", None)
            self.session.close()
