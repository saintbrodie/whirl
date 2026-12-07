from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiortc import RTCConfiguration, RTCIceServer


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("WHIRL_HOST", "127.0.0.1")
    port: int = int(os.getenv("WHIRL_PORT", "8080"))
    models_dir: Path = Path(os.getenv("WHIRL_MODELS_DIR", "models")).resolve()
    stun_url: str = os.getenv("WHIRL_STUN_URL", "stun:stun.l.google.com:19302")
    turn_url: str | None = os.getenv("WHIRL_TURN_URL") or None
    turn_username: str | None = os.getenv("WHIRL_TURN_USERNAME") or None
    turn_credential: str | None = os.getenv("WHIRL_TURN_CREDENTIAL") or None

    def browser_ice_servers(self) -> list[dict[str, Any]]:
        servers: list[dict[str, Any]] = []
        if self.stun_url:
            servers.append({"urls": self.stun_url})
        if self.turn_url:
            server: dict[str, Any] = {"urls": self.turn_url}
            if self.turn_username:
                server["username"] = self.turn_username
            if self.turn_credential:
                server["credential"] = self.turn_credential
            servers.append(server)
        return servers

    def rtc_configuration(self) -> RTCConfiguration:
        servers: list[RTCIceServer] = []
        if self.stun_url:
            servers.append(RTCIceServer(urls=self.stun_url))
        if self.turn_url:
            servers.append(
                RTCIceServer(
                    urls=self.turn_url,
                    username=self.turn_username,
                    credential=self.turn_credential,
                )
            )
        return RTCConfiguration(iceServers=servers)


settings = Settings()
