"""
icsi/alert_provider.py — Pluggable Notification & Urgent Alert Infrastructure.

Provides an extensible AlertProvider abstraction for dispatching
urgent emergencies and safety alerts to console, webhooks, or notification endpoints.
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import requests

logger = logging.getLogger("icsi.alert_provider")


class BaseAlertProvider(ABC):
    """Abstract Base Class for all notification providers."""

    @abstractmethod
    def dispatch_alert(self, incident: Dict[str, Any]) -> bool:
        """Dispatch incident payload. Returns True if successful."""
        pass


class ConsoleAlertProvider(BaseAlertProvider):
    """Console / Logger alert provider."""

    def dispatch_alert(self, incident: Dict[str, Any]) -> bool:
        severity = incident.get("severity", "VIOLATION")
        title = incident.get("title", incident.get("type", "Safety Event"))
        worker_id = incident.get("worker_id", "Unknown")
        zone = incident.get("zone", "Live Camera")
        conf = incident.get("confidence", 0.0)

        logger.warning(
            f"🚨 [{severity}] {title} | Worker: {worker_id} | Zone: {zone} | Conf: {int(conf * 100)}%"
        )
        return True


class WebhookAlertProvider(BaseAlertProvider):
    """HTTP Webhook provider for integration with external notification services."""

    def __init__(self, webhook_url: Optional[str] = None):
        self.webhook_url = webhook_url

    def dispatch_alert(self, incident: Dict[str, Any]) -> bool:
        if not self.webhook_url:
            return False
        try:
            resp = requests.post(self.webhook_url, json=incident, timeout=3.0)
            return resp.status_code == 200
        except Exception as e:
            logger.error(f"Webhook alert dispatch failed: {e}")
            return False


class AlertProviderRegistry:
    """Registry managing active alert providers."""

    def __init__(self):
        self.providers: List[BaseAlertProvider] = [ConsoleAlertProvider()]

    def register_provider(self, provider: BaseAlertProvider):
        self.providers.append(provider)

    def dispatch_all(self, incident: Dict[str, Any]) -> int:
        """Dispatch incident to all registered providers. Returns count of successful dispatches."""
        success_count = 0
        for p in self.providers:
            try:
                if p.dispatch_alert(incident):
                    success_count += 1
            except Exception as e:
                logger.error(f"Provider dispatch error: {e}")
        return success_count

_registry_instance: Optional[AlertProviderRegistry] = None

def get_alert_registry() -> AlertProviderRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = AlertProviderRegistry()
    return _registry_instance
