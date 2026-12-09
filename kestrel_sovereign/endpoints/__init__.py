# Kestrel API Endpoints
from fastapi import APIRouter

# Core routers (always present, not feature-gated)
from .agent import router as agent_router
from .task_inbox import router as task_inbox_router
from .conversations import router as conversations_router
from .memories import router as memories_router
from .sovereignty import router as sovereignty_router
from .database import router as database_router
from .models import router as models_router
from .security import router as security_router
from .commands import router as commands_router
from .files import router as files_router
from .saved_items import router as saved_items_router
from .metrics import router as metrics_router
from .observability import router as observability_router
from .features import router as features_router
from .ui import router as ui_router
from .github import router as github_router
from .hold import router as hold_router
from .host_stop import router as host_stop_router
from .host_releases import router as host_releases_router
from .mcp_oauth import router as mcp_oauth_public_router
from .mcp_server import router as mcp_server_consent_router

# Feature-contributed routers (voice, spawn) are no longer
# imported here. They are mounted dynamically via Feature.get_router()
# during server startup. See server.py _mount_feature_routers().

__all__ = [
    "agent_router",
    "task_inbox_router",
    "conversations_router",
    "memories_router",
    "sovereignty_router",
    "database_router",
    "models_router",
    "security_router",
    "commands_router",
    "files_router",
    "saved_items_router",
    "metrics_router",
    "observability_router",
    "features_router",
    "ui_router",
    "github_router",
    "hold_router",
    "host_stop_router",
    "host_releases_router",
    "mcp_oauth_public_router",
    "mcp_server_consent_router",
]
