"""Single-worker WSGI entry point for the browser-only cloud deployment."""
import os

from .app import MODEL_DIR, SERVER_CAMERA, app, invitation_gateway
from .browser_assets import BROWSER_ASSETS, PROJECT, VISION_FILES, export_browser_model

if SERVER_CAMERA:
    raise RuntimeError("Set SIGNBRIDGE_SERVER_CAMERA=0 for the cloud deployment.")

invite = os.environ.get("SIGNBRIDGE_PUBLIC_INVITE", "")
if len(invite) < 32 or not invite.isascii():
    raise RuntimeError("Set a random ASCII SIGNBRIDGE_PUBLIC_INVITE of at least 32 characters.")

if not (PROJECT / "assets" / "hand_landmarker.task").is_file() or not all(
    (BROWSER_ASSETS / "vision" / asset).is_file() for asset in VISION_FILES
):
    raise RuntimeError("Browser recognition assets are missing. Run python -m src.web.browser_assets.")

export_browser_model(MODEL_DIR)
application = invitation_gateway(app, invite)
