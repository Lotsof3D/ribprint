"""Web addresses the app can open in the user's own web browser, kept in one place
so they are easy to check and change.

Opening one of these is the only thing that happens: ribprint never sends a request
to them itself, and never adds anything to them (no file names, folders, scan
details, version numbers or tracking codes). See server.App.open_print_service.
"""

# Optional "Get this printed by Lotsof3D" link shown after an export, for people
# without a 3D printer. They choose on that page whether to attach their
# print_model.3mf (and report.json); nothing is uploaded by ribprint.
# Leave it empty to hide the link (the "Reveal export folder" button still shows).
# Must be a plain https address with no query string or fragment.
# /ribprinted is the order form. /ribprint is the page about the app (versions up to
# 0.3.34 opened that address, when it still was the form): don't swap them back.
PRINT_SERVICE_URL = "https://lotsof3d.com/ribprinted"
PRINT_SERVICE_NAME = "Lotsof3D"


def print_service_url() -> str:
    """PRINT_SERVICE_URL if it is a plain https address, else "" (link hidden)."""
    from urllib.parse import urlsplit
    u = (PRINT_SERVICE_URL or "").strip()
    try:
        parts = urlsplit(u)
    except ValueError:
        return ""
    if parts.scheme != "https" or not parts.netloc or parts.query or parts.fragment or "@" in parts.netloc:
        return ""
    return u
