"""Shared bearer-token auth for the legacy and ``/v1`` API surfaces.

Two separate token rules apply:
  * **Chat routes** (``api_key``): opt-in — when ``api_key`` is empty, chat
    stays open; when set, chat requires ``Authorization: Bearer <api_key>``.
  * **Owner routes** (``owner_token``): mandatory — never falls back to the
    chat ``api_key``, and an empty ``owner_token`` is refused rather than open.
    The sole exception is an install that has not been set up yet (and has no
    ``owner_token``), which may reach only the routes needed by the first-run
    setup wizard until setup finishes and generates the token.

Config is re-read on every request so setting or rotating a token takes
effect immediately without a restart. Token comparison is constant-time
(``secrets.compare_digest``).
"""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from runtime.security import generate_owner_token, tokens_equal  # noqa: F401

# Routes the browser setup wizard calls before setup completes and generates
# the install's owner_token. Nothing else in the owner area is reachable
# without an owner_token, even on a brand-new install.
SETUP_ALLOWED_ROUTES: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/admin/config"),
    ("POST", "/admin/config"),
    ("GET", "/admin/codex/models"),
    ("POST", "/admin/llm/models"),
    ("POST", "/admin/test/llm"),
    ("GET", "/admin/soul/presets"),
    ("POST", "/admin/soul/draft"),
    ("POST", "/admin/soul"),
    ("POST", "/admin/life/experiences/text"),
    ("POST", "/admin/life/experiences/upload"),
})


def extract_bearer_token(authorization: str | None) -> str | None:
    """Pull the token out of an ``Authorization: Bearer ...`` header."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return None


def verify_bearer(token: str | None, expected: str | None) -> None:
    """Raise 401 unless ``token`` matches the configured ``expected`` key.

    If ``expected`` is empty, auth is disabled and this is a no-op (chat routes).
    """
    expected_key = str(expected or "")
    if not expected_key:
        return
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not tokens_equal(token, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def verify_owner_token(token: str | None, expected: str | None) -> None:
    """Raise 401 unless ``expected`` is non-empty and ``token`` matches it.

    Unlike :func:`verify_bearer`, an empty ``expected`` owner token is never open.
    """
    expected_key = str(expected or "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Owner token is not configured",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not tokens_equal(token, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def owner_secret(config) -> str:
    """The token that opens the owner area: ``owner_token`` only (never ``api_key``)."""
    return str(getattr(config, "owner_token", "") or "").strip()


def build_require_owner(
    config_getter,
    *,
    setup_required_getter=None,
    setup_routes: frozenset[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
    on_missing_token_when_closed=None,
):
    """FastAPI dependency for the owner area (study log, settings, debug, evaluation).

    Requires ``owner_token``; never falls back to the chat ``api_key`` and never
    treats an empty ``owner_token`` as open. The only time a route is reachable
    without a token is a brand-new install whose setup window is still open (and
    which has no ``owner_token`` yet), and then only for ``setup_routes``.
    When no token exists and the setup window is closed, ``on_missing_token_when_closed``
    may generate and save one before the request is refused with 401.
    """
    allowed_setup = frozenset(setup_routes)

    async def require_owner(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> None:
        config = config_getter()
        expected = owner_secret(config)
        if not expected:
            window_open = (
                bool(setup_required_getter(config))
                if setup_required_getter is not None
                else False
            )
            if window_open and (request.method.upper(), request.url.path) in allowed_setup:
                return
            if not window_open and on_missing_token_when_closed is not None:
                if on_missing_token_when_closed(config):
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail=(
                            "Owner token was not configured. A new owner token has been "
                            "generated and saved under owner_token in the configuration file."
                        ),
                        headers={"WWW-Authenticate": "Bearer"},
                    )
        verify_owner_token(extract_bearer_token(authorization), expected)

    return require_owner


def build_require_bearer(config_getter):
    """FastAPI dependency factory enforcing the currently-configured api_key.

    ``config_getter`` is invoked per request so in-process key rotation is
    honored without re-mounting routes.
    """

    async def require_bearer(
        authorization: str | None = Header(default=None),
    ) -> None:
        verify_bearer(
            extract_bearer_token(authorization),
            config_getter().api_key,
        )

    return require_bearer
