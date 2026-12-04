"""Google Sign-In for the lava web UI — a proper OAuth 2.0 Authorization
Code flow with PKCE (S256) and full server-side ID-token verification,
stdlib only (urllib for the Google round trips, Python integers for the
RSA math — no web framework, no crypto dependency), matching the
hand-rolled philosophy of server.py.

What "proper" buys over the implementation it replaces:

* **PKCE (S256)** — every authorize redirect carries a code challenge
  derived from a secret verifier kept server-side; the token exchange
  presents the verifier, so an intercepted authorization code alone is
  useless.
* **the ID token's RS256 signature is actually verified** against
  Google's published signing keys (JWKS at googleapis.com, cached 1 h,
  refreshed on an unknown kid — Google rotates keys roughly daily).
  RSA PKCS#1 v1.5 with SHA-256 is a modular exponentiation on Python
  ints; at login-a-day volume the math is free. There is **no
  unverified fallback**: if the keys cannot be fetched or the signature
  does not match, the sign-in fails (the old implementation decoded the
  JWT locally whenever Google's tokeninfo endpoint hiccuped and signed
  the user in anyway).
* **claims are checked**: iss (both spellings Google uses), aud == our
  client id, exp (60 s clock-skew leeway), non-empty sub, and
  email_verified whenever an email is relied on.
* **the state parameter** is random, single-use, expiring (10 min) and
  bound to the flow's verifier + redirect URI.
* **no demo masquerade** — without credentials the endpoints answer 503
  with setup instructions instead of silently signing the user into a
  fabricated Google account. A server must never fake a session;
  ``?demo=1`` remains a purely client-side UI preview.

The flow (all state lives server-side):

    browser                     lava                          Google
      |--- GET /auth/google --->|                              |
      |<-- 302 authorize URL ---|  state + PKCE stored, 10 min |
      |--- accounts.google.com consent ------------------------>|
      |<-- 302 /auth/google/callback?code&state ---------------|
      |--- GET ...?code&state ->|                              |
      |                         |-- POST /token (code+verifier)|
      |                         |<-- access_token + id_token --|
      |                         |-- GET /oauth2/v3/certs       |
      |                         |    verify RS256 signature    |
      |<-- 302 / + lava_sid ----|  (HttpOnly, SameSite=Lax, 7d)|
      |--- GET /auth/me ------->|  (user or null)              |

Sessions are in-memory (a restart signs everyone out — fine for a
personal LAN assistant) and keyed by a 256-bit ``lava_sid`` cookie.

Setup (Google Cloud console -> APIs & Services -> Credentials -> OAuth
client ID, type "Web application", authorized redirect URI
``<base>/auth/google/callback``), then either lava.toml / settings:

    [webui]
    oauth_client_id     = "1234-abc.apps.googleusercontent.com"
    oauth_client_secret = "..."
    oauth_redirect_base = "https://lava.example.com"   # loopback: omit

or the environment / .env: GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET.

Google accepts plain-http redirect URIs only on loopback (RFC 8252), so
the redirect URI is derived from the request Host when browsing via
localhost/127.0.0.1, and must be given explicitly via
``oauth_redirect_base`` for any LAN/https deployment.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
SCOPES = "openid email profile"

SESSION_COOKIE = "lava_sid"
SESSION_TTL = 7 * 24 * 3600          # one week
FLOW_TTL = 600                       # ten minutes to finish consent
_HTTP_TIMEOUT = 8.0
_CLOCK_SKEW = 60.0                   # seconds of leeway on exp
_JWKS_CACHE_S = 3600.0               # refresh Google's keys hourly


@dataclass
class User:
    """What the UI needs after sign-in (rendered by /auth/me)."""

    name: str
    email: str
    picture: str | None
    sub: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "email": self.email,
            "picture": self.picture,
            "sub": self.sub,
        }


class SessionStore:
    """sid -> (User, expires_at). In-memory, thread-safe, sweeps lazily."""

    def __init__(self, ttl: int = SESSION_TTL) -> None:
        self._ttl = ttl
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[User, float]] = {}

    def create(self, user: User) -> tuple[str, int]:
        sid = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            self._sweep(now)
            self._sessions[sid] = (user, now + self._ttl)
        return sid, self._ttl

    def get(self, sid: str | None) -> User | None:
        if not sid:
            return None
        with self._lock:
            entry = self._sessions.get(sid)
            if entry is None:
                return None
            user, expires = entry
            if expires < time.time():
                del self._sessions[sid]
                return None
            return user

    def drop(self, sid: str | None) -> None:
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)

    def _sweep(self, now: float) -> None:
        dead = [k for k, (_, exp) in self._sessions.items() if exp < now]
        for k in dead:
            del self._sessions[k]


class AuthError(RuntimeError):
    """Raised for every sign-in failure; message is safe to show."""


# --------------------------------------------------------------------------- #
# JWT / JWKS verification (pure stdlib)                                        #
# --------------------------------------------------------------------------- #

# DER DigestInfo header for a SHA-256 hash (RFC 8017, PKCS#1 v1.5)
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")

_KNOWN_ISSUERS = ("https://accounts.google.com", "accounts.google.com")


def _b64url_decode(s: str) -> bytes:
    raw = s + "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(raw.encode("ascii"))


def _b64url_int(s: str) -> int:
    return int.from_bytes(_b64url_decode(s), "big")


def _em_pkcs1v15_sha256(message: bytes, k: int) -> bytes:
    """The expected encoded message EM for a valid RS256 signature."""
    t = _SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
    return b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t


def rsa_pkcs1v15_sha256_verify(
    n: int, e: int, signature: bytes, message: bytes
) -> bool:
    """RS256 = RSA PKCS#1 v1.5 signature over SHA-256(message).

    ``sig^e mod n`` must equal the padded digest of the message, byte
    for byte. Pure Python on ints — a 2048-bit verification is a few
    milliseconds, and sign-ins are rare.
    """
    k = (n.bit_length() + 7) // 8
    if len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    return secrets.compare_digest(em, _em_pkcs1v15_sha256(message, k))


class _JwksCache:
    """Google's public signing keys, fetched once an hour (and re-fetched
    on an unknown kid — keys rotate). A fetch failure raises AuthError:
    without the real keys there is no verification, and without
    verification there is no login."""

    def __init__(self, url: str = JWKS_URL, timeout: float = _HTTP_TIMEOUT) -> None:
        self._url = url
        self._timeout = timeout
        self._keys: dict[str, tuple[int, int]] = {}   # kid -> (n, e)
        self._expires = 0.0
        self._lock = threading.Lock()

    def key_for(self, kid: str) -> tuple[int, int] | None:
        with self._lock:
            if time.time() >= self._expires:
                self._fetch()
            key = self._keys.get(kid)
            if key is None:
                # unknown kid: the keys may have rotated since the last
                # fetch — one refresh, then it is a real mismatch
                self._fetch()
                key = self._keys.get(kid)
            return key

    def _fetch(self) -> None:
        try:
            with urllib.request.urlopen(self._url, timeout=self._timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            raise AuthError(f"could not fetch Google's signing keys: {exc}") from exc
        keys: dict[str, tuple[int, int]] = {}
        for jk in data.get("keys", []):
            if jk.get("kty") != "RSA" or not (jk.get("kid") and jk.get("n") and jk.get("e")):
                continue
            try:
                keys[str(jk["kid"])] = (_b64url_int(jk["n"]), _b64url_int(jk["e"]))
            except Exception:
                continue
        if not keys:
            raise AuthError("Google's signing-key response carried no RSA keys")
        self._keys = keys
        self._expires = time.time() + _JWKS_CACHE_S


def verify_id_token(id_token: str, client_id: str, jwks: _JwksCache) -> dict:
    """Verify an id_token the way Google's own docs prescribe (signature,
    issuer, audience, expiry) and return its claims — or raise AuthError.

    This is the ONLY path from a token to a User: a failed signature
    check, an unreachable JWKS or a claim mismatch all refuse the login.
    """
    parts = id_token.split(".")
    if len(parts) != 3:
        raise AuthError("id_token is malformed")
    h64, p64, s64 = parts
    try:
        header = json.loads(_b64url_decode(h64))
        claims = json.loads(_b64url_decode(p64))
        signature = _b64url_decode(s64)
        signing_input = f"{h64}.{p64}".encode("ascii")
    except Exception as exc:
        raise AuthError("id_token is not decodable") from exc
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise AuthError("id_token header/payload are not JSON objects")
    if header.get("alg") != "RS256" or not header.get("kid"):
        raise AuthError("id_token must be RS256 with a key id")
    key = jwks.key_for(str(header["kid"]))
    if key is None:
        raise AuthError("id_token was signed by an unknown key")
    n, e = key
    if not rsa_pkcs1v15_sha256_verify(n, e, signature, signing_input):
        raise AuthError("id_token signature verification failed")
    if str(claims.get("iss", "")) not in _KNOWN_ISSUERS:
        raise AuthError("id_token issuer mismatch")
    if claims.get("aud") != client_id:
        raise AuthError("id_token audience mismatch")
    try:
        exp = float(claims.get("exp", 0.0))
    except (TypeError, ValueError):
        exp = 0.0
    if exp + _CLOCK_SKEW < time.time():
        raise AuthError("id_token expired")
    if not str(claims.get("sub", "")):
        raise AuthError("id_token has no subject")
    if claims.get("email") and claims.get("email_verified") is False:
        raise AuthError("Google has not verified that email address")
    return claims


# --------------------------------------------------------------------------- #
# the authorization-code flow with PKCE                                        #
# --------------------------------------------------------------------------- #


class GoogleAuth:
    """Config + state for the authorization-code flow."""

    def __init__(
        self,
        *,
        client_id: str = "",
        client_secret: str = "",
        redirect_base: str = "",
    ) -> None:
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        # normalise: scheme + host[:port], no trailing slash
        base = (redirect_base or "").strip().rstrip("/")
        self.redirect_base = base or None
        self.sessions = SessionStore()
        self.jwks = _JwksCache()
        # state -> {verifier, redirect_uri, expires}: what a live consent
        # round trip carries; single-use and expiring
        self._flows: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # capabilities reported to the UI                                     #
    # ------------------------------------------------------------------ #

    @property
    def configured(self) -> bool:
        """True when real Google credentials are present."""
        return bool(self.client_id and self.client_secret)

    @property
    def sign_in_available(self) -> bool:
        return self.configured

    # ------------------------------------------------------------------ #
    # redirect URI (loopback gets http:// for free, RFC 8252)             #
    # ------------------------------------------------------------------ #

    def redirect_uri(self, host_header: str | None) -> str | None:
        host = (host_header or "").strip()
        if self.redirect_base:
            return f"{self.redirect_base}/auth/google/callback"
        if host and (host.startswith("localhost:") or host.startswith("127.0.0.1:")
                     or host in ("localhost", "127.0.0.1")):
            return f"http://{host}/auth/google/callback"
        return None

    # ------------------------------------------------------------------ #
    # step 1: the authorize redirect (PKCE S256)                          #
    # ------------------------------------------------------------------ #

    def begin(self, redirect_uri: str) -> str:
        """Issue the authorize URL and remember the flow it starts.

        The verifier never leaves the server; only its SHA-256 travels
        to Google as the code challenge. The state binds the flow so the
        callback can find the verifier again — and proves the callback
        was initiated here, not by a third party.
        """
        verifier = secrets.token_urlsafe(64)          # 86 chars (43-128 allowed)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")               # 43 chars, S256
        state = secrets.token_urlsafe(24)
        with self._lock:
            now = time.time()
            dead = [k for k, f in self._flows.items() if f["expires"] < now]
            for k in dead:
                del self._flows[k]
            self._flows[state] = {
                "verifier": verifier,
                "redirect_uri": redirect_uri,
                "expires": now + FLOW_TTL,
            }
        q = urllib.parse.urlencode({
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": SCOPES,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "access_type": "online",       # refresh token not needed
            "include_granted_scopes": "false",
            "prompt": "select_account",
        })
        return f"{AUTHORIZE_URL}?{q}"

    # ------------------------------------------------------------------ #
    # step 2: code + verifier -> tokens -> VERIFIED profile               #
    # ------------------------------------------------------------------ #

    def exchange(self, code: str, state: str) -> User:
        """Redeem the authorization code (with the PKCE verifier) and
        return the user the verified id_token describes."""
        flow = self._consume_state(state)
        data = urllib.parse.urlencode({
            "code": code,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code_verifier": flow["verifier"],
            "redirect_uri": flow["redirect_uri"],
            "grant_type": "authorization_code",
        }).encode("ascii")
        req = urllib.request.Request(
            TOKEN_URL, data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as r:
                tokens = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AuthError(f"token exchange failed: HTTP {exc.code}") from exc
        except Exception as exc:
            raise AuthError(f"token exchange failed: {exc}") from exc
        id_token = tokens.get("id_token")
        if not id_token:
            raise AuthError("Google sent no id_token")
        claims = verify_id_token(str(id_token), self.client_id, self.jwks)
        return User(
            name=str(claims.get("name") or claims.get("email") or "Google user"),
            email=str(claims.get("email", "")),
            picture=str(claims["picture"]) if claims.get("picture") else None,
            sub=str(claims.get("sub", "")),
        )

    def _consume_state(self, state: str) -> dict:
        """Single-use, expiring state = the CSRF protection on the callback:
        the value must exist in our dict (issued by begin(), never shown
        to anyone but Google + this browser) and is removed on use."""
        if not state:
            raise AuthError("missing state")
        with self._lock:
            flow = self._flows.pop(state, None)
        if flow is None:
            raise AuthError("unknown or reused state — restart sign-in")
        if flow["expires"] < time.time():
            raise AuthError("sign-in expired — try again")
        return flow


# --------------------------------------------------------------------------- #
# cookie plumbing                                                              #
# --------------------------------------------------------------------------- #


def cookie_header(sid: str, max_age: int) -> str:
    return (f"{SESSION_COOKIE}={sid}; Path=/; Max-Age={max_age}; "
            f"HttpOnly; SameSite=Lax")


CLEAR_COOKIE = (f"{SESSION_COOKIE}=; Path=/; Max-Age=0; "
                f"HttpOnly; SameSite=Lax")


def parse_cookies(header: str | None) -> dict[str, str]:
    if not header:
        return {}
    out: dict[str, str] = {}
    for part in header.split(";"):
        key, sep, value = part.strip().partition("=")
        if sep:
            out[key] = value
    return out


def etag_of(sid: str) -> str:
    """Short stable hash so the UI can detect session identity changes."""
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()[:12]
