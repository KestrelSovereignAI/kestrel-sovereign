/**
 * Kestrel Sovereign Console - Testable API Client
 *
 * Issues calls to canonical Kestrel paths (e.g. /api/identity, /agent/invoke).
 * Hosts that embed Kestrel UI under a different URL shape are responsible for
 * routing those canonical paths back to the right backend (e.g. by mounting
 * Kestrel UI under a path prefix and forwarding /api/* to a per-agent
 * subprocess). See issue #863 for the rationale.
 *
 * Auth is delegated to an `authProvider` so a host can supply its own
 * (e.g. a JWT it minted) without modifying Kestrel. The default provider
 * preserves the standalone Kestrel-server behavior: try /api/auth/key,
 * fall back to /auth/me, then offer local password-style API-key entry before
 * redirecting to /auth/login.
 */

const HOST_LEVEL_AGENTS_RE = /^\/api\/agents\/[^/]+\/(start|stop|status|logs)/;
// A bare ``/api/agents/{name}`` (no further path segments) is the multi-agent
// manager's own resource — create/delete of an agent (#2208), not a per-agent
// proxy target. It must NOT be host-agent-prefixed into
// ``/api/agents/{selected}/api/agents/{name}``.
const HOST_LEVEL_AGENT_RESOURCE_RE = /^\/api\/agents\/[^/]+(\?.*)?$/;

// Host-scoped surfaces (#2293): the multi-agent host serves host-feature routes
// at the host ROOT (``/api/host/…`` for the host CSRF + UI-contributions
// endpoints, ``/host/…`` for host-feature static assets). These must NEVER be
// host-agent-prefixed — they belong to the host, not the selected agent — or
// they'd be proxied into ``/api/agents/{selected}/api/host/…`` and 404.
const HOST_ROOT_RE = /^\/(api\/host|host)(\/|\?|$)/;

// HTTP methods that mutate state and therefore require a CSRF token when the
// caller is cookie-authenticated. Mirrors the server's STATE_CHANGING_METHODS
// (kestrel_sovereign/security/csrf.py). Safe methods carry no CSRF header.
const STATE_CHANGING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

// Header the console echoes the double-submit CSRF token in. Mirrors the
// server's CSRF_HEADER_NAME.
const CSRF_HEADER_NAME = 'X-CSRF-Token';

const MAX_ERROR_TEXT_LENGTH = 1000;
const MAX_ERROR_DETAILS = 20;
const MAX_ERROR_CODE_LENGTH = 128;

function isAbortError(error) {
    return !!(error && error.name === 'AbortError');
}

function throwIfAborted(signal) {
    if (!signal?.aborted) return;
    if (signal.reason) throw signal.reason;
    const error = new Error('The operation was aborted.');
    error.name = 'AbortError';
    throw error;
}

function normalizeCorrelationId(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    if (!trimmed || trimmed.length > 128) return null;
    return /^[A-Za-z0-9._:-]+$/.test(trimmed) ? trimmed : null;
}

function normalizeErrorCode(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    if (!trimmed || trimmed.length > MAX_ERROR_CODE_LENGTH) return null;
    return /^[A-Za-z0-9._:-]+$/.test(trimmed) ? trimmed : null;
}

function normalizeUserText(value) {
    if (typeof value !== 'string') return '';
    // An upstream proxy may place an entire HTML error page in a nominal JSON
    // message field. Treat document/script/style markup as non-displayable,
    // just as the raw-text response path does, rather than surfacing fragments.
    if (looksLikeHtml(value)) return '';
    let text = value
        .slice(0, MAX_ERROR_TEXT_LENGTH * 4)
        .replace(/<\/?[A-Za-z][^>]*(?:>|$)/g, ' ')
        .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    // Error payloads sometimes contain exception strings from upstream SDKs.
    // Redact common credential assignments before anything becomes visible.
    text = text
        .replace(/\b(authorization)\s*[:=]\s*(?:bearer\s+)?\S+/gi, '$1: [redacted]')
        .replace(/\b(api[ _-]?key|access[ _-]?token|password|secret)\s*[:=]\s*\S+/gi, '$1: [redacted]')
        .replace(/\bbearer\s+[A-Za-z0-9._~+/-]+=*/gi, 'Bearer [redacted]')
        .replace(/\bsk-[A-Za-z0-9_-]{12,}\b/g, '[redacted]');
    return text.slice(0, MAX_ERROR_TEXT_LENGTH);
}

function looksLikeHtml(value) {
    return typeof value === 'string' && /<\s*(?:!doctype|html|head|body|script|style)\b/i.test(value);
}

function firstUserText(...values) {
    for (const value of values) {
        const text = normalizeUserText(value);
        if (text) return text;
    }
    return '';
}

function normalizeDetailItem(item) {
    if (typeof item === 'string') {
        const message = normalizeUserText(item);
        return message ? { message } : null;
    }
    if (!item || typeof item !== 'object' || Array.isArray(item)) return null;

    const rawLocation = item.location ?? item.loc;
    const rawLocationParts = Array.isArray(rawLocation)
        ? rawLocation
        : (typeof rawLocation === 'string' || typeof rawLocation === 'number'
            ? [rawLocation]
            : []);
    const locationParts = rawLocationParts
        .filter((part) => typeof part === 'string' || typeof part === 'number')
        .map((part) => normalizeUserText(String(part)))
        .filter(Boolean);
    const message = firstUserText(
        item.message,
        item.msg,
        item.reason,
        typeof item.detail === 'string' ? item.detail : '',
        typeof item.error === 'string' ? item.error : '',
        item.title,
    );
    if (!message) return null;

    const normalized = { message };
    if (locationParts.length) normalized.location = locationParts.join('.');
    const code = normalizeErrorCode(item.code) || normalizeErrorCode(item.type);
    if (code) normalized.code = code;
    return normalized;
}

function normalizeDetails(value) {
    const items = Array.isArray(value) ? value : [value];
    return items
        .slice(0, MAX_ERROR_DETAILS)
        .map(normalizeDetailItem)
        .filter(Boolean);
}

function detailDisplay(detail) {
    return detail.location ? `${detail.location}: ${detail.message}` : detail.message;
}

/**
 * Typed error returned for every non-successful HTTP response.
 *
 * `body` is retained for structured consumers such as upgrade/tier gates.
 * `message` and `details` are separately normalized for safe user display.
 */
export class ApiError extends Error {
    constructor({ status, body, code = null, message, details = [], correlationId = null }) {
        const safeCorrelationId = normalizeCorrelationId(correlationId);
        const baseMessage = normalizeUserText(message) || `HTTP ${status}`;
        super(safeCorrelationId
            ? `${baseMessage} (Reference: ${safeCorrelationId})`
            : baseMessage);
        this.name = 'ApiError';
        this.status = status;
        this.body = body;
        this.code = normalizeErrorCode(code);
        this.details = normalizeDetails(details).slice(0, MAX_ERROR_DETAILS);
        this.correlationId = safeCorrelationId;
    }
}

async function readResponseErrorBody(response) {
    if (typeof response.text === 'function') {
        try {
            const raw = await response.text();
            if (!raw || !raw.trim()) return null;
            try {
                return JSON.parse(raw);
            } catch (_) {
                return raw;
            }
        } catch (error) {
            if (isAbortError(error)) throw error;
            // Some test doubles and non-standard fetch implementations expose
            // json() but no usable text() body. Fall through to that path.
        }
    }
    if (typeof response.json === 'function') {
        try {
            return await response.json();
        } catch (error) {
            if (isAbortError(error)) throw error;
            return null;
        }
    }
    return null;
}

/** Parse a failed Fetch Response into the console's single ApiError shape. */
export async function parseResponseError(response, {
    fallbackMessage = '',
    signal = null,
} = {}) {
    throwIfAborted(signal);
    const status = Number.isInteger(response?.status) ? response.status : 0;
    const body = await readResponseErrorBody(response || {});
    // Body readers do not consistently reject with AbortError when callers
    // supply a custom abort reason. Consult the request signal after the await
    // so cancellation is never flattened into an HTTP ApiError.
    throwIfAborted(signal);
    const envelope = body && typeof body === 'object' && !Array.isArray(body)
        && body.error && typeof body.error === 'object' && !Array.isArray(body.error)
        ? body.error
        : null;

    const details = [
        ...normalizeDetails(envelope?.details),
        ...normalizeDetails(body && typeof body === 'object' && !Array.isArray(body)
            ? body.detail
            : null),
    ].filter((detail, index, all) => all.findIndex((candidate) => (
        candidate.message === detail.message
        && candidate.location === detail.location
        && candidate.code === detail.code
    )) === index).slice(0, MAX_ERROR_DETAILS);

    const objectBody = body && typeof body === 'object' && !Array.isArray(body) ? body : null;
    let message = firstUserText(
        envelope?.message,
        objectBody?.message,
        typeof objectBody?.detail === 'string' ? objectBody.detail : '',
        typeof objectBody?.error === 'string' ? objectBody.error : '',
    );

    const detailSummary = details.slice(0, 3).map(detailDisplay).join('; ');
    if (detailSummary && (!message || /^request validation failed\.?$/i.test(message))) {
        const prefix = message || (status === 422 ? 'Request validation failed.' : 'Request failed.');
        message = `${prefix} ${detailSummary}`;
    }
    if (!message && typeof body === 'string' && !looksLikeHtml(body)) {
        message = normalizeUserText(body);
    }
    message = message
        || normalizeUserText(fallbackMessage)
        || normalizeUserText(response?.statusText)
        || `HTTP ${status}`;

    let correlationId = null;
    try {
        correlationId = normalizeCorrelationId(response?.headers?.get?.('X-Correlation-ID'));
    } catch (_) { /* malformed/non-standard headers — use the envelope fallback */ }
    correlationId = correlationId || normalizeCorrelationId(envelope?.correlation_id);

    const code = normalizeErrorCode(envelope?.code)
        || normalizeErrorCode(objectBody?.code);

    return new ApiError({ status, body, code, message, details, correlationId });
}

// Canonical list of known UI capability keys (#879, #2041).
//
// Two classes live here:
//   * core/static — host-chrome + console capabilities with no backing feature
//     (chrome, chat, conversations, …). A host opts out by setting the key
//     ``false`` on ``KESTREL_UI_CONFIG.capabilities``; missing keys default to
//     ``true`` so standalone Kestrel renders unchanged.
//   * feature-backed (#2041) — voice, spawn, memory, … . These are NO LONGER
//     static defaults: their effective value is *derived* from the enabled
//     feature set, computed server-side and delivered via
//     ``KESTREL_UI_CONFIG.featureCapabilities`` (or ``GET /api/ui/capabilities``).
//     A new feature gains a working ``hasCapability(<name>)`` with zero edits
//     here. The entries below stay only as a canonical-name catalogue.
//
// Object-shaped values are supported via dot-paths (e.g. ``keys.agent``):
// any sub-key absent from the host config is treated as ``true``.
export const CAPABILITY_KEYS = Object.freeze({
    chrome: true,         // console brand/nav chrome; set false for chat-only embeds
    chat: true,
    identity: true,
    constitution: true,
    privacy: true,
    memory: true,
    tasks: true,
    sovereignty: true,
    storage: true,
    wallet: true,
    conversations: true,
    keys: true,           // object: { agent, user, platform }
    audit: true,
    permissions: true,
    multi_agent: true,        // host-level: "Other agents" sidebar (/api/agents)
    spawn: true,
    featureStore: true,
    metrics: true,
    voice: true,
});

function getRequiredDependency(name, value) {
    if (!value) {
        throw new Error(`API client requires ${name}`);
    }
    return value;
}

export function isHostLevelEndpoint(endpoint) {
    if (endpoint === '/api/agents' || endpoint.startsWith('/api/agents?')) return true;
    if (HOST_LEVEL_AGENTS_RE.test(endpoint)) return true;
    if (HOST_LEVEL_AGENT_RESOURCE_RE.test(endpoint)) return true;
    if (HOST_ROOT_RE.test(endpoint)) return true;
    if (endpoint === '/api/auth/key' || endpoint.startsWith('/api/auth/')) return true;
    if (endpoint === '/health') return true;
    return false;
}

export function applyHostAgentPrefix(endpoint, selectedHostAgent) {
    if (!selectedHostAgent || isHostLevelEndpoint(endpoint)) {
        return endpoint;
    }
    return `/api/agents/${encodeURIComponent(selectedHostAgent)}${endpoint}`;
}

// Build a host-ROOT URL for a host-scoped endpoint (#2293). Host features and
// host management routes are served by the host itself, so the path is used
// verbatim — never host-agent-prefixed. Exported for symmetry with
// applyHostAgentPrefix and for unit tests.
export function buildHostUrl(endpoint) {
    return endpoint;
}

// POST /api/sovereignty/export accepts the endpoint's ALLOWED_TIERS: `local`,
// `ipfs`, `filecoin`. The console used to send the StorageTier enum names
// (`LOCAL_ONLY`, `IPFS`, `FILECOIN`), which the endpoint rejects with HTTP 400,
// and stored export receipts carry either spelling. Every accepted spelling is
// mapped explicitly: a bare toLowerCase() is not enough, because `local_only`
// is not `local` (#2876).
const SOVEREIGNTY_EXPORT_TIERS = new Map([
    ['local', 'local'],
    ['local_only', 'local'],
    ['LOCAL_ONLY', 'local'],
    ['ipfs', 'ipfs'],
    ['IPFS', 'ipfs'],
    ['filecoin', 'filecoin'],
    ['FILECOIN', 'filecoin'],
]);

// Map a storage tier to the spelling POST /api/sovereignty/export accepts.
// Anything outside the map throws, naming the tier, rather than reaching the
// endpoint as an HTTP 400. Exported for unit tests.
export function normalizeSovereigntyExportTier(tier) {
    const normalized = SOVEREIGNTY_EXPORT_TIERS.get(tier);
    if (normalized === undefined) {
        const shown = typeof tier === 'string' ? JSON.stringify(tier) : `of type ${typeof tier}`;
        const accepted = [...new Set(SOVEREIGNTY_EXPORT_TIERS.values())].join(', ');
        throw new Error(`Unknown sovereignty export tier ${shown}; expected one of: ${accepted}`);
    }
    return normalized;
}

// The error code a security route answers with when the change needs the
// Sovereign's own key. The console asks for the host key on this code and on
// no other (rv-security-routes-2).
export const SOVEREIGN_AUTHORITY_REQUIRED = 'sovereign_authority_required';

export function requestApiKeyFromOperator({
    documentRef = globalThis.document,
    purpose = 'unlock',
} = {}) {
    const stepUp = purpose === 'sovereign';
    const root = documentRef?.body || documentRef?.documentElement;
    if (!root || typeof documentRef?.createElement !== 'function') {
        return Promise.resolve(null);
    }

    return new Promise((resolve) => {
        const overlay = documentRef.createElement('div');
        overlay.id = 'kestrel-api-key-entry';
        overlay.setAttribute('role', 'presentation');
        Object.assign(overlay.style, {
            position: 'fixed',
            inset: '0',
            zIndex: '2147483647',
            display: 'grid',
            placeItems: 'center',
            padding: '1.5rem',
            background: 'rgba(4, 8, 18, 0.82)',
        });

        const dialog = documentRef.createElement('section');
        dialog.setAttribute('role', 'dialog');
        dialog.setAttribute('aria-modal', 'true');
        dialog.setAttribute('aria-labelledby', 'kestrel-api-key-entry-title');
        Object.assign(dialog.style, {
            width: 'min(32rem, 100%)',
            padding: '1.5rem',
            border: '1px solid rgba(148, 163, 184, 0.35)',
            borderRadius: '0.9rem',
            color: '#e2e8f0',
            background: '#111827',
            boxShadow: '0 24px 80px rgba(0, 0, 0, 0.55)',
        });

        const title = documentRef.createElement('h1');
        title.id = 'kestrel-api-key-entry-title';
        title.textContent = stepUp ? 'Sovereign approval needed' : 'Unlock the Sovereign Console';
        Object.assign(title.style, { margin: '0 0 0.75rem', fontSize: '1.35rem' });

        const explanation = documentRef.createElement('p');
        explanation.textContent = stepUp
            ? (
                'This change to security policy needs the Sovereign’s host key: the '
                + 'KESTREL_API_KEY in this Kestrel project’s .env file. The key stays '
                + 'in this browser tab and is never placed in the URL.'
            )
            : (
                'Enter the KESTREL_API_KEY stored in this Kestrel project’s .env file. '
                + 'The key stays in this browser tab and is never placed in the URL.'
            );
        Object.assign(explanation.style, {
            margin: '0 0 1rem',
            color: '#cbd5e1',
            lineHeight: '1.5',
        });

        const form = documentRef.createElement('form');
        Object.assign(form.style, { display: 'grid', gap: '0.75rem' });

        const label = documentRef.createElement('label');
        label.setAttribute('for', 'kestrel-api-key-input');
        label.textContent = 'Sovereign API key';

        const input = documentRef.createElement('input');
        input.id = 'kestrel-api-key-input';
        input.name = 'kestrel_api_key';
        input.type = 'password';
        input.autocomplete = 'off';
        input.spellcheck = false;
        input.required = true;
        Object.assign(input.style, {
            width: '100%',
            boxSizing: 'border-box',
            padding: '0.7rem 0.8rem',
            border: '1px solid #475569',
            borderRadius: '0.5rem',
            color: '#f8fafc',
            background: '#0f172a',
        });

        const error = documentRef.createElement('p');
        error.setAttribute('role', 'alert');
        error.textContent = 'Enter a non-empty KESTREL_API_KEY.';
        error.hidden = true;
        Object.assign(error.style, { margin: '0', color: '#fca5a5' });

        const actions = documentRef.createElement('div');
        Object.assign(actions.style, {
            display: 'flex',
            alignItems: 'center',
            gap: '1rem',
            flexWrap: 'wrap',
        });

        const submit = documentRef.createElement('button');
        submit.type = 'submit';
        submit.textContent = stepUp ? 'Approve with host key' : 'Unlock';
        Object.assign(submit.style, {
            padding: '0.65rem 1rem',
            border: '0',
            borderRadius: '0.5rem',
            color: '#020617',
            background: '#67e8f9',
            cursor: 'pointer',
            fontWeight: '700',
        });

        let alternative;
        if (stepUp) {
            alternative = documentRef.createElement('button');
            alternative.type = 'button';
            alternative.textContent = 'Cancel';
            alternative.addEventListener('click', () => {
                overlay.remove();
                resolve(null);
            });
        } else {
            alternative = documentRef.createElement('a');
            alternative.href = '/auth/login';
            alternative.textContent = 'Sign in with OAuth instead';
        }
        Object.assign(alternative.style, { color: '#93c5fd' });

        actions.append(submit, alternative);
        form.append(label, input, error, actions);
        dialog.append(title, explanation, form);
        overlay.append(dialog);
        root.append(overlay);

        form.addEventListener('submit', (event) => {
            event.preventDefault();
            const value = typeof input.value === 'string' ? input.value : '';
            if (!value.trim()) {
                error.hidden = false;
                input.focus();
                return;
            }
            overlay.remove();
            resolve(value);
        });
        input.focus();
    });
}

export function createKestrelStandaloneAuthProvider({
    fetchFn,
    sessionStorage,
    location,
    history,
    logger,
    requestApiKey = requestApiKeyFromOperator,
} = {}) {
    const fetchImpl = getRequiredDependency('fetch', fetchFn);
    const sessionStore = getRequiredDependency('sessionStorage', sessionStorage);
    const locationRef = getRequiredDependency('location', location);
    const historyRef = history || null;
    const log = getRequiredDependency('console', logger);
    const requestApiKeyFn = typeof requestApiKey === 'function' ? requestApiKey : null;

    let apiKey = null;
    let oauthSession = false;
    let bootstrapDisabled = false;

    async function bootstrapApiKey() {
        try {
            const resp = await fetchImpl('/api/auth/key');
            if (resp.ok) {
                const data = await resp.json();
                apiKey = data.key;
                sessionStore.setItem('kestrel_api_key', apiKey);
                return 'ok';
            }
            if (resp.status === 401 || resp.status === 404 || resp.status === 403) {
                bootstrapDisabled = true;
                return 'disabled';
            }
            log.error('Failed to get API key:', resp.status);
            return 'error';
        } catch (error) {
            log.error('Failed to initialize authentication:', error);
            return 'error';
        }
    }

    async function acceptExplicitApiKey() {
        if (!requestApiKeyFn) return false;
        const entered = await requestApiKeyFn();
        if (typeof entered !== 'string' || !entered.trim()) return false;
        apiKey = entered;
        sessionStore.setItem('kestrel_api_key', apiKey);
        log.log('API key accepted from explicit operator entry');
        return true;
    }

    return {
        async ensureAuthenticated() {
            const params = new URLSearchParams(locationRef.search || '');
            const fragmentParams = new URLSearchParams(
                String(locationRef.hash || '').replace(/^#/, ''),
            );
            const fragmentKey = fragmentParams.get('key');
            const suppliedKey = fragmentKey || params.get('key');
            if (suppliedKey) {
                apiKey = suppliedKey;
                sessionStore.setItem('kestrel_api_key', apiKey);
                if (fragmentKey && typeof historyRef?.replaceState === 'function') {
                    // The fragment never crosses the HTTP boundary. Remove it
                    // after capture so the credential also leaves the visible
                    // address bar/browser-history entry immediately.
                    const cleanUrl = `${locationRef.pathname || '/'}${locationRef.search || ''}`;
                    historyRef.replaceState(historyRef.state ?? null, '', cleanUrl);
                }
                log.log('API key set from browser handoff');
                return;
            }

            apiKey = sessionStore.getItem('kestrel_api_key');
            if (apiKey) {
                log.log('Using cached API key from sessionStorage');
                return;
            }

            const status = await bootstrapApiKey();
            if (status === 'ok') {
                log.log('API key retrieved and cached');
                return;
            }
            if (status === 'disabled') {
                log.log('API key bootstrap unavailable — checking OAuth session');
            }

            try {
                const meResp = await fetchImpl('/auth/me');
                if (meResp.ok) {
                    const user = await meResp.json();
                    oauthSession = true;
                    log.log(`Authenticated via OAuth: ${user.email}`);
                    return;
                }
            } catch (error) {
                // OAuth session check failed; fall through to redirect/no-auth.
            }

            if (bootstrapDisabled && await acceptExplicitApiKey()) {
                return;
            }

            if (!apiKey && !oauthSession) {
                if (bootstrapDisabled) {
                    log.warn('Authentication required — redirecting to login');
                    locationRef.href = '/auth/login';
                } else {
                    log.warn('No authentication available');
                }
            }
        },

        applyAuth(headers) {
            if (apiKey) {
                return { ...headers, 'X-API-Key': apiKey };
            }
            return headers;
        },

        async onUnauthorized() {
            log.warn('Authentication failed - refreshing API key...');
            sessionStore.removeItem('kestrel_api_key');
            apiKey = null;

            const status = await bootstrapApiKey();
            if (status === 'ok') {
                log.log('API key refreshed - retrying request');
                return 'refreshed';
            }

            if (status === 'disabled' && await acceptExplicitApiKey()) {
                return 'refreshed';
            }

            if (oauthSession) {
                log.warn('OAuth session expired — redirecting to login');
                locationRef.href = '/auth/login';
                return 'redirected';
            }

            return 'failed';
        },

        getApiKey() {
            return apiKey;
        },

        // Ask the operator, once, for the host key a refused change needs.
        // The candidate is not kept: a wrong key must not replace the
        // credential the console already works with.
        async requestSovereignKey() {
            if (!requestApiKeyFn) return null;
            const entered = await requestApiKeyFn({ purpose: 'sovereign' });
            return typeof entered === 'string' && entered.trim() ? entered : null;
        },

        // Keep a host key the server has just accepted, as an entered key is
        // kept: in this tab's sessionStorage, and never in a log line.
        adoptApiKey(key) {
            apiKey = key;
            sessionStore.setItem('kestrel_api_key', apiKey);
            log.log('Host key accepted for a Sovereign-only change');
        },
    };
}

export function createBearerTokenAuthProvider({
    getToken,
    onUnauthenticated,
    headerName = 'Authorization',
    tokenPrefix = 'Bearer ',
} = {}) {
    if (typeof getToken !== 'function') {
        throw new Error('BearerTokenAuthProvider requires getToken()');
    }

    return {
        async ensureAuthenticated() {
            const token = await getToken();
            if (!token) {
                if (typeof onUnauthenticated === 'function') {
                    await onUnauthenticated();
                }
                throw new Error('Bearer token unavailable');
            }
        },

        async applyAuth(headers) {
            const token = await getToken();
            if (!token) return headers;
            return { ...headers, [headerName]: `${tokenPrefix}${token}` };
        },

        async onUnauthorized() {
            if (typeof onUnauthenticated === 'function') {
                await onUnauthenticated();
                return 'redirected';
            }
            return 'failed';
        },
    };
}

// Resolve a dot-path against the host-supplied capabilities map.  Returns
// ``true`` when the key is absent (default-on), ``false`` when explicitly
// disabled at any segment.  Boolean leaves win immediately; object leaves
// recurse on the next segment.  Exported for unit tests.
export function resolveCapability(capabilities, path) {
    if (!path) return true;
    const segments = String(path).split('.');
    let cursor = capabilities;
    for (const seg of segments) {
        if (cursor === null || cursor === undefined) return true;
        if (typeof cursor === 'boolean') return cursor;
        if (typeof cursor !== 'object') return true;
        if (!(seg in cursor)) return true;
        cursor = cursor[seg];
    }
    if (cursor === null || cursor === undefined) return true;
    if (typeof cursor === 'boolean') return cursor;
    // Object leaf with no matching path segment — feature is enabled overall;
    // its subkeys gate sub-sections.  Treat the parent as enabled.
    if (typeof cursor === 'object') {
        // If every sub-key is explicitly false, the parent is effectively off.
        const values = Object.values(cursor);
        if (values.length > 0 && values.every((v) => v === false)) return false;
        return true;
    }
    return true;
}

// #2041: merge the server-derived feature capability map over host overrides.
//
// The merge is ASYMMETRIC, because a disabled feature has no UI assets to gate
// into:
//   * Feature-backed keys (present in ``featureCaps``): the server's *disabled*
//     verdict is authoritative. A host override may only force a capability
//     OFF; a force-TRUE on a disabled feature is ignored (with a console
//     warning). Effective = ``serverEnabled && (hostOverride !== false)``.
//   * Core/static keys (only in host overrides): host override wins, exactly as
//     before. Keys absent from both stay default-on via ``resolveCapability``.
//
// Exported for unit tests.
export function mergeCapabilities(featureCaps, hostOverrides, logger = globalThis.console) {
    const features = (featureCaps && typeof featureCaps === 'object') ? featureCaps : {};
    const overrides = (hostOverrides && typeof hostOverrides === 'object') ? hostOverrides : {};
    const merged = {};

    for (const [key, enabled] of Object.entries(features)) {
        const override = overrides[key];
        if (enabled) {
            merged[key] = override === false ? false : true;
        } else {
            if (override === true) {
                logger?.warn?.(
                    `[capabilities] ignoring host override forcing disabled feature '${key}' on — `
                    + 'a disabled feature has no UI assets to gate into',
                );
            }
            merged[key] = false;
        }
    }

    // Core/static + nested host overrides flow through untouched. Feature-backed
    // keys were already resolved above and must not be re-overwritten here.
    for (const [key, val] of Object.entries(overrides)) {
        if (key in merged) continue;
        merged[key] = val;
    }

    return merged;
}

export function createApiClient({
    fetchFn = globalThis.fetch,
    sessionStorage = globalThis.sessionStorage,
    location = globalThis.location,
    history = globalThis.history,
    logger = globalThis.console,
    requestApiKey = requestApiKeyFromOperator,
    AbortControllerCtor = globalThis.AbortController,
    TextDecoderCtor = globalThis.TextDecoder,
    authProvider = null,
    capabilities = null,
    featureCapabilities = null,
} = {}) {
    const fetchImpl = getRequiredDependency('fetch', fetchFn);
    const sessionStore = getRequiredDependency('sessionStorage', sessionStorage);
    const locationRef = getRequiredDependency('location', location);
    const log = getRequiredDependency('console', logger);
    const AbortCtor = getRequiredDependency('AbortController', AbortControllerCtor);
    const DecoderCtor = getRequiredDependency('TextDecoder', TextDecoderCtor);
    const conversationHistoryListeners = new Set();
    let conversationHistorySequence = 0;

    const auth = authProvider || createKestrelStandaloneAuthProvider({
        fetchFn: fetchImpl,
        sessionStorage: sessionStore,
        location: locationRef,
        history,
        logger: log,
        requestApiKey,
    });

    // Capabilities (#879, #2041).  ``capabilities`` carries host overrides
    // (``null``/``{}`` = opted out of nothing); ``featureCapabilities`` is the
    // server-derived feature-backed map.  The effective ``capsMap`` is the
    // merge of the two (see ``mergeCapabilities``); missing keys still default
    // to ``true`` via the resolver.  ``capsMap`` is mutable so a runtime
    // enable/disable can re-derive it without a page reload — read it only via
    // ``hasCapability``/``getCapabilities``.
    const hostOverrides = capabilities && typeof capabilities === 'object' ? capabilities : {};
    let serverFeatureCaps =
        featureCapabilities && typeof featureCapabilities === 'object' ? featureCapabilities : {};
    let capsMap = mergeCapabilities(serverFeatureCaps, hostOverrides, log);

    function emitCapabilitiesChanged() {
        // #2041: notify the (interim) bus so the registry / navigation re-gates
        // without a reload. Dispatched on globalThis so DOM and non-DOM hosts
        // can both subscribe; a no-op where CustomEvent/dispatchEvent are absent.
        try {
            if (typeof CustomEvent === 'function' && typeof globalThis.dispatchEvent === 'function') {
                globalThis.dispatchEvent(
                    new CustomEvent('capabilities:changed', { detail: { capabilities: capsMap } }),
                );
            }
        } catch (_) {
            /* non-DOM environment — nothing subscribes */
        }
    }

    const state = {
        selectedHostAgent: null,
        // Per-agent stream bookkeeping. Keyed by host-agent name (null key
        // for standalone mode). Was a single slot, which clobbered Agent A's
        // controller when a second stream started on Agent B and made the
        // Stop button target the wrong stream.
        streamAbortControllers: new Map(),
        currentStreamRequestIds: new Map(),
        // Effective session_id reported by the most recent /stream or
        // /invoke for each agent: what the server filed the turn under. The
        // chat pane no longer reads it (#3654): it always sends an explicit
        // session, minting one when it holds none, so the server never picks
        // a session for it.
        effectiveSessionIds: new Map(),
        // Caller-scoped host lifecycle authority learned from the most recent
        // authenticated /api/agents response. These are reset before every
        // refresh, so a failed request or auth change fails closed instead of
        // retaining a prior sovereign session's controls.
        hostLifecycleAuthority: {
            classified: false,
            create: false,
            delete: false,
            authGeneration: null,
        },
        // Monotonic request generation for caller-scoped lifecycle discovery.
        // An older sovereign response must never overwrite a newer OAuth/JWT
        // response when /api/agents refreshes overlap across an auth change.
        hostLifecycleAuthorityGeneration: 0,
        // Changes whenever the credential material attached by the auth
        // provider changes. Lifecycle discovery records the generation used
        // for its actual HTTP dispatch, so a response from one principal can
        // never authorize controls after another principal takes over.
        authIdentity: null,
        authIdentityGeneration: 0,
        // Cached double-submit CSRF token for host-scoped state-changing
        // requests (#2293). Fetched lazily from GET /api/host/csrf (which also
        // sets the matching cookie) and reused for the page's lifetime. Only
        // cookie-authenticated callers attach it; API-key/bearer callers are
        // CSRF-exempt (a browser never auto-attaches those headers).
        csrfToken: null,
    };
    const hostAgentChangeListeners = new Set();

    function invalidateHostLifecycleAuthority() {
        state.hostLifecycleAuthority = {
            classified: false,
            create: false,
            delete: false,
            authGeneration: null,
        };
    }

    function headerEntries(headers) {
        // Fetch accepts every HeadersInit representation: Headers/Map-like
        // iterables, sequences of pairs, and plain records.  Normalizing
        // through Headers is the one browser-owned interpretation of all
        // three; calling `.entries()` on a sequence instead yields numeric
        // array indexes and mistakes the nested pair for a header value.
        return [...new Headers(headers || {}).entries()];
    }

    function isRequestSignature(value) {
        // ``Authorization: Signature …`` authenticates one request, not a
        // stable caller. Other schemes (especially Bearer) can determine the
        // server principal and must participate even when X-API-Key is also
        // present—the server falls through to Bearer when that key is stale.
        return /^\s*signature(?:\s|$)/i.test(String(value));
    }

    function credentialIdentity(signedHeaders) {
        const headers = new Map(
            headerEntries(signedHeaders).map(
                ([key, value]) => [key.toLowerCase(), String(value)],
            ),
        );
        const credentials = [];
        for (const name of ['authorization', 'proxy-authorization', 'x-api-key']) {
            const value = headers.get(name);
            if (value === undefined) continue;
            if (name !== 'x-api-key' && isRequestSignature(value)) continue;
            credentials.push([name, value]);
        }
        return JSON.stringify(credentials);
    }

    async function applyTrackedAuth(headers) {
        const unsignedHeaders = { ...(headers || {}) };
        const signedHeaders = await auth.applyAuth({ ...unsignedHeaders });
        let identity;
        if (typeof auth.getPrincipalIdentity === 'function') {
            // Embedded hosts that use per-request signatures can expose the
            // stable, host-owned principal identity explicitly.  This value is
            // only a cache partition: the server response remains the sole
            // source of lifecycle authority.
            const principal = await auth.getPrincipalIdentity();
            identity = `principal:${String(principal ?? '')}`;
        } else {
            // Ignore only an explicit request-signature authorization scheme.
            // Every credential header that can select the server caller stays
            // in the partition, including Bearer alongside a stale X-API-Key.
            identity = credentialIdentity(signedHeaders);
        }
        if (state.authIdentity !== null && state.authIdentity !== identity) {
            state.authIdentityGeneration += 1;
            invalidateHostLifecycleAuthority();
        }
        state.authIdentity = identity;
        return signedHeaders;
    }

    // Fetch (once) and cache the host CSRF token. Returns null on failure so a
    // caller degrades to sending no header (the server then 403s a genuinely
    // cookie-authed mutation, surfacing the misconfig rather than masking it).
    async function ensureCsrfToken() {
        if (state.csrfToken) return state.csrfToken;
        try {
            const data = await performRequest(buildHostUrl('/api/host/csrf'), { method: 'GET' });
            if (data && data.csrf_token) state.csrfToken = data.csrf_token;
        } catch (e) {
            log.warn?.(
                '[csrf] failed to fetch host CSRF token',
                e && e.message ? e.message : 'Request failed.',
            );
        }
        return state.csrfToken;
    }

    // Whether the active auth is a machine credential (API key / bearer). Such
    // callers are CSRF-exempt server-side, so we must NOT attach a CSRF header
    // (there may be no cookie to match, which would 403 a valid request).
    function isMachineAuthed() {
        return typeof auth.getApiKey === 'function' && !!auth.getApiKey();
    }

    async function recoverUnauthorized(response, signal = null) {
        // Parse the response before invoking mutable auth state. This retained
        // typed error is the safe fallback if refresh succeeds but rebuilding
        // credentials or starting the retry fails before a new HTTP response
        // can provide a stronger outcome.
        const unauthorizedError = await parseResponseError(response, {
            fallbackMessage: 'Authentication failed - please refresh the page',
            signal,
        });
        // The body read above is asynchronous. A user can cancel while it is
        // in progress even when the reader itself resolves normally; never
        // turn that cancellation into an auth refresh or typed 401.
        throwIfAborted(signal);
        // The principal that produced the cached lifecycle classification has
        // just been rejected. Fail closed before auth refresh mutates or clears
        // its credentials, even if recovery itself throws or redirects.
        state.authIdentityGeneration += 1;
        state.authIdentity = null;
        invalidateHostLifecycleAuthority();
        try {
            const recovery = await auth.onUnauthorized();
            // Cancellation can happen while a refresh/redirect callback is
            // pending. Do not rebuild credentials or begin a retry afterward.
            throwIfAborted(signal);
            return {
                recovery,
                unauthorizedError,
            };
        } catch (error) {
            // Preserve cancellation even when the auth provider reports it by
            // throwing, including custom abort reasons without AbortError.name.
            throwIfAborted(signal);
            if (isAbortError(error)) throw error;
            // A failing refresh/redirect callback must not erase the server's
            // actionable 401 status, body, and correlation reference.
            throw unauthorizedError;
        }
    }

    // Single-source the fetch + auth + 401-retry pipeline so both
    // request() and requestForAgent() share it. Without this factor
    // out, an explicit-agent call would either skip auth-refresh or
    // re-implement it (drift risk). The url passed in is FINAL — the
    // caller has already applied host-agent prefixing if needed.
    async function performRequest(
        url,
        options = {},
        retried = false,
        onAuthPrepared = null,
        readBody = (response) => response.json(),
    ) {
        let alreadyRetried = retried;
        let pendingUnauthorizedError = null;

        while (true) {
            let headers;
            try {
                headers = await buildHeaders(options.headers);
                if (typeof onAuthPrepared === 'function') {
                    onAuthPrepared(state.authIdentityGeneration, headers);
                }
            } catch (error) {
                throwIfAborted(options.signal);
                if (pendingUnauthorizedError && !isAbortError(error)) {
                    throw pendingUnauthorizedError;
                }
                throw error;
            }
            // A custom AbortController reason is not necessarily named
            // AbortError. Re-check the signal after asynchronous credential
            // setup so an aborted retry never reaches fetch or becomes a 401.
            throwIfAborted(options.signal);
            if (options.body instanceof FormData) {
                delete headers['Content-Type'];
            }

            let response;
            try {
                response = await fetchImpl(url, { ...options, headers });
            } catch (error) {
                throwIfAborted(options.signal);
                if (pendingUnauthorizedError && !isAbortError(error)) {
                    throw pendingUnauthorizedError;
                }
                throw error;
            }
            // A retry response is authoritative. Any ApiError parsed below
            // must propagate instead of being replaced by the original 401.
            pendingUnauthorizedError = null;

            if (response.status === 401 && !alreadyRetried) {
                const { recovery, unauthorizedError } = await recoverUnauthorized(
                    response,
                    options.signal,
                );
                if (recovery === 'redirected') return;
                if (recovery === 'refreshed') {
                    alreadyRetried = true;
                    pendingUnauthorizedError = unauthorizedError;
                    continue;
                }

                throw unauthorizedError;
            }

            if (!response.ok) {
                const failure = await parseResponseError(response, { signal: options.signal });
                if (
                    response.status === 403
                    && failure.code === SOVEREIGN_AUTHORITY_REQUIRED
                    && options.sovereignStepUp === true
                    && onAuthPrepared === null
                    && typeof auth.requestSovereignKey === 'function'
                ) {
                    return performSovereignStepUp(url, options, failure, readBody);
                }
                throw failure;
            }
            return readBody(response);
        }
    }

    // A security route refused a lasting change for want of the Sovereign's
    // own key (rv-security-routes-2, item 2). Only a change the operator just
    // made asks (`sovereignStepUp: true` at its call site): other routes send
    // the same code, and a background read must never open a key prompt.
    // Ask for it once and retry once
    // with it. Whatever the retry answers is final: a rejected key is never
    // asked for again, never recovered through the 401 path, and never kept.
    async function performSovereignStepUp(url, options, refusal, readBody) {
        const candidate = await auth.requestSovereignKey();
        throwIfAborted(options.signal);
        if (!candidate) throw refusal;
        const headers = { ...(await buildHeaders(options.headers)), 'X-API-Key': candidate };
        throwIfAborted(options.signal);
        if (options.body instanceof FormData) {
            delete headers['Content-Type'];
        }
        const retry = await fetchImpl(url, { ...options, headers });
        if (!retry.ok) {
            throw await parseResponseError(retry, { signal: options.signal });
        }
        if (typeof auth.adoptApiKey === 'function') {
            // The caller is now someone else: drop what was classified for
            // the previous credential.
            state.authIdentityGeneration += 1;
            state.authIdentity = null;
            invalidateHostLifecycleAuthority();
            auth.adoptApiKey(candidate);
        }
        return readBody(retry);
    }

    async function performHostLifecycleMutation(operation, endpoint, options) {
        return performRequest(
            buildHostUrl(endpoint),
            options,
            false,
            (preparedAuthGeneration) => {
                const authority = state.hostLifecycleAuthority;
                if (
                    authority.classified !== true
                    || authority[operation] !== true
                    || authority.authGeneration !== preparedAuthGeneration
                ) {
                    invalidateHostLifecycleAuthority();
                    throw new Error(
                        'Host lifecycle authority must be refreshed for the active caller.',
                    );
                }
            },
        );
    }

    const client = {
        async init() {
            await auth.ensureAuthenticated();
        },

        async request(endpoint, options = {}, retried = false) {
            const url = applyHostAgentPrefix(endpoint, state.selectedHostAgent);
            return performRequest(url, options, retried);
        },

        // Like request() but pins the host-agent prefix to the explicit
        // `agent` arg instead of state.selectedHostAgent. Used when a
        // caller must reach a specific agent's endpoint while the user
        // is currently viewing a different one — e.g. clicking the
        // sidebar Stop control on Agent A while the chat pane shows
        // Agent B. The caller must pass the canonical /api/agent/...
        // path; routing is applied here so we don't double-prefix.
        async requestForAgent(endpoint, options = {}, agent, retried = false) {
            const url = applyHostAgentPrefix(endpoint, agent);
            return performRequest(url, options, retried);
        },

        // Bind a document/working-copy lifetime to this exact credential and
        // agent. Only explicit API-key/Bearer credentials can currently bind a
        // working copy. Cookie sessions need a host-enforced owner precondition
        // before this transport can support them. Omit cookies even with an API
        // key, so a rejected credential cannot fall through to a different user.
        async bindAgentRequests(agent = state.selectedHostAgent) {
            const initialHeaders = await buildHeaders();
            const generation = state.authIdentityGeneration;
            const credential = credentialIdentity(initialHeaders);
            const explicit = (headers) => {
                const values = new Headers(headers);
                return !!values.get('x-api-key')?.trim() || /^Bearer\s+\S/i.test(values.get('authorization') || '');
            };
            if (!explicit(initialHeaders)) {
                const error = new Error('Artifact editing requires an explicit API key or bearer credential. Cookie sessions cannot bind drafts yet.');
                error.code = 'artifact_auth_unbound'; throw error;
            }
            const checkIdentity = (preparedGeneration, headers) => {
                if (preparedGeneration !== generation || !explicit(headers) || credentialIdentity(headers) !== credential) {
                    const error = new Error('Authentication changed. Reopen the artifact.');
                    error.code = 'artifact_auth_changed';
                    throw error;
                }
            };
            return Object.freeze({
                request: (endpoint, options = {}) => performRequest(
                    applyHostAgentPrefix(endpoint, agent), { ...options, credentials: 'omit' }, false, checkIdentity,
                ),
                readBytes: (endpoint, options = {}) => performRequest(
                    applyHostAgentPrefix(endpoint, agent), { ...options, credentials: 'omit' }, false, checkIdentity,
                    (response) => response.arrayBuffer(),
                ),
            });
        },

        // Request a host-ROOT endpoint (#2293). Unlike request(), the URL is
        // never host-agent-prefixed — it targets the host itself (host-feature
        // routes, host CSRF/UI-contributions). For state-changing methods on a
        // cookie-authenticated session it also attaches the double-submit CSRF
        // token the host enforces; API-key/bearer callers are exempt.
        async requestHost(endpoint, options = {}, retried = false) {
            const url = buildHostUrl(endpoint);
            const method = (options.method || 'GET').toUpperCase();
            if (STATE_CHANGING_METHODS.has(method) && !isMachineAuthed()) {
                const token = await ensureCsrfToken();
                if (token) {
                    options = {
                        ...options,
                        headers: { ...(options.headers || {}), [CSRF_HEADER_NAME]: token },
                    };
                }
            }
            return performRequest(url, options, retried);
        },

        health: () => client.request('/health'),
        getAgentInfo: () => client.request('/api/agent/info'),
        async getAgents() {
            const generation = ++state.hostLifecycleAuthorityGeneration;
            invalidateHostLifecycleAuthority();
            let responseAuthGeneration = null;
            const data = await performRequest(
                buildHostUrl('/api/agents'),
                {},
                false,
                (authGeneration) => {
                    responseAuthGeneration = authGeneration;
                },
            );
            if (
                generation === state.hostLifecycleAuthorityGeneration
                && responseAuthGeneration === state.authIdentityGeneration
            ) {
                state.hostLifecycleAuthority = {
                    classified: true,
                    create: data.can_create_agents === true,
                    delete: data.can_delete_agents === true,
                    authGeneration: responseAuthGeneration,
                };
            }
            return data;
        },
        canManageHostAgentLifecycle(operation) {
            const authority = state.hostLifecycleAuthority;
            return authority.classified === true && authority[operation] === true;
        },
        // Create a fresh top-level (parentless) agent (#2351) — the
        // multi-agent manager's ``POST /api/agents`` (see
        // endpoints/models.py::create_agent). Runs inception + load and returns
        // 409 on a duplicate name / 400 on a bad name; the standalone console's
        // Create Agent dialog surfaces those details inline. Host-level endpoint
        // — never host-agent-prefixed.
        createAgent: (name) => performHostLifecycleMutation('create', '/api/agents', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name }),
        }),
        // Native agent deletion (#2208) — the multi-agent manager's
        // ``DELETE /api/agents/{name}`` (see endpoints/models.py). Only meaningful
        // when the server runs in multi-agent mode; the danger-zone section gates
        // this on the ``multi_agent`` capability before ever calling it. Carries
        // the destructive opt-in header like every other destructive UI action
        // (#766) so the demo-isolation rail sees an intentional, user-initiated
        // delete. Host-level endpoint — never host-agent-prefixed.
        deleteAgent: (name) => performHostLifecycleMutation(
            'delete',
            `/api/agents/${encodeURIComponent(name)}`,
            {
                method: 'DELETE',
                headers: { 'X-Kestrel-Allow-Destructive': 'user-initiated-ui' },
            },
        ),
        getIdentity: () => client.request('/api/identity'),
        updateIdentity: (data) => client.request('/api/identity', {
            method: 'PATCH',
            body: JSON.stringify(data),
        }),
        uploadAvatar: (file) => {
            const formData = new FormData();
            formData.append('file', file);
            return client.request('/api/identity/avatar', {
                method: 'POST',
                body: formData,
            });
        },
        // #1662: upload a chat attachment (image or document). Returns a ref
        // {hash, mime, name, kind, size, url}; the bytes stay in the encrypted
        // store. Same multipart pattern as the avatar upload.
        uploadAttachment: (file) => {
            const formData = new FormData();
            formData.append('file', file);
            return client.request('/api/agent/attachments', {
                method: 'POST',
                body: formData,
            });
        },
        setAvatarFromUrl: (url) => client.request('/api/identity/avatar', {
            method: 'POST',
            body: JSON.stringify({ url }),
        }),
        generateAvatar: (description, numOutputs = 2) => client.request('/api/identity/avatar/generate', {
            method: 'POST',
            body: JSON.stringify({ description, num_outputs: numOutputs }),
        }),
        getConstitution: () => client.request('/api/constitution'),
        getPrivacyMode: () => client.request('/api/agent/privacy-mode'),
        // setPrivacyMode is destructive on live agents (#867 gates the
        // endpoint) — a flip into EPHEMERAL primes the leak-purge for the
        // next exit.  The UI carries the opt-in header so the rail sees an
        // intentional change; scripts must opt in explicitly.
        setPrivacyMode: (mode) => client.request('/api/agent/privacy-mode', {
            method: 'POST',
            headers: { 'X-Kestrel-Allow-Destructive': 'user-initiated-mode-change' },
            body: JSON.stringify({ mode }),
        }),
        // Apply a privacy-mode change that setPrivacyMode staged with
        // {requires_confirmation:true} — a data-destructive downgrade (e.g.
        // PUBLIC→EPHEMERAL) the server refuses to apply until the user confirms.
        // Carries the same destructive opt-in header.
        confirmPrivacyMode: () => client.request('/api/agent/privacy-mode/confirm', {
            method: 'POST',
            headers: { 'X-Kestrel-Allow-Destructive': 'user-initiated-mode-change' },
        }),
        // Discard a staged (requires_confirmation) privacy-mode change when the
        // user declines, so a later confirm can't apply what they cancelled.
        cancelPrivacyMode: () => client.request('/api/agent/privacy-mode/cancel', {
            method: 'POST',
        }),
        getSessions: (limit = 50) => client.request(`/api/sessions?limit=${limit}`),
        getMemories: (nodeType = null, limit = 100) => {
            let url = `/api/memories?limit=${limit}`;
            if (nodeType) url += `&node_type=${nodeType}`;
            return client.request(url);
        },
        deleteMemory: (nodeId) => client.request(`/api/memories/${encodeURIComponent(nodeId)}`, { method: 'DELETE' }),
        getMemoryDetail: (nodeId) => client.request(`/api/memories/${encodeURIComponent(nodeId)}`),
        getIdentityChain: () => client.request('/api/identity-chain'),
        getStorageStats: () => client.request('/api/storage/stats'),
        getSovereigntyExports: () => client.request('/api/sovereignty/exports'),
        // An unknown tier rejects before any request is made (#2876).
        exportSovereignty: async (tier, encrypt) => client.request('/api/sovereignty/export', {
            method: 'POST',
            body: JSON.stringify({ tier: normalizeSovereigntyExportTier(tier), encrypt }),
        }),
        importSovereignty: (cid) => client.request('/api/sovereignty/import', { method: 'POST', body: JSON.stringify({ cid }) }),
        getSovereigntyFiles: () => client.request('/api/sovereignty/files'),
        getSovereigntyFilePreview: (filename) => client.request(`/api/sovereignty/files/${encodeURIComponent(filename)}/preview`),
        // The download is a plain <a href>, not a request(): it must be routed
        // to the selected host agent the same way the listing and preview are,
        // or a multi-agent host answers 503 for an unrouted file (#3225).
        sovereigntyFileUrl: (filename) => applyHostAgentPrefix(`/api/sovereignty/files/${encodeURIComponent(filename)}`, state.selectedHostAgent),
        // `cursor` continues a previous page; the response's `next_cursor` is
        // the token for the one after it, and null at the end of the list
        // (#2960). Opaque — it encodes the server's ordering keys, which is not
        // a shape a caller may build or parse.
        getConversations: (decrypt = true, view = 'active', cursor = null) => client.request(
            `/api/conversations?decrypt=${decrypt}&view=${encodeURIComponent(view)}`
            + (cursor ? `&cursor=${encodeURIComponent(cursor)}` : ''),
        ),
        // Full-text search over conversation content + titles. Same endpoint
        // as the list — `q` flips it into search mode and each returned
        // session carries match_count / match_role / match_snippet.
        searchConversations: (query, view = 'active', decrypt = true) => client.request(
            `/api/conversations?decrypt=${decrypt}&view=${encodeURIComponent(view)}&q=${encodeURIComponent(query)}`,
        ),
        async getConversation(sessionId, decrypt = true) {
            const sequence = ++conversationHistorySequence;
            const agent = state.selectedHostAgent;
            const data = await client.requestForAgent(
                `/api/conversations/${encodeURIComponent(sessionId)}?decrypt=${decrypt}`, {}, agent,
            );
            if (sequence === conversationHistorySequence) {
                for (const listener of conversationHistoryListeners) {
                    listener(agent, sessionId, data?.messages || []);
                }
            }
            return data;
        },
        onConversationHistory(listener) {
            conversationHistoryListeners.add(listener);
            return () => conversationHistoryListeners.delete(listener);
        },
        // One stored message by id (#3655). Pinned to an explicit agent: the
        // chat console reads a live wake's full reply from the agent whose
        // notification stream announced it, which need not be the agent
        // selected when the read is made.
        getMessage: (messageId, agent = state.selectedHostAgent) => client.requestForAgent(
            `/api/conversations/messages/${encodeURIComponent(messageId)}`, {}, agent,
        ),
        renameConversation: (sessionId, name) => client.request(`/api/conversations/${encodeURIComponent(sessionId)}`, {
            method: 'PATCH',
            body: JSON.stringify({ name }),
        }),
        // Recent restart_status lifecycle events for repainting the bubble
        // trail on conversation reload (#1816). Scoped to the session so a
        // restart filed from one conversation never repaints in another.
        getRestartStatusEvents: (sessionId = '', limit = 200) => client.request(
            `/api/restart/status-events?session=${encodeURIComponent(sessionId)}&limit=${encodeURIComponent(limit)}`,
        ),
        newConversation: () => client.request('/api/conversations/new', { method: 'POST' }),
        // Soft-delete moves to Trash, recoverable (#763 / #765).  The
        // X-Kestrel-Allow-Destructive header satisfies the demo-isolation
        // rail (#766) which gates every destructive endpoint behind an
        // explicit opt-in so a stray script can't wipe a live agent.
        deleteMessage: (messageId) => client.request(`/api/conversations/messages/${encodeURIComponent(messageId)}`, {
            method: 'DELETE',
            headers: { 'X-Kestrel-Allow-Destructive': 'user-initiated-ui' },
        }),
        deleteConversation: (sessionId) => client.request(`/api/conversations/${encodeURIComponent(sessionId)}`, {
            method: 'DELETE',
            headers: { 'X-Kestrel-Allow-Destructive': 'user-initiated-ui' },
        }),
        // Trash sub-view surface — list trashed items, restore one out of
        // Trash, or hard-purge with an audit reason.  Purge is irreversible
        // and always carries the destructive header.
        listTrash: (limit = 200) => client.request(`/api/trash?limit=${encodeURIComponent(limit)}`),
        // Archive sub-view surface (#2149) — non-destructive; archive/unarchive
        // simply toggle a session between the active and archived lists. The
        // archived list itself is served by getConversations(view='archived'),
        // the single listing path shared with the active view.
        archiveConversation: (sessionId) => client.request(
            `/api/conversations/${encodeURIComponent(sessionId)}/archive`,
            { method: 'POST' },
        ),
        unarchiveConversation: (sessionId) => client.request(
            `/api/conversations/${encodeURIComponent(sessionId)}/unarchive`,
            { method: 'POST' },
        ),
        restoreConversation: (sessionId) => client.request(
            `/api/conversations/${encodeURIComponent(sessionId)}/restore`,
            { method: 'POST' },
        ),
        purgeConversation: (sessionId, reason = 'user-initiated') => client.request(
            `/api/conversations/${encodeURIComponent(sessionId)}/purge`,
            {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Kestrel-Allow-Destructive': 'user-initiated-purge',
                },
                body: JSON.stringify({ reason }),
            },
        ),
        restoreMessage: (messageId) => client.request(
            `/api/conversations/messages/${encodeURIComponent(messageId)}/restore`,
            { method: 'POST' },
        ),
        purgeMessage: (messageId, reason = 'user-initiated') => client.request(
            `/api/conversations/messages/${encodeURIComponent(messageId)}/purge`,
            {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Kestrel-Allow-Destructive': 'user-initiated-purge',
                },
                body: JSON.stringify({ reason }),
            },
        ),
        renameConversation: (sessionId, name) => client.request(
            `/api/conversations/${encodeURIComponent(sessionId)}`,
            {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name }),
            },
        ),
        // Database responses can contain tenant-private data. Pin both the
        // initial request and any auth-refresh retry to the agent selected at
        // dispatch time; client.request() can recapture the current selection
        // on retry and is therefore wrong for this surface.
        getDbTables: (agent = state.selectedHostAgent) =>
            client.requestForAgent('/api/db/tables', {}, agent),
        queryDbTable: (
            table,
            limit = 50,
            offset = 0,
            search = null,
            agent = state.selectedHostAgent,
        ) => {
            let url = `/api/db/tables/${encodeURIComponent(table)}`
                + `?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(offset)}`;
            if (search) url += `&search=${encodeURIComponent(search)}`;
            return client.requestForAgent(url, {}, agent);
        },
        getIpfsStatus: () => client.request('/api/ipfs/status'),
        // Host view of the daemon (identity, version, every pin): sovereign only (#3226).
        getIpfsNode: () => client.request('/api/ipfs/node'),
        getWallet: () => client.request('/api/wallet'),
        invoke: async (input, model = null, sessionId = null, provider = null) => {
            // Capture dispatchAgent BEFORE the await so the session_id
            // we record on the response is bound to the agent that
            // owned this dispatch — not whichever agent was selected
            // when the response landed.
            const dispatchAgent = state.selectedHostAgent;
            const result = await client.request('/api/agent/invoke', {
                method: 'POST',
                body: JSON.stringify({ input, model, session_id: sessionId, provider }),
            });
            if (result && typeof result === 'object' && result.session_id) {
                state.effectiveSessionIds.set(dispatchAgent, result.session_id);
            }
            return result;
        },
        // Explicit-agent invoke — mirrors stop(id, agent). sendMessage
        // dispatches a chat against a specific agent's pane; if the
        // user switches agents while sendMessage awaits this call, the
        // unprefixed `invoke()` would route to whichever agent is
        // currently selected and the response would land in the wrong
        // pane. invokeForAgent pins the URL to the captured dispatch
        // agent so the request always reaches the agent the chat was
        // sent to.
        invokeForAgent: async (
            input,
            model = null,
            sessionId = null,
            provider = null,
            agent,
            requestId = null,
        ) => {
            const clientRequestId = requestId === null ? null : String(requestId);
            const clientRequestIdLength = clientRequestId === null
                ? 0
                : Array.from(clientRequestId).length;
            if (clientRequestId !== null && (
                clientRequestIdLength < 1 || clientRequestIdLength > 256
            )) {
                throw new Error('invoke request id must be 1-256 characters');
            }
            const opts = {
                method: 'POST',
                body: JSON.stringify({
                    input,
                    model,
                    session_id: sessionId,
                    provider,
                    ...(clientRequestId !== null
                        ? { request_id: clientRequestId }
                        : {}),
                }),
            };
            const dispatchAgent = agent === undefined ? state.selectedHostAgent : agent;
            // Publish the exact turn before the first await so Stop cannot
            // widen a pending non-streaming invoke to agent scope.
            if (clientRequestId !== null) {
                state.currentStreamRequestIds.set(dispatchAgent, clientRequestId);
            }
            const result = agent !== undefined
                ? await client.requestForAgent('/api/agent/invoke', opts, agent)
                : await client.request('/api/agent/invoke', opts);
            if (result && typeof result === 'object' && result.session_id) {
                state.effectiveSessionIds.set(dispatchAgent, result.session_id);
            }
            return result;
        },
        // Two-arg overload: pass `agent` to target a specific agent's
        // /stop endpoint regardless of which agent is currently
        // selected. Without it, a sidebar "Stop Agent A" click while
        // viewing Agent B would route the stop to B's backend (because
        // request() pins to state.selectedHostAgent), aborting client-
        // side but never telling A's server to halt.
        stop: (requestId = null, agent, correlationId = null) => {
            const opts = {
                method: 'POST',
                body: JSON.stringify({
                    ...(requestId ? { request_id: requestId } : {}),
                    ...(correlationId ? { correlation_id: correlationId } : {}),
                }),
            };
            return agent !== undefined
                ? client.requestForAgent('/api/agent/stop', opts, agent)
                : client.request('/api/agent/stop', opts);
        },
        // Fleet cooperative Stop is a host control-plane operation. It must
        // never inherit the currently selected agent prefix and it never calls
        // the process lifecycle API; the host resolves the live targets and
        // returns one typed outcome for each of them (#3155).
        stopHost: (payload = {}) => client.requestHost('/api/host/stop', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload || {}),
        }),
        // Read-only, caller-scoped inventory for the component-owned Stop All
        // affordance. The server supplies both authority and the live host
        // count; browser-local stream state is not a fleet inventory.
        getHostStopStatus: () => client.requestHost('/api/host/stop/status', {
            cache: 'no-store',
        }),
        // Sovereign-only read of the open peer Stop circuits (#3170). Its own
        // door, not a rider on the Stop All status: an inventory failure must
        // not hide an open circuit, nor an unreadable breaker the inventory.
        getPeerStopCircuits: () => client.requestHost('/api/host/stop/circuit', {
            cache: 'no-store',
        }),
        // Sovereign-only reset of one agent's peer Stop circuit breaker
        // (#3170). Receipted server-side with the caller and reason; it never
        // stops, holds, or releases anything.
        resetPeerStopCircuit: (payload = {}) => client.requestHost('/api/host/stop/circuit/reset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload || {}),
        }),
        // Hold is durable STATE, so its door is separate from Stop's (#3164).
        // The three calls below never cancel work and never take the selected
        // agent prefix: the host owns the latch table and names every agent it
        // can latch, so a card can only ever hold an agent this host hosts.
        getHostHoldState: () => client.requestHost('/api/host/hold', {
            cache: 'no-store',
        }),
        setHostHold: (payload = {}) => client.requestHost('/api/host/hold', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload || {}),
        }),
        // The release carries the receipt id of the latch the caller SAW, so a
        // Resume cannot release a hold somebody else set in the meantime.
        releaseHostHold: (payload = {}) => client.requestHost('/api/host/hold/release', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload || {}),
        }),
        getModels: (options = {}) => {
            const params = new URLSearchParams();
            if (options.featuredOnly !== undefined) params.append('featured_only', options.featuredOnly);
            if (options.category) params.append('category', options.category);
            if (options.providers) params.append('providers', options.providers.join(','));
            if (options.useCache !== undefined) params.append('use_cache', options.useCache);
            const queryString = params.toString();
            return client.request(`/api/models${queryString ? `?${queryString}` : ''}`);
        },
        getStreamAbortController(agent) {
            // Default to the current host agent so existing single-agent
            // call sites keep working unchanged.
            const key = agent === undefined ? state.selectedHostAgent : agent;
            return state.streamAbortControllers.get(key) || null;
        },
        getCurrentStreamRequestId(agent) {
            const key = agent === undefined ? state.selectedHostAgent : agent;
            return state.currentStreamRequestIds.get(key) || null;
        },
        completeCurrentStreamRequestId(agent, requestId) {
            const key = agent === undefined ? state.selectedHostAgent : agent;
            if (
                requestId !== null
                && requestId !== undefined
                && state.currentStreamRequestIds.get(key) === String(requestId)
            ) {
                state.currentStreamRequestIds.delete(key);
                return true;
            }
            return false;
        },
        // Effective session_id surfaced by the server's most recent
        // /stream or /invoke for this agent. Returns null until the
        // first response has been received. sendMessage does not adopt
        // it (#3654); see ``effectiveSessionIds``.
        getEffectiveSessionId(agent) {
            const key = agent === undefined ? state.selectedHostAgent : agent;
            return state.effectiveSessionIds.get(key) || null;
        },
        async *streamInvoke(input, model = null, sessionId = null, provider = null, retried = false, agent, attachments = null, requestId = null) {
            // Pin the dispatch agent. The sixth `agent` parameter lets a
            // caller (sendMessage) capture state.selectedHostAgent at
            // its own dispatch boundary and pass it through, so the user
            // switching agents between sendMessage's capture and
            // streamInvoke's first await can't drift the URL to the
            // wrong backend. The 401 retry loop also retains this value
            // instead of recapturing state.selectedHostAgent — recapturing
            // after an auth refresh could route Agent A's retry to Agent B.
            const dispatchAgent = agent === undefined ? state.selectedHostAgent : agent;

            const clientRequestId = requestId === null ? null : String(requestId);
            const clientRequestIdLength = clientRequestId === null
                ? 0
                : Array.from(clientRequestId).length;
            if (clientRequestId !== null && (
                clientRequestIdLength < 1 || clientRequestIdLength > 256
            )) {
                throw new Error('stream request id must be 1-256 characters');
            }
            // Invocation IDs are logical Unicode values, while HTTP headers
            // carry the server's one-pass RFC 3986 wire representation. Keep
            // those identities separate so opaque IDs survive auth retries
            // and response-header comparison without double encoding.
            const wireRequestId = clientRequestId === null
                ? null
                : encodeURIComponent(clientRequestId).replace(
                    /[!'()*]/g,
                    (character) => `%${character.charCodeAt(0).toString(16).toUpperCase()}`,
                );

            // Chat allocates its cancellation address before opening the fetch.
            // Publish that address before the first await so an immediate Stop
            // cannot widen into an agent-scoped request while auth or response
            // headers are still pending.
            let activeRequestId = clientRequestId;
            if (activeRequestId !== null) {
                state.currentStreamRequestIds.set(dispatchAgent, activeRequestId);
            }

            // Build auth headers BEFORE installing the abort controller in
            // the per-agent map. If buildHeaders() throws (auth provider
            // failure, bearer-token unavailable, etc.) we must not leave a
            // stale controller behind for the next Stop click to fire on.
            const controller = new AbortCtor();
            const signal = controller.signal;
            state.streamAbortControllers.set(dispatchAgent, controller);

            try {
                let headers = await buildHeaders({
                    'Content-Type': 'application/json',
                    ...(wireRequestId !== null
                        ? { 'X-Request-ID': wireRequestId }
                        : {}),
                });
                const url = applyHostAgentPrefix('/api/agent/stream', dispatchAgent);
                const body = JSON.stringify({
                    input, model, session_id: sessionId, provider,
                    // #1662: attachment refs for this turn (uploaded
                    // separately via /api/agent/attachments). Omitted when
                    // there are none so non-attachment turns are unchanged.
                    ...(attachments && attachments.length ? { attachments } : {}),
                });
                let alreadyRetried = retried;
                let pendingUnauthorizedError = null;

                while (true) {
                    throwIfAborted(signal);

                    let response;
                    try {
                        response = await fetchImpl(url, {
                            method: 'POST',
                            headers,
                            body,
                            signal,
                        });
                    } catch (error) {
                        throwIfAborted(signal);
                        if (pendingUnauthorizedError && !isAbortError(error)) {
                            throw pendingUnauthorizedError;
                        }
                        throw error;
                    }
                    // Once the retry receives an HTTP response, that response
                    // supersedes the original 401 regardless of its status.
                    pendingUnauthorizedError = null;

                    if (response.status === 401 && !alreadyRetried) {
                        const { recovery, unauthorizedError } = await recoverUnauthorized(
                            response,
                            signal,
                        );
                        if (recovery === 'redirected') return;
                        if (recovery === 'refreshed') {
                            // Keep the original controller and dispatch target.
                            // A Stop during token refresh must abort this turn,
                            // not allow a recursive retry to resurrect it.
                            alreadyRetried = true;
                            try {
                                headers = await buildHeaders({
                                    'Content-Type': 'application/json',
                                    ...(wireRequestId !== null
                                        ? { 'X-Request-ID': wireRequestId }
                                        : {}),
                                });
                                // applyAuth may complete after Stop aborted the
                                // request with an arbitrary reason. Do not
                                // start the refreshed fetch in that state.
                                throwIfAborted(signal);
                            } catch (error) {
                                throwIfAborted(signal);
                                if (isAbortError(error)) throw error;
                                throw unauthorizedError;
                            }
                            pendingUnauthorizedError = unauthorizedError;
                            continue;
                        }

                        throw unauthorizedError;
                    }

                    if (!response.ok) {
                        throw await parseResponseError(response, { signal });
                    }
                    const responseRequestId = response.headers.get('X-Request-ID');
                    if (
                        clientRequestId !== null
                        && responseRequestId !== null
                        && responseRequestId !== wireRequestId
                    ) {
                        throw new Error('server changed the client-issued stream request id');
                    }
                    activeRequestId = clientRequestId || responseRequestId;
                    if (activeRequestId !== null) {
                        state.currentStreamRequestIds.set(
                            dispatchAgent,
                            activeRequestId,
                        );
                    }
                    // Record the server-resolved session_id from the response
                    // headers, before the body streams (see
                    // ``effectiveSessionIds``).
                    const headerSid = response.headers.get('X-Session-Id');
                    if (headerSid) {
                        state.effectiveSessionIds.set(dispatchAgent, headerSid);
                    }
                    const reader = response.body.getReader();
                    const decoder = new DecoderCtor();

                    try {
                        while (true) {
                            const { done, value } = await reader.read();
                            if (done) break;
                            yield decoder.decode(value, { stream: true });
                        }
                    } finally {
                        reader.releaseLock();
                    }
                    return;
                }
            } catch (error) {
                // Re-throw AbortError so sendMessage can distinguish a
                // user-initiated stop from a clean stream end. The old
                // silent return swallowed the signal — sendMessage then
                // toasted "agent finished responding" on a non-visible
                // agent the user had just stopped from the sidebar.
                if (error && error.name === 'AbortError') {
                    log.log('Stream aborted by user');
                }
                throw error;
            } finally {
                // Clear only this dispatch's slot — never the *current* agent's,
                // which may belong to a different in-flight stream.
                if (state.streamAbortControllers.get(dispatchAgent) === controller) {
                    state.streamAbortControllers.delete(dispatchAgent);
                }
                // The fetch/body can settle before the chat owner clears its
                // busy state. Retain the exact turn address until that same UI
                // owner finishes; Stop in this window must not widen to agent
                // scope. ``completeCurrentStreamRequestId`` performs the
                // owner-checked release.
            }
        },
        getApiKey() {
            return typeof auth.getApiKey === 'function' ? auth.getApiKey() : null;
        },
        // Sign an arbitrary headers object with whatever the active auth
        // provider attaches. Use this from any code that has to call fetch()
        // directly instead of going through client.request() — most commonly
        // anything that needs Content-Type control (FormData) or a non-JSON
        // protocol (EventSource preflight, etc.).
        async applyAuth(headers = {}) {
            return await applyTrackedAuth(headers);
        },
        parseResponseError,
        setHostAgent(agentName) {
            const previousAgent = state.selectedHostAgent;
            state.selectedHostAgent = agentName;
            if (previousAgent === agentName) return;
            for (const listener of [...hostAgentChangeListeners]) {
                try {
                    listener(agentName, previousAgent);
                } catch (error) {
                    log.error?.('[api] host-agent change listener failed', error);
                }
            }
        },
        getHostAgent() {
            return state.selectedHostAgent;
        },
        onHostAgentChange(listener) {
            if (typeof listener !== 'function') {
                throw new TypeError('onHostAgentChange requires a function');
            }
            hostAgentChangeListeners.add(listener);
            return () => hostAgentChangeListeners.delete(listener);
        },
        isMultiAgentMode() {
            return state.selectedHostAgent !== null;
        },
        buildAgentUrl(path) {
            return applyHostAgentPrefix(path, state.selectedHostAgent);
        },
        // Build a URL pinned to a SPECIFIC agent rather than the currently
        // selected one. Needed when a request must target the agent that owns
        // a notification stream (e.g. a QR image), not whatever pane is mounted
        // now — the selection can change before a late SSE event is handled.
        buildAgentUrlFor(path, agentName) {
            return applyHostAgentPrefix(path, agentName || state.selectedHostAgent);
        },
        getContextStatus: (sessionId = null, { full = false } = {}) => {
            const parts = [];
            if (sessionId) parts.push(`session_id=${encodeURIComponent(sessionId)}`);
            if (full) parts.push('full=true');
            const qs = parts.length ? `?${parts.join('&')}` : '';
            return client.request(`/api/agent/context-status${qs}`);
        },
        _getState() {
            return { ...state };
        },
        // #879: capability gating.  Hosts supply ``capabilities`` on
        // ``KESTREL_UI_CONFIG`` to opt out of panels that don't apply in
        // their embed.  Default is "everything on" so standalone Kestrel and
        // pre-#879 hosts behave exactly as before.  Pass dot-paths for
        // nested checks (e.g. ``hasCapability('keys.agent')``).
        hasCapability(path) {
            return resolveCapability(capsMap, path);
        },
        getCapabilities() {
            return capsMap;
        },
        // #2041: re-derive the capability set from a fresh server-side feature
        // map (host overrides are re-applied with the same precedence), then
        // emit ``capabilities:changed`` so the UI re-gates without a reload.
        applyServerCapabilities(featureCaps, { emit = true } = {}) {
            serverFeatureCaps = featureCaps && typeof featureCaps === 'object' ? featureCaps : {};
            capsMap = mergeCapabilities(serverFeatureCaps, hostOverrides, log);
            if (emit) emitCapabilitiesChanged();
            return capsMap;
        },
        // Fetch the current feature capability map from the server and apply it.
        // Used at boot when the page render did not inject ``featureCapabilities``
        // (e.g. multi-agent host mode) and after a runtime enable/disable.
        async refreshCapabilities({ expectedAgent = state.selectedHostAgent } = {}) {
            // Pin both the initial request and an auth retry to the agent that
            // owned this refresh. A rapid switch must never let a late response
            // replace the newly-selected agent's capability map.
            const requestAgent = expectedAgent;
            try {
                const data = requestAgent
                    ? await client.requestForAgent('/api/ui/capabilities', {}, requestAgent)
                    : await client.request('/api/ui/capabilities');
                if (state.selectedHostAgent !== requestAgent) return capsMap;
                if (data && data.capabilities) {
                    this.applyServerCapabilities(data.capabilities);
                }
            } catch (e) {
                log.warn?.(
                    '[capabilities] refresh failed; keeping current set',
                    e && e.message ? e.message : 'Request failed.',
                );
            }
            return capsMap;
        },
    };

    async function buildHeaders(extraHeaders = {}) {
        const headers = {
            'Content-Type': 'application/json',
            ...extraHeaders,
        };
        return await applyTrackedAuth(headers);
    }

    return client;
}
