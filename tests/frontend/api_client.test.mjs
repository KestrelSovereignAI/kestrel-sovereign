import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
    createApiClient,
    createBearerTokenAuthProvider,
    applyHostAgentPrefix,
    isHostLevelEndpoint,
    requestApiKeyFromOperator,
} from '../../kestrel_sovereign/static/js/api_client.mjs';

function createStorage(initial = {}) {
    const store = new Map(Object.entries(initial));
    return {
        getItem(key) {
            return store.has(key) ? store.get(key) : null;
        },
        setItem(key, value) {
            store.set(key, String(value));
        },
        removeItem(key) {
            store.delete(key);
        },
        dump() {
            return Object.fromEntries(store.entries());
        },
    };
}

function jsonResponse(status, body) {
    return {
        ok: status >= 200 && status < 300,
        status,
        statusText: body?.detail || `HTTP ${status}`,
        async json() {
            return body;
        },
    };
}

function streamResponse(chunks, headers = {}) {
    const encoded = chunks.map((chunk) => new TextEncoder().encode(chunk));
    return {
        ok: true,
        status: 200,
        headers: {
            get(name) {
                return headers[name] ?? headers[name.toLowerCase()] ?? null;
            },
        },
        body: {
            getReader() {
                let index = 0;
                return {
                    async read() {
                        if (index >= encoded.length) return { done: true };
                        return { done: false, value: encoded[index++] };
                    },
                    releaseLock() {},
                };
            },
        },
    };
}

function createLogger() {
    const entries = [];
    return {
        entries,
        log(...args) {
            entries.push(['log', ...args]);
        },
        warn(...args) {
            entries.push(['warn', ...args]);
        },
        error(...args) {
            entries.push(['error', ...args]);
        },
    };
}

function createFetchQueue(...responses) {
    const calls = [];
    const fetchFn = async (url, options = {}) => {
        calls.push({ url, options });
        const next = responses.shift();
        if (!next) {
            throw new Error(`Unexpected fetch to ${url}`);
        }
        return typeof next === 'function' ? next(url, options) : next;
    };
    fetchFn.calls = calls;
    return fetchFn;
}

function createMinimalDocument() {
    const elements = [];
    function createElement(tagName) {
        const listeners = {};
        const element = {
            tagName,
            listeners,
            children: [],
            style: {},
            hidden: false,
            value: '',
            removed: false,
            focused: false,
            append(...children) {
                this.children.push(...children);
            },
            setAttribute(name, value) {
                this[name] = String(value);
            },
            addEventListener(name, listener) {
                listeners[name] = listener;
            },
            remove() {
                this.removed = true;
            },
            focus() {
                this.focused = true;
            },
        };
        elements.push(element);
        return element;
    }
    const body = createElement('body');
    return {
        documentRef: { body, createElement },
        elements,
        body,
    };
}

function createClient({ fetchFn, sessionInitial = {}, authProvider = null } = {}) {
    const logger = createLogger();
    const location = { href: '/console', search: '' };
    const sessionStorage = createStorage(sessionInitial);
    const client = createApiClient({
        fetchFn,
        sessionStorage,
        location,
        logger,
        authProvider,
    });
    return { client, logger, location, sessionStorage };
}

test('init accepts a host key from the URL fragment without bootstrap disclosure', async () => {
    const fetchFn = createFetchQueue();
    const logger = createLogger();
    const location = {
        href: '/#key=host-secret',
        pathname: '/',
        search: '',
        hash: '#key=host-secret',
    };
    const history = {
        state: null,
        calls: [],
        replaceState(...args) {
            this.calls.push(args);
        },
    };
    const sessionStorage = createStorage();
    const client = createApiClient({
        fetchFn,
        sessionStorage,
        location,
        history,
        logger,
    });

    await client.init();

    assert.equal(client.getApiKey(), 'host-secret');
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'host-secret');
    assert.equal(fetchFn.calls.length, 0);
    assert.deepEqual(history.calls, [[null, '', '/']]);
});

test('default fleet key entry keeps the secret in a password control', async () => {
    const { documentRef, elements, body } = createMinimalDocument();
    const entered = requestApiKeyFromOperator({ documentRef });
    const input = elements.find((element) => element.tagName === 'input');
    const form = elements.find((element) => element.tagName === 'form');
    const overlay = body.children[0];

    assert.equal(input.type, 'password');
    assert.equal(input.autocomplete, 'off');
    assert.equal(input.focused, true);
    input.value = 'key-entered-in-password-control';
    let prevented = false;
    form.listeners.submit({ preventDefault() { prevented = true; } });

    assert.equal(await entered, 'key-entered-in-password-control');
    assert.equal(prevented, true);
    assert.equal(overlay.removed, true);
});

test('init caches bootstrap API key when bootstrap succeeds', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, { key: 'k-secret' }));
    const { client, sessionStorage, location } = createClient({ fetchFn });

    await client.init();

    assert.equal(client.getApiKey(), 'k-secret');
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'k-secret');
    assert.equal(location.href, '/console');
    assert.deepEqual(fetchFn.calls.map((call) => call.url), ['/api/auth/key']);
});

test('init accepts an explicitly entered fleet key when bootstrap and OAuth are absent', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(404, { detail: 'disabled' }),
        jsonResponse(401, { detail: 'unauthenticated' }),
    );
    const logger = createLogger();
    const location = { href: '/', pathname: '/', search: '', hash: '' };
    const sessionStorage = createStorage();
    const requested = [];
    const client = createApiClient({
        fetchFn,
        sessionStorage,
        location,
        logger,
        requestApiKey: async () => {
            requested.push('requested');
            return 'operator-entered-key';
        },
    });

    await client.init();

    assert.deepEqual(requested, ['requested']);
    assert.equal(client.getApiKey(), 'operator-entered-key');
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'operator-entered-key');
    assert.equal(location.href, '/');
    assert.deepEqual(fetchFn.calls.map((call) => call.url), [
        '/api/auth/key',
        '/auth/me',
    ]);
});

test('init redirects to login when bootstrap is unavailable and OAuth session is absent', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(404, { detail: 'disabled' }),
        jsonResponse(401, { detail: 'unauthenticated' }),
    );
    const { client, location } = createClient({ fetchFn });

    await client.init();

    assert.equal(location.href, '/auth/login');
    assert.deepEqual(fetchFn.calls.map((call) => call.url), ['/api/auth/key', '/auth/me']);
});

test('request hits canonical paths — no companion-prefix rewriting (#863)', async () => {
    // Pre-#863, setAgentId() pushed every call through /api/kestrel/companions/{id}/...
    // — a Frinz-shaped URL embedded into Kestrel UI under a "multi-agent mode"
    // misnomer (Kestrel's actual multi_agent uses /api/agents/{name}/..., a separate
    // feature preserved by setHostAgent). #863 removed setAgentId entirely;
    // hosts now route canonical /api/* paths themselves.
    const fetchFn = createFetchQueue(jsonResponse(200, { models: ['ok'] }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });

    await client.init();
    await client.request('/api/models');

    assert.deepEqual(fetchFn.calls.map((call) => call.url), ['/api/models']);
    assert.equal(client.setAgentId, undefined);
    assert.equal(client.isMultiAgentMode(), false);
});

test('host lifecycle controls follow caller-scoped discovery and fail closed on refresh error', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            mode: 'multi_agent',
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(403, { detail: 'forbidden' }),
    );
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });

    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);

    await client.getAgents();
    assert.equal(client.canManageHostAgentLifecycle('create'), true);
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);

    await assert.rejects(() => client.getAgents(), /forbidden/i);
    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('older lifecycle discovery cannot overwrite a newer principal classification', async () => {
    let resolveOlder;
    let resolveNewer;
    const older = new Promise((resolve) => { resolveOlder = resolve; });
    const newer = new Promise((resolve) => { resolveNewer = resolve; });
    let call = 0;
    const fetchFn = async () => (++call === 1 ? older : newer);
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });

    const olderRefresh = client.getAgents();
    const newerRefresh = client.getAgents();
    resolveNewer(jsonResponse(200, {
        agents: [],
        can_create_agents: false,
        can_delete_agents: false,
    }));
    await newerRefresh;
    assert.equal(client.canManageHostAgentLifecycle('create'), false);

    resolveOlder(jsonResponse(200, {
        agents: [],
        can_create_agents: true,
        can_delete_agents: true,
    }));
    await olderRefresh;
    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('host lifecycle authority is invalidated when mutable auth credentials change', async () => {
    let token = 'sovereign-machine-key';
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            const signed = new Headers(headers);
            signed.set('Authorization', `Bearer ${token}`);
            return signed;
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(200, { models: [] }),
    );
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);

    token = 'ordinary-user-jwt';
    await client.request('/api/models');

    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('lifecycle mutation aborts before fetch when credentials changed after discovery', async () => {
    let token = 'sovereign-machine-key';
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            return { ...headers, Authorization: `Bearer ${token}` };
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(jsonResponse(200, {
        agents: [],
        can_create_agents: true,
        can_delete_agents: true,
    }));
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    token = 'ordinary-user-jwt';

    await assert.rejects(
        () => client.createAgent('must-not-dispatch'),
        /authority must be refreshed/i,
    );
    assert.equal(fetchFn.calls.length, 1);
    assert.equal(client.canManageHostAgentLifecycle('create'), false);
});

test('bearer changes invalidate authority even beside a constant API-key header', async () => {
    let bearer = 'sovereign-machine-key';
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            return {
                ...headers,
                'X-API-Key': 'stale-or-proxy-key',
                Authorization: `Bearer ${bearer}`,
            };
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(200, { models: [] }),
    );
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);

    bearer = 'ordinary-user-jwt';
    await client.request('/api/models');

    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('sequence-form auth headers are normalized before lifecycle tracking', async () => {
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            return [
                ...Object.entries(headers),
                ['Authorization', 'Bearer sequence-token'],
            ];
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(jsonResponse(200, {
        agents: [],
        can_create_agents: true,
        can_delete_agents: true,
    }));
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();

    assert.equal(
        new Headers(fetchFn.calls[0].options.headers).get('Authorization'),
        'Bearer sequence-token',
    );
    assert.equal(client.canManageHostAgentLifecycle('create'), true);
});

test('volatile signing headers do not change a stable API-key principal', async () => {
    let nonce = 0;
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            nonce += 1;
            return {
                ...headers,
                'X-API-Key': 'stable-sovereign-key',
                Authorization: `Signature request-${nonce}`,
                'X-Request-Nonce': String(nonce),
            };
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(200, { models: [] }),
    );
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    await client.request('/api/models');

    assert.equal(client.canManageHostAgentLifecycle('create'), true);
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);
});

test('provider-supplied principal identity partitions rotating request credentials', async () => {
    let principal = 'sovereign';
    let token = 0;
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            token += 1;
            return { ...headers, Authorization: `Signature ${token}` };
        },
        getPrincipalIdentity() { return principal; },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(200, { models: [] }),
        jsonResponse(200, { models: [] }),
    );
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    await client.request('/api/models');
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);

    principal = 'ordinary-user';
    await client.request('/api/models');
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('a 401 invalidates cached host lifecycle authority before auth recovery', async () => {
    const authProvider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            return { ...headers, Authorization: 'Bearer expired-sovereign-key' };
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, {
            agents: [],
            can_create_agents: true,
            can_delete_agents: true,
        }),
        jsonResponse(401, { detail: 'expired' }),
    );
    const { client } = createClient({ fetchFn, authProvider });

    await client.getAgents();
    assert.equal(client.canManageHostAgentLifecycle('delete'), true);

    await assert.rejects(() => client.request('/api/models'), /expired/i);
    assert.equal(client.canManageHostAgentLifecycle('create'), false);
    assert.equal(client.canManageHostAgentLifecycle('delete'), false);
});

test('renameConversation patches the conversation display name', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, {
        success: true,
        session_id: 'sess/abc',
        name: 'Renamed Thread',
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });

    await client.init();
    const result = await client.renameConversation('sess/abc', 'Renamed Thread');

    assert.equal(result.name, 'Renamed Thread');
    assert.equal(fetchFn.calls[0].url, '/api/conversations/sess%2Fabc');
    assert.equal(fetchFn.calls[0].options.method, 'PATCH');
    assert.equal(fetchFn.calls[0].options.body, JSON.stringify({ name: 'Renamed Thread' }));
});

test('setPrivacyMode surfaces a staged requires_confirmation response (not applied)', async () => {
    // A data-destructive downgrade is staged, not applied: the server returns
    // 200 with {success:false, requires_confirmation:true, mode:'public'}. The
    // client must receive that body (so callers can branch on it) — #2083.
    const fetchFn = createFetchQueue(jsonResponse(200, {
        success: false,
        requires_confirmation: true,
        pending_mode: 'ephemeral',
        mode: 'public',
        message: 'Switching to EPHEMERAL deletes existing data.',
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });
    await client.init();
    const result = await client.setPrivacyMode('ephemeral');
    assert.equal(result.requires_confirmation, true);
    assert.equal(result.mode, 'public');  // still public — not applied
    assert.equal(fetchFn.calls[0].url, '/api/agent/privacy-mode');
    assert.equal(fetchFn.calls[0].options.method, 'POST');
    assert.equal(
        fetchFn.calls[0].options.headers['X-Kestrel-Allow-Destructive'],
        'user-initiated-mode-change',
    );
});

test('confirmPrivacyMode POSTs the confirm endpoint with the destructive opt-in header', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, {
        success: true, applied: true, mode: 'ephemeral',
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });
    await client.init();
    const result = await client.confirmPrivacyMode();
    assert.equal(result.applied, true);
    assert.equal(fetchFn.calls[0].url, '/api/agent/privacy-mode/confirm');
    assert.equal(fetchFn.calls[0].options.method, 'POST');
    assert.equal(
        fetchFn.calls[0].options.headers['X-Kestrel-Allow-Destructive'],
        'user-initiated-mode-change',
    );
});

test('request with API key refreshes bootstrap key once and retries the original request', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(401, { detail: 'expired key' }),
        jsonResponse(200, { key: 'fresh-key' }),
        jsonResponse(200, { models: ['ok'] }),
    );
    const { client, sessionStorage } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'stale-key' },
    });

    await client.init();
    const result = await client.request('/api/models');

    assert.deepEqual(result, { models: ['ok'] });
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'fresh-key');
    assert.deepEqual(fetchFn.calls.map((call) => call.url), [
        '/api/models',
        '/api/auth/key',
        '/api/models',
    ]);
    assert.equal(fetchFn.calls[2].options.headers['X-API-Key'], 'fresh-key');
});

test('streamInvoke posts canonical /agent/stream (#863)', async () => {
    const fetchFn = createFetchQueue(
        streamResponse(['hi'], { 'X-Request-ID': 'stream-1' }),
    );
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-secret' },
    });

    await client.init();

    const chunks = [];
    for await (const chunk of client.streamInvoke('hello')) {
        chunks.push(chunk);
    }

    assert.deepEqual(chunks, ['hi']);
    assert.deepEqual(fetchFn.calls.map((call) => call.url), ['/api/agent/stream']);
});

test('streamInvoke with API key refreshes bootstrap key once and retries the stream', async () => {
    const logicalRequestId = 'retry-☃';
    const wireRequestId = 'retry-%E2%98%83';
    const fetchFn = createFetchQueue(
        jsonResponse(401, { detail: 'expired stream key' }),
        jsonResponse(200, { key: 'fresh-key' }),
        streamResponse(['hel', 'lo'], { 'X-Request-ID': wireRequestId }),
    );
    const { client, sessionStorage } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'stale-key' },
    });

    await client.init();

    const chunks = [];
    for await (const chunk of client.streamInvoke(
        'hello', null, null, null, false, undefined, null, logicalRequestId,
    )) {
        chunks.push(chunk);
    }

    assert.deepEqual(chunks, ['hel', 'lo']);
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'fresh-key');
    assert.deepEqual(fetchFn.calls.map((call) => call.url), [
        '/api/agent/stream',
        '/api/auth/key',
        '/api/agent/stream',
    ]);
    assert.equal(fetchFn.calls[0].options.headers['X-API-Key'], 'stale-key');
    assert.equal(fetchFn.calls[2].options.headers['X-API-Key'], 'fresh-key');
    assert.equal(fetchFn.calls[0].options.headers['X-Request-ID'], wireRequestId);
    assert.equal(fetchFn.calls[2].options.headers['X-Request-ID'], wireRequestId);
});

test('applyHostAgentPrefix preserves host-level routes and prefixes per-agent routes in multi_agent mode', () => {
    assert.equal(applyHostAgentPrefix('/api/auth/key', 'host-a'), '/api/auth/key');
    assert.equal(
        applyHostAgentPrefix('/api/models?featured_only=true', 'host-a'),
        '/api/agents/host-a/api/models?featured_only=true',
    );
    assert.equal(applyHostAgentPrefix('/api/agent/invoke', null), '/api/agent/invoke');
});

test('isHostLevelEndpoint identifies fleet-wide routes that must not be wrapped', () => {
    assert.equal(isHostLevelEndpoint('/api/agents'), true);
    assert.equal(isHostLevelEndpoint('/api/agents?owner=me'), true);
    assert.equal(isHostLevelEndpoint('/api/agents/claw/start'), true);
    assert.equal(isHostLevelEndpoint('/api/auth/key'), true);
    assert.equal(isHostLevelEndpoint('/health'), true);
    assert.equal(isHostLevelEndpoint('/api/identity'), false);
    assert.equal(isHostLevelEndpoint('/api/agent/invoke'), false);
});

test('isHostLevelEndpoint treats host-scoped surfaces as host-root, never agent-prefixed (#2293)', () => {
    assert.equal(isHostLevelEndpoint('/api/host/csrf'), true);
    assert.equal(isHostLevelEndpoint('/api/host/ui/contributions'), true);
    assert.equal(isHostLevelEndpoint('/host/features/fleet/static/panel.js'), true);
    // Guard against false positives: an agent whose name starts with "host"
    // must still be per-agent-prefixed.
    assert.equal(isHostLevelEndpoint('/api/hostess/thing'), false);
    assert.equal(isHostLevelEndpoint('/hosting/x'), false);
});

test('applyHostAgentPrefix leaves host-root paths untouched even with a selected agent (#2293)', () => {
    assert.equal(applyHostAgentPrefix('/api/host/csrf', 'host-a'), '/api/host/csrf');
    assert.equal(
        applyHostAgentPrefix('/host/features/fleet/static/panel.js', 'host-a'),
        '/host/features/fleet/static/panel.js',
    );
});

// A cookie-authenticated caller (no API key) hits a host-feature state-changing
// route. requestHost must fetch the CSRF token once and echo it in the
// X-CSRF-Token header; the host root is never agent-prefixed.
test('requestHost attaches the double-submit CSRF token on cookie-authed mutations (#2293)', async () => {
    const cookieAuth = {
        async ensureAuthenticated() {},
        applyAuth(headers) { return headers; },
        async onUnauthorized() { return 'failed'; },
        getApiKey() { return null; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, { csrf_token: 'tok-123' }),   // GET /api/host/csrf
        jsonResponse(200, { ok: true }),                // the POST
    );
    const { client } = createClient({ fetchFn, authProvider: cookieAuth });
    client.setHostAgent('host-a');   // selected agent must NOT leak into host paths

    const result = await client.requestHost('/api/demo-host/do', { method: 'POST' });
    assert.deepEqual(result, { ok: true });

    assert.equal(fetchFn.calls[0].url, '/api/host/csrf');
    assert.equal(fetchFn.calls[1].url, '/api/demo-host/do');
    assert.equal(fetchFn.calls[1].options.headers['X-CSRF-Token'], 'tok-123');
    assert.equal(fetchFn.calls[1].options.method, 'POST');
});

test('requestHost caches the CSRF token across mutations (single /api/host/csrf fetch) (#2293)', async () => {
    const cookieAuth = {
        async ensureAuthenticated() {},
        applyAuth(headers) { return headers; },
        async onUnauthorized() { return 'failed'; },
        getApiKey() { return null; },
    };
    const fetchFn = createFetchQueue(
        jsonResponse(200, { csrf_token: 'tok-abc' }),
        jsonResponse(200, { ok: 1 }),
        jsonResponse(200, { ok: 2 }),
    );
    const { client } = createClient({ fetchFn, authProvider: cookieAuth });

    await client.requestHost('/api/demo-host/a', { method: 'POST' });
    await client.requestHost('/api/demo-host/b', { method: 'DELETE' });

    const csrfFetches = fetchFn.calls.filter((c) => c.url === '/api/host/csrf');
    assert.equal(csrfFetches.length, 1, 'the CSRF token must be fetched once and reused');
    assert.equal(fetchFn.calls[2].options.headers['X-CSRF-Token'], 'tok-abc');
});

test('requestHost does NOT attach a CSRF token for API-key/machine callers (#2293)', async () => {
    // Machine callers are CSRF-exempt server-side; the client must not fetch or
    // attach a token (there may be no matching cookie, which would 403).
    const fetchFn = createFetchQueue(jsonResponse(200, { ok: true }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k-machine' },
    });
    await client.init();

    const result = await client.requestHost('/api/demo-host/do', { method: 'POST' });
    assert.deepEqual(result, { ok: true });
    // Only the POST — no /api/host/csrf fetch.
    assert.equal(fetchFn.calls.length, 1);
    assert.equal(fetchFn.calls[0].url, '/api/demo-host/do');
    assert.equal(fetchFn.calls[0].options.headers['X-CSRF-Token'], undefined);
    assert.equal(fetchFn.calls[0].options.headers['X-API-Key'], 'k-machine');
});

test('requestHost sends no CSRF token on safe (GET) host requests (#2293)', async () => {
    const cookieAuth = {
        async ensureAuthenticated() {},
        applyAuth(headers) { return headers; },
        async onUnauthorized() { return 'failed'; },
        getApiKey() { return null; },
    };
    const fetchFn = createFetchQueue(jsonResponse(200, { contributions: [] }));
    const { client } = createClient({ fetchFn, authProvider: cookieAuth });

    await client.requestHost('/api/host/ui/contributions');
    assert.equal(fetchFn.calls.length, 1, 'a safe GET must not trigger a CSRF token fetch');
    assert.equal(fetchFn.calls[0].url, '/api/host/ui/contributions');
    assert.equal(fetchFn.calls[0].options.headers['X-CSRF-Token'], undefined);
});

test('stopHost is wired to the host-root cooperative Stop door', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, {
        stop_outcomes: [{ agent_id: 'did:agent:emma', disposition: 'stopped' }],
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'machine-key' },
    });
    await client.init();

    const result = await client.stopHost({ reason: 'operator andon cord' });

    assert.equal(fetchFn.calls.length, 1);
    assert.equal(fetchFn.calls[0].url, '/api/host/stop', 'never agent-prefixed');
    assert.equal(fetchFn.calls[0].options.method, 'POST');
    assert.deepEqual(
        JSON.parse(fetchFn.calls[0].options.body),
        { reason: 'operator andon cord' },
    );
    assert.equal(result.stop_outcomes[0].disposition, 'stopped');
});

test('getHostStopStatus reads caller-scoped host authority and live inventory', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, {
        can_stop: true,
        in_flight_count: 2,
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'machine-key' },
    });
    await client.init();

    const result = await client.getHostStopStatus();

    assert.equal(fetchFn.calls.length, 1);
    assert.equal(fetchFn.calls[0].url, '/api/host/stop/status');
    assert.equal(fetchFn.calls[0].options.method, undefined);
    assert.equal(fetchFn.calls[0].options.cache, 'no-store');
    assert.equal(result.can_stop, true);
    assert.equal(result.in_flight_count, 2);
});

test('getPeerStopCircuits reads the circuit door, never the Stop All status', async () => {
    const fetchFn = createFetchQueue(jsonResponse(200, {
        threshold: 8,
        window_seconds: 900,
        open: [],
    }));
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'machine-key' },
    });
    await client.init();
    client.setHostAgent('claw');

    const result = await client.getPeerStopCircuits();

    assert.equal(fetchFn.calls.length, 1);
    assert.equal(fetchFn.calls[0].url, '/api/host/stop/circuit');
    assert.equal(fetchFn.calls[0].options.method, undefined);
    assert.equal(fetchFn.calls[0].options.cache, 'no-store');
    assert.deepEqual(result.open, []);
});

test('buildAgentUrl maps notification SSE paths through selected host agents', () => {
    const { client } = createClient({ fetchFn: createFetchQueue() });

    client.setHostAgent('claw');

    assert.equal(
        client.buildAgentUrl('/api/agent/notifications/sse'),
        '/api/agents/claw/api/agent/notifications/sse',
    );
});

test('applyAuth signs arbitrary header objects via the active provider (#863 direct-fetch seam)', async () => {
    // Code that has to call fetch() directly (FormData uploads, model selector
    // commits, voice realtime mint) uses applyAuth() to honor whichever auth
    // provider is active. Standalone provider with API key:
    const standalone = createClient({
        fetchFn: createFetchQueue(),
        sessionInitial: { kestrel_api_key: 'k-test' },
    });
    await standalone.client.init();
    const standaloneHeaders = await standalone.client.applyAuth({ 'X-Custom': '1' });
    assert.equal(standaloneHeaders['X-API-Key'], 'k-test');
    assert.equal(standaloneHeaders['X-Custom'], '1');

    // BearerToken provider:
    const bearer = createClient({
        fetchFn: createFetchQueue(),
        authProvider: createBearerTokenAuthProvider({ getToken: () => 'jwt-99' }),
    });
    const bearerHeaders = await bearer.client.applyAuth({ 'Content-Type': 'application/json' });
    assert.equal(bearerHeaders.Authorization, 'Bearer jwt-99');
    assert.equal(bearerHeaders['Content-Type'], 'application/json');
    assert.equal(bearerHeaders['X-API-Key'], undefined);
});

test('BearerTokenAuthProvider attaches Authorization header and skips bootstrap fetches (#863 embed contract)', async () => {
    // Embedded-host path: the host already authenticated the user and
    // injects a JWT via getToken(). Kestrel UI must not call /api/auth/key
    // or /auth/me — both would 404 in a host that doesn't expose them.
    const fetchFn = createFetchQueue(jsonResponse(200, { models: ['ok'] }));
    let tokenCalls = 0;
    const provider = createBearerTokenAuthProvider({
        getToken: () => {
            tokenCalls += 1;
            return 'jwt-from-host';
        },
    });
    const { client } = createClient({ fetchFn, authProvider: provider });

    await client.init();
    const result = await client.request('/api/models');

    assert.deepEqual(result, { models: ['ok'] });
    assert.deepEqual(fetchFn.calls.map((call) => call.url), ['/api/models']);
    assert.equal(fetchFn.calls[0].options.headers.Authorization, 'Bearer jwt-from-host');
    assert.ok(tokenCalls >= 1);
});

test('BearerTokenAuthProvider invokes onUnauthenticated when no token is available', async () => {
    let unauthCount = 0;
    const provider = createBearerTokenAuthProvider({
        getToken: () => null,
        onUnauthenticated: () => {
            unauthCount += 1;
        },
    });
    const { client } = createClient({ fetchFn: createFetchQueue(), authProvider: provider });

    await assert.rejects(() => client.init(), /Bearer token unavailable/);
    assert.equal(unauthCount, 1);
});

test('BearerTokenAuthProvider 401 path delegates to onUnauthenticated and stops the request', async () => {
    let redirected = false;
    const provider = createBearerTokenAuthProvider({
        getToken: () => 'expired-jwt',
        onUnauthenticated: () => {
            redirected = true;
        },
    });
    const fetchFn = createFetchQueue(jsonResponse(401, { detail: 'expired' }));
    const { client } = createClient({ fetchFn, authProvider: provider });

    await client.init();
    const result = await client.request('/api/models');

    assert.equal(result, undefined);
    assert.equal(redirected, true);
});

// ----------------------------------------------------------------------------
// Per-agent stream bookkeeping (PR #874 regression)
//
// Pre-#874 the abort controller and request id were single global slots.
// Starting a stream on Agent B while Agent A was still streaming clobbered
// A's controller, so the Stop button targeted the most recent stream
// regardless of which pane the user was viewing.
// ----------------------------------------------------------------------------

// Streamed-response stub that exposes a "finish" hook so the test can hold
// two streams open at once and inspect the API client's per-agent state in
// the middle.
function pendingStreamResponse(headers = {}) {
    let finish;
    const finished = new Promise((resolve) => { finish = resolve; });
    let yielded = false;
    return {
        finish,
        response: {
            ok: true,
            status: 200,
            headers: {
                get(name) {
                    return headers[name] ?? headers[name.toLowerCase()] ?? null;
                },
            },
            body: {
                getReader() {
                    return {
                        async read() {
                            if (!yielded) {
                                yielded = true;
                                return { done: false, value: new TextEncoder().encode('chunk') };
                            }
                            await finished;
                            return { done: true };
                        },
                        releaseLock() {},
                    };
                },
            },
        },
    };
}

test('streamInvoke stores abort controller + request id keyed by the dispatching host agent (PR #874)', async () => {
    const a = pendingStreamResponse({ 'X-Request-ID': 'req-A' });
    const b = pendingStreamResponse({ 'X-Request-ID': 'req-B' });
    const fetchFn = createFetchQueue(a.response, b.response);
    const { client } = createClient({
        fetchFn,
        sessionInitial: { kestrel_api_key: 'k' },
    });
    await client.init();

    // Start stream on agent A and pull the first chunk so the X-Request-ID
    // header is processed and stored. The generator suspends inside the
    // reader awaiting more data — we hold the stream open from here on.
    client.setHostAgent('agent-A');
    const aIter = client.streamInvoke('hello-A');
    await aIter.next();

    // Switch to agent B and start a second stream there, also pulling its
    // first chunk so its bookkeeping is materialized.
    client.setHostAgent('agent-B');
    const bIter = client.streamInvoke('hello-B');
    await bIter.next();

    // Each agent's controller is stored under its own key — neither
    // overwrote the other. (Pre-fix, A's slot was clobbered by B.)
    const ctlA = client.getStreamAbortController('agent-A');
    const ctlB = client.getStreamAbortController('agent-B');
    assert.ok(ctlA, 'agent-A abort controller present');
    assert.ok(ctlB, 'agent-B abort controller present');
    assert.notEqual(ctlA, ctlB);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), 'req-A');
    assert.equal(client.getCurrentStreamRequestId('agent-B'), 'req-B');

    // No-arg form defaults to the currently selected host agent — the
    // contract chat.js relies on for its Stop button.
    assert.equal(client.getStreamAbortController(), ctlB);
    assert.equal(client.getCurrentStreamRequestId(), 'req-B');

    // Switching back to A surfaces A's controller via the no-arg form.
    client.setHostAgent('agent-A');
    assert.equal(client.getStreamAbortController(), ctlA);
    assert.equal(client.getCurrentStreamRequestId(), 'req-A');

    // Aborting agent-A must NOT touch agent-B's controller.
    assert.equal(ctlA.signal.aborted, false);
    assert.equal(ctlB.signal.aborted, false);
    ctlA.abort();
    assert.equal(ctlA.signal.aborted, true);
    assert.equal(ctlB.signal.aborted, false);

    // Drain both generators so the test exits cleanly.
    a.finish();
    b.finish();
    for await (const _ of aIter) { /* drain */ }
    for await (const _ of bIter) { /* drain */ }

    // Once a stream finishes, its controller slot is cleared. The exact turn
    // address remains until the chat owner clears busy state, so a late Stop
    // in that handoff window cannot widen to agent scope.
    assert.equal(client.getStreamAbortController('agent-A'), null);
    assert.equal(client.getStreamAbortController('agent-B'), null);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), 'req-A');
    assert.equal(client.getCurrentStreamRequestId('agent-B'), 'req-B');
    assert.equal(client.completeCurrentStreamRequestId('agent-A', 'req-A'), true);
    assert.equal(client.completeCurrentStreamRequestId('agent-B', 'req-B'), true);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), null);
    assert.equal(client.getCurrentStreamRequestId('agent-B'), null);
});

test('streamInvoke does not leak an abort controller when auth header build rejects (PR #874 review-2)', async () => {
    // Pre-this-fix the controller was inserted into the per-agent map
    // BEFORE awaiting buildHeaders(). If applyAuth() rejected (expired
    // bearer, etc.) the try/finally never ran and a stale controller was
    // left under the dispatch agent's key. The next Stop click would
    // resolve that stale controller and call .abort() on it — confusing
    // at best, dangerous if the same controller object got reused.
    const provider = {
        async ensureAuthenticated() {},
        async applyAuth() {
            throw new Error('bearer token unavailable');
        },
        async onUnauthorized() { return 'failed'; },
    };
    const fetchFn = createFetchQueue();
    const { client } = createClient({ fetchFn, authProvider: provider });

    client.setHostAgent('agent-A');
    const iter = client.streamInvoke('hello');
    await assert.rejects(() => iter.next(), /bearer token unavailable/);

    // Map must be empty for agent-A — no leaked controller.
    assert.equal(client.getStreamAbortController('agent-A'), null);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), null);
    // And no fetch should have been issued — auth failed before URL build.
    assert.equal(fetchFn.calls.length, 0);
});

test('streamInvoke publishes and sends a client request id before response headers', async () => {
    let releaseAuth;
    const authReady = new Promise((resolve) => { releaseAuth = resolve; });
    const provider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            await authReady;
            return headers;
        },
        async onUnauthorized() { return 'failed'; },
    };
    const stream = pendingStreamResponse({ 'X-Request-ID': 'client-turn-id' });
    const fetchFn = createFetchQueue(stream.response);
    const { client } = createClient({ fetchFn, authProvider: provider });
    client.setHostAgent('agent-A');

    const iter = client.streamInvoke(
        'hello', null, null, null, false, 'agent-A', null, 'client-turn-id',
    );
    const firstChunk = iter.next();
    await Promise.resolve();

    assert.equal(
        client.getCurrentStreamRequestId('agent-A'),
        'client-turn-id',
        'Stop must have a turn address while auth and headers are pending',
    );
    assert.equal(fetchFn.calls.length, 0, 'auth is still pending');

    releaseAuth();
    await firstChunk;
    assert.equal(fetchFn.calls[0].options.headers['X-Request-ID'], 'client-turn-id');

    stream.finish();
    for await (const _ of iter) { /* drain */ }
    assert.equal(client.getCurrentStreamRequestId('agent-A'), 'client-turn-id');
    assert.equal(
        client.completeCurrentStreamRequestId('agent-A', 'client-turn-id'),
        true,
    );
    assert.equal(client.getCurrentStreamRequestId('agent-A'), null);
});

test('streamInvoke keeps opaque request ids logical while sending RFC 3986 wire form', async () => {
    const logicalRequestId = "turn ☃ / 100% !'()*";
    const wireRequestId = 'turn%20%E2%98%83%20%2F%20100%25%20%21%27%28%29%2A';
    const stream = pendingStreamResponse({ 'X-Request-ID': wireRequestId });
    const fetchFn = createFetchQueue(stream.response);
    const { client } = createClient({ fetchFn });
    client.setHostAgent('agent-A');

    const iter = client.streamInvoke(
        'hello', null, null, null, false, 'agent-A', null, logicalRequestId,
    );
    await iter.next();

    assert.equal(fetchFn.calls[0].options.headers['X-Request-ID'], wireRequestId);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), logicalRequestId);

    stream.finish();
    for await (const _ of iter) { /* drain */ }
});

test('streamInvoke measures request ids by Unicode code point', async () => {
    const accepted = '🐢'.repeat(256);
    const stream = pendingStreamResponse({
        'X-Request-ID': encodeURIComponent(accepted),
    });
    const fetchFn = createFetchQueue(stream.response);
    const { client } = createClient({ fetchFn });
    client.setHostAgent('agent-A');

    const allowed = client.streamInvoke(
        'hello', null, null, null, false, 'agent-A', null, accepted,
    );
    await allowed.next();
    assert.equal(
        fetchFn.calls[0].options.headers['X-Request-ID'],
        encodeURIComponent(accepted),
    );
    stream.finish();
    for await (const _ of allowed) { /* drain */ }

    const rejected = client.streamInvoke(
        'hello', null, null, null, false, 'agent-A', null, '🐢'.repeat(257),
    );
    await assert.rejects(
        rejected.next(),
        /stream request id must be 1-256 characters/,
    );
    assert.equal(fetchFn.calls.length, 1);
});

test('streamInvoke captures dispatch agent BEFORE awaiting auth headers (PR #874)', async () => {
    // Pre-fix, streamInvoke awaited buildHeaders() before snapshotting
    // selectedHostAgent. With an async auth provider, switching agents
    // during that await caused the URL + bookkeeping to refer to the new
    // agent — silently misrouting the request the caller had dispatched
    // to the old one.
    let setHostAgentDuringAuth = null;
    let providerInvocations = 0;
    const provider = {
        async ensureAuthenticated() {},
        async applyAuth(headers) {
            providerInvocations += 1;
            // Simulate a real switch happening while we're awaiting auth.
            // The client variable is captured by closure below.
            if (setHostAgentDuringAuth) setHostAgentDuringAuth();
            return { ...headers, 'X-Auth': `tok-${providerInvocations}` };
        },
        async onUnauthorized() { return 'failed'; },
    };

    const stream = pendingStreamResponse({ 'X-Request-ID': 'req-A' });
    const fetchFn = createFetchQueue(stream.response);
    const { client } = createClient({ fetchFn, authProvider: provider });

    client.setHostAgent('agent-A');
    setHostAgentDuringAuth = () => client.setHostAgent('agent-B');

    const iter = client.streamInvoke('hello');
    await iter.next();

    // The URL must reflect the agent at dispatch time (A), not the agent
    // the user switched to mid-await (B). Anything else means a stream
    // dispatched to A would be silently rerouted to B.
    assert.equal(fetchFn.calls.length, 1);
    assert.equal(
        fetchFn.calls[0].url,
        '/api/agents/agent-A/api/agent/stream',
        'URL must use dispatch-time agent, not post-await agent',
    );

    // Bookkeeping must be keyed by dispatch agent A, not the now-current B.
    assert.ok(client.getStreamAbortController('agent-A'));
    assert.equal(client.getStreamAbortController('agent-B'), null);
    assert.equal(client.getCurrentStreamRequestId('agent-A'), 'req-A');

    stream.finish();
    for await (const _ of iter) { /* drain */ }
});

// rv-security-routes-2, item 2: a console login asks for the host key when a
// security route refuses a lasting change with sovereign_authority_required,
// retries once with it, and never loops on a rejected key.

const SOVEREIGN_REFUSAL = {
    detail: 'Changing security policy requires Sovereign authority.',
    error: {
        code: 'sovereign_authority_required',
        message: 'Changing security policy requires Sovereign authority.',
    },
};

function createStepUpClient(fetchFn, entered) {
    const logger = createLogger();
    const sessionStorage = createStorage();
    const prompts = [];
    const client = createApiClient({
        fetchFn,
        sessionStorage,
        location: { href: '/console', pathname: '/console', search: '', hash: '' },
        logger,
        requestApiKey: async (options) => {
            prompts.push(options);
            return entered;
        },
    });
    return { client, logger, sessionStorage, prompts };
}

test('a Sovereign-only refusal asks for the host key once and retries with it', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(403, SOVEREIGN_REFUSAL),
        jsonResponse(200, { success: true, scope: 'always' }),
    );
    const { client, logger, sessionStorage, prompts } = createStepUpClient(fetchFn, 'host-key-entered');

    const result = await client.request('/api/security/auto-mode', {
        method: 'POST',
        sovereignStepUp: true,
        body: JSON.stringify({ scope: 'always' }),
    });

    assert.deepEqual(result, { success: true, scope: 'always' });
    assert.deepEqual(prompts, [{ purpose: 'sovereign' }]);
    assert.deepEqual(fetchFn.calls.map((call) => call.url), [
        '/api/security/auto-mode',
        '/api/security/auto-mode',
    ]);
    assert.equal(fetchFn.calls[0].options.headers['X-API-Key'], undefined);
    assert.equal(fetchFn.calls[1].options.headers['X-API-Key'], 'host-key-entered');
    assert.equal(fetchFn.calls[1].options.body, JSON.stringify({ scope: 'always' }));
    // Kept as an entered key is kept, and never written to a log line.
    assert.equal(sessionStorage.getItem('kestrel_api_key'), 'host-key-entered');
    assert.equal(client.getApiKey(), 'host-key-entered');
    assert.equal(JSON.stringify(logger.entries).includes('host-key-entered'), false);
});

test('a rejected host key is not asked for again, recovered, or kept', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(403, SOVEREIGN_REFUSAL),
        jsonResponse(401, { detail: 'Invalid API key' }),
    );
    const { client, sessionStorage, prompts } = createStepUpClient(fetchFn, 'wrong-key');

    await assert.rejects(
        client.request('/api/security/permissions', { method: 'POST', sovereignStepUp: true, body: '{}' }),
        (error) => error.status === 401,
    );

    assert.equal(prompts.length, 1);
    // No bootstrap or OAuth recovery ran for the rejected candidate.
    assert.deepEqual(fetchFn.calls.map((call) => call.url), [
        '/api/security/permissions',
        '/api/security/permissions',
    ]);
    assert.equal(sessionStorage.getItem('kestrel_api_key'), null);
    assert.equal(client.getApiKey(), null);
});

test('a key that is still not the Sovereign\'s ends the request without a second prompt', async () => {
    const fetchFn = createFetchQueue(
        jsonResponse(403, SOVEREIGN_REFUSAL),
        jsonResponse(403, SOVEREIGN_REFUSAL),
    );
    const { client, sessionStorage, prompts } = createStepUpClient(fetchFn, 'delegated-operator-key');

    await assert.rejects(
        client.request('/api/security/permissions', { method: 'POST', sovereignStepUp: true, body: '{}' }),
        (error) => error.status === 403 && error.code === 'sovereign_authority_required',
    );
    assert.equal(prompts.length, 1);
    assert.equal(fetchFn.calls.length, 2);
    assert.equal(sessionStorage.getItem('kestrel_api_key'), null);
});

test('cancelling the host-key prompt surfaces the refusal and sends nothing more', async () => {
    const fetchFn = createFetchQueue(jsonResponse(403, SOVEREIGN_REFUSAL));
    const { client, prompts } = createStepUpClient(fetchFn, null);

    await assert.rejects(
        client.request('/api/security/permissions', { method: 'POST', sovereignStepUp: true, body: '{}' }),
        (error) => error.status === 403 && error.code === 'sovereign_authority_required',
    );
    assert.equal(prompts.length, 1);
    assert.equal(fetchFn.calls.length, 1);
});

test('only the Sovereign-authority code asks for the host key', async () => {
    for (const refusal of [
        { detail: 'A console operator login or the host key is required.',
          error: { code: 'security_operator_required', message: 'operator required' } },
        { detail: 'Forbidden' },
    ]) {
        const fetchFn = createFetchQueue(jsonResponse(403, refusal));
        const { client, prompts } = createStepUpClient(fetchFn, 'host-key-entered');
        await assert.rejects(
            client.request('/api/security/approve', { method: 'POST', sovereignStepUp: true, body: '{}' }),
            (error) => error.status === 403,
        );
        assert.equal(prompts.length, 0, JSON.stringify(refusal));
        assert.equal(fetchFn.calls.length, 1);
    }
});

test('a refusal on a request that did not ask to step up never opens the key prompt', async () => {
    // Host Stop, Hold and release send the same code from routes the console
    // reads in the background; a poll must not open a modal (review P2-1).
    for (const call of [
        (client) => client.requestHost('/api/host/stop/circuit'),
        (client) => client.request('/api/security/pending'),
        (client) => client.request('/api/security/permissions', { method: 'POST', body: '{}' }),
    ]) {
        const fetchFn = createFetchQueue(jsonResponse(403, SOVEREIGN_REFUSAL));
        const { client, prompts } = createStepUpClient(fetchFn, 'host-key-entered');
        await assert.rejects(call(client), (error) => error.status === 403);
        assert.equal(prompts.length, 0, String(call));
        assert.equal(fetchFn.calls.length, 1);
    }
});

test('each console change to security policy asks to step up', () => {
    const root = new URL('../../kestrel_sovereign/static/js/', import.meta.url);
    const sites = {
        'security.js': [
            '/api/security/approve',
            '/api/security/permissions',
            '/api/security/permissions/feature',
            '/api/security/auto-mode',
        ],
        'approvals.js': ['/api/security/approve'],
    };
    for (const [file, routes] of Object.entries(sites)) {
        const source = readFileSync(new URL(file, root), 'utf8');
        for (const route of routes) {
            const pattern = new RegExp(
                `API\\.request\\('${route.replace(/\//g, '\\/')}', \\{([^}]*)`,
                'g',
            );
            const calls = [...source.matchAll(pattern)].filter((m) => /method: 'POST'/.test(m[1]));
            assert.ok(calls.length > 0, `${file} posts to ${route}`);
            for (const call of calls) {
                assert.match(call[1], /sovereignStepUp: true/, `${file} ${route}`);
            }
        }
    }
});

test('the Sovereign key prompt is a password field the operator can cancel', async () => {
    const { documentRef, elements, body } = createMinimalDocument();
    const entered = requestApiKeyFromOperator({ documentRef, purpose: 'sovereign' });
    const input = elements.find((element) => element.tagName === 'input');
    const cancel = elements.find(
        (element) => element.tagName === 'button' && element.textContent === 'Cancel',
    );
    const title = elements.find((element) => element.tagName === 'h1');

    assert.equal(input.type, 'password');
    assert.equal(title.textContent, 'Sovereign approval needed');
    assert.ok(cancel, 'the step-up prompt offers Cancel');
    cancel.listeners.click();
    assert.equal(await entered, null);
    assert.equal(body.children[0].removed, true);
});
