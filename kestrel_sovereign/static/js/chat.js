/**
 * Kestrel Sovereign Console - Chat Component
 * Chat panel and command autocomplete
 */

import API from './api.js';
import { artifactPartRenderer } from './artifact_panel.mjs';
import { state, AGENT_COMMANDS, Modal, Toast, getOrCreateChatPane, escapeHtml, getOverlayRoot } from './ui.js';
import { UI } from './ui-ext/registry.js';
import bus from './ui-ext/bus.js';
import {
    registerRenderer,
    findToolRenderer,
    findContentTypeRenderer,
    renderToSafeHtml,
    mountRenderers,
    unmountRenderers,
} from './ui-ext/renderers.js';
import { buildMessageKebab } from './message_kebab.js';
import { validateHostStopEnvelope } from './stop_evidence.js';
import {
    installScrollFollow,
    getFollowState,
    setFollowState,
    maybeScrollToBottom,
    forceScrollToBottom,
    notePaneAppend,
    notePaneUserAction,
} from './chat_scroll.js';

let _deps = {
    api: null,
    markdown: null,
    kicon: null,
    ModelSelector: null,
    toast: null,
    escapeHtml: null,
    commands: null,
    state: null,
    getOrCreateChatPane: null,
};

export function setChatDeps(partial) {
    _deps = { ..._deps, ...(partial || {}) };
}

// #2248: a completed turn grows the active conversation's message_count and
// preview server-side, but the conversations pane's tile (including the #2222
// optimistic New tile hardcoded at message_count:0) only refreshes on
// open/targeted events + kebab mutations — so the visible tile stays "0 msgs"
// the whole session. Signal the pane to reload after a turn ends. Reuses the
// established `kestrel:conversations-stale` window event (voice already fires
// it; identity.js's listener calls conversationsHandle.refresh(), which also
// corrects the preview text). Debounced so rapid/queued turns coalesce into a
// single reload instead of thrashing the list request.
let _conversationsStaleTimer = null;
let _conversationsStaleDetail = null;
// #2254: carry `{ sessionId, agent }` in the stale event so identity.js's
// listener can sync the active-row highlight for ORGANIC sessions — the ones
// the user reaches by just typing, where the pane mints its own session id at
// send (#3654) and identity.js's `activeConversationId` was never updated. The
// detail is captured at call time (the latest turn wins) and read at fire time,
// since the dispatch is debounced.
function notifyConversationsStale(sessionId, agent) {
    if (typeof window === 'undefined'
        || typeof window.dispatchEvent !== 'function') return;
    if (_conversationsStaleTimer) clearTimeout(_conversationsStaleTimer);
    _conversationsStaleDetail = {
        sessionId: sessionId || null,
        agent: agent || null,
    };
    _conversationsStaleTimer = setTimeout(() => {
        _conversationsStaleTimer = null;
        const detail = _conversationsStaleDetail;
        _conversationsStaleDetail = null;
        try {
            const EventCtor = typeof window.CustomEvent === 'function'
                ? window.CustomEvent
                : (typeof CustomEvent === 'function' ? CustomEvent : null);
            const evt = EventCtor
                ? new EventCtor('kestrel:conversations-stale', { detail })
                : new Event('kestrel:conversations-stale');
            window.dispatchEvent(evt);
        } catch (_) { /* best-effort — the pane refresh is non-critical */ }
    }, 400);
}

function deps() {
    const globalWindow = typeof window !== 'undefined' ? window : {};
    return {
        api: _deps.api || API,
        markdown: _deps.markdown || globalWindow.SharedMarkdown,
        kicon: _deps.kicon || globalWindow.kicon || globalThis.kicon,
        ModelSelector: _deps.ModelSelector || globalWindow.SharedModelSelector,
        EmbeddingSelector: _deps.EmbeddingSelector || globalWindow.EmbeddingSelector,
        ModelSettingsPopover: _deps.ModelSettingsPopover || globalWindow.ModelSettingsPopover,
        toast: _deps.toast || Toast,
        escapeHtml: _deps.escapeHtml || escapeHtml,
        commands: _deps.commands || AGENT_COMMANDS,
        state: _deps.state || state,
        getOrCreateChatPane: _deps.getOrCreateChatPane || getOrCreateChatPane,
    };
}

function unconfirmedStopAgents() {
    const currentState = deps().state;
    if (!(currentState.unconfirmedStopAgents instanceof Set)) {
        currentState.unconfirmedStopAgents = new Set();
    }
    return currentState.unconfirmedStopAgents;
}

function unconfirmedStopRequestIds() {
    const currentState = deps().state;
    if (!(currentState.unconfirmedStopRequestIds instanceof Map)) {
        currentState.unconfirmedStopRequestIds = new Map();
    }
    return currentState.unconfirmedStopRequestIds;
}

function unconfirmedStopCorrelationIds() {
    const currentState = deps().state;
    if (!(currentState.unconfirmedStopCorrelationIds instanceof Map)) {
        currentState.unconfirmedStopCorrelationIds = new Map();
    }
    return currentState.unconfirmedStopCorrelationIds;
}

function hostStopGeneration() {
    const currentState = deps().state;
    if (!Number.isSafeInteger(currentState.hostStopGeneration)
        || currentState.hostStopGeneration < 0) {
        currentState.hostStopGeneration = 0;
    }
    return currentState.hostStopGeneration;
}

function isAgentBusy(agentName) {
    return deps().state.waitingAgents.has(agentName)
        || unconfirmedStopAgents().has(agentName);
}

// Wave 5E in-band revising sentinel — pairs with kestrel_sovereign/
// agent/streaming.py:_build_revise_sentinel. Format:
//   \x1eKESTREL:REVISE:<json>\x1e
// Strictly ordered with the chunks on /api/agent/stream so it can't
// race post-tool synthesis the way the parallel SSE channel can.
// Both signals stay wired (Wave 5C SSE is the reliability backup);
// pendingRevise is the single shared state — whichever signal hits
// first sets it; the other becomes a no-op.
const REVISE_SENTINEL_PREFIX = '\x1eKESTREL:REVISE:';
const REVISE_SENTINEL_SUFFIX = '\x1e';
const RETRACT_SENTINEL_PREFIX = '\x1eKESTREL:RETRACT:';
const THINKING_SENTINEL_PREFIX = '\x1eKESTREL:THINK:';
const THINKING_SENTINEL_SUFFIX = '\x1e';
// #1659: typed tool-activity sentinel — pairs with streaming.py
// _build_tool_sentinel. Payload {phase,name,index,ms,detail}. Stripped from
// visible prose like the others; the structured payload drives tool cards.
const TOOL_SENTINEL_PREFIX = '\x1eKESTREL:TOOL:';
const TOOL_SENTINEL_SUFFIX = '\x1e';
// #1914: typed component-part sentinel — pairs with parts.py
// build_part_sentinel. Payload {type,data,id?}. Stripped from visible prose
// like the others; each parsed part is rendered as its OWN message bubble via
// appendMessagePart (the registered renderer for ``type``), in stream order.
const PART_SENTINEL_PREFIX = '\x1eKESTREL:PART:';
const PART_SENTINEL_SUFFIX = '\x1e';
const STREAM_SENTINELS = [
    { kind: 'revise', prefix: REVISE_SENTINEL_PREFIX, suffix: REVISE_SENTINEL_SUFFIX },
    { kind: 'retract', prefix: RETRACT_SENTINEL_PREFIX, suffix: REVISE_SENTINEL_SUFFIX },
    { kind: 'thinking', prefix: THINKING_SENTINEL_PREFIX, suffix: THINKING_SENTINEL_SUFFIX },
    { kind: 'tool', prefix: TOOL_SENTINEL_PREFIX, suffix: TOOL_SENTINEL_SUFFIX },
    { kind: 'part', prefix: PART_SENTINEL_PREFIX, suffix: PART_SENTINEL_SUFFIX },
];

function renderToolActivityLineHtml(line) {
    const escaped = deps().escapeHtml(line);
    if (line.startsWith('\u{1F527}')) return `<div class="tool-activity tool-start">${escaped}</div>`;
    if (line.startsWith('\u2713')) return `<div class="tool-activity tool-done">${escaped}</div>`;
    if (line.startsWith('\u274C')) return `<div class="tool-activity tool-error">${escaped}</div>`;
    return `<div class="tool-activity">${escaped}</div>`;
}

// #1659: tool activity is now structured data (typed TOOL sentinels live,
// position-stamped ``tool_events`` metadata on reload) \u2014 never regex-scraped
// emoji text. These helpers normalize both shapes and group them into cards.

// Accept either the live sentinel shape ({phase,name,ms,detail,pos}) or the
// persisted metadata shape ({type,tool,ms,error,pos}); emit one normal form.
export function normalizeToolEvents(list) {
    if (!Array.isArray(list)) return [];
    const out = [];
    for (const e of list) {
        if (!e || typeof e !== 'object') continue;
        const raw = e.phase || e.type;
        const phase = raw === 'complete' ? 'done' : raw;
        if (phase !== 'start' && phase !== 'done' && phase !== 'error') continue;
        out.push({
            phase,
            name: e.name || e.tool || '',
            ms: (typeof e.ms === 'number' ? e.ms : null),
            detail: e.detail || e.error || '',
            pos: (typeof e.pos === 'number' ? e.pos : null),
        });
    }
    return out;
}

// Re-base tool-event positions onto a streamed slice (#1560 baseline): drop
// events before the baseline and shift the rest so ``pos`` indexes the slice.
function sliceToolEvents(events, baseline) {
    if (!Array.isArray(events) || !events.length) return events || [];
    if (!baseline) return events;
    return events
        .filter((e) => (typeof e.pos === 'number' ? e.pos : 0) >= baseline)
        .map((e) => ({ ...e, pos: (typeof e.pos === 'number' ? e.pos : 0) - baseline }));
}

// The tool events to render into a pane's CURRENT streaming bubble: skip the
// ones already shown in a pre-restart bubble (index baseline) and re-base the
// rest onto the content slice (#1560 / #1659).
function paneStreamToolEvents(pane) {
    const idx = pane.toolEventsBaseline || 0;
    const baseline = pane.streamBaseline || 0;
    return sliceToolEvents((pane.toolEvents || []).slice(idx), baseline);
}

// Group ordered normalized events into one card per tool lifecycle. A 'start'
// opens a running card; the next 'done'/'error' for the same name closes the
// most recent running one. ``pos`` (the start's clean-text offset) places the
// card between prose segments.
function groupToolCards(events) {
    const cards = [];
    for (const ev of events) {
        if (ev.phase === 'start') {
            cards.push({ name: ev.name, status: 'running', detail: ev.detail || '', pos: ev.pos, events: [ev] });
            continue;
        }
        const target = [...cards].reverse().find((c) => c.name === ev.name && c.status === 'running');
        if (target) {
            target.status = ev.phase === 'done' ? 'complete' : 'error';
            // Card summary detail: the duration on success, the error on
            // failure (mirrors the pre-#1659 card meta).
            const closing = ev.phase === 'done'
                ? (ev.ms != null ? `${ev.ms}ms` : '')
                : (ev.detail || '');
            if (closing) target.detail = closing;
            if (target.pos == null) target.pos = ev.pos;
            target.events.push(ev);
        } else {
            cards.push({
                name: ev.name,
                status: ev.phase === 'done' ? 'complete' : 'error',
                detail: ev.detail || '',
                pos: ev.pos,
                events: [ev],
            });
        }
    }
    for (const c of cards) if (c.pos == null) c.pos = 0;
    return cards;
}

// Display string for a single structured event \u2014 used only to render the
// card body (the glyph is display, not wire/data). renderToolActivityLineHtml
// styles by the leading glyph.
function toolEventDisplayLine(ev) {
    if (ev.phase === 'start') {
        return `\u{1F527} Calling ${ev.name}${ev.detail ? `: ${ev.detail}` : ''}...`;
    }
    if (ev.phase === 'done') {
        return `\u2713 ${ev.name} complete${ev.ms != null ? ` (${ev.ms}ms)` : ''}`;
    }
    if (ev.phase === 'error') {
        return `\u274C ${ev.name} failed${ev.detail ? `: ${ev.detail}` : ''}`;
    }
    return ev.name || '';
}

// Split clean prose into ordered prose/tools segments by each card's position.
// Cards sharing a position render as one batch (a multi-tool iteration).
function buildToolSegmentsByPos(content, cards) {
    const text = String(content || '');
    const len = text.length;
    const sorted = [...cards].sort((a, b) => (a.pos || 0) - (b.pos || 0));
    const segments = [];
    let cursor = 0;
    let i = 0;
    const clamp = (p) => Math.max(0, Math.min(len, p == null ? len : p));
    const snapAwayFromWordInterior = (rawPos) => {
        const pos = clamp(rawPos);
        const isWordCharacter = (char) => (
            char !== undefined && /[\p{L}\p{N}]/u.test(char)
        );
        if (
            pos === 0
            || pos === len
            || !isWordCharacter(text[pos - 1])
            || !isWordCharacter(text[pos])
        ) {
            return pos;
        }
        // Defense in depth for stale persisted offsets inside a word. Preserve
        // valid punctuation boundaries (for example, "." followed by "The").
        // Keep the correction local so a badly wrong offset does not jump across
        // unrelated prose; if no whitespace is nearby, retain the raw position.
        const searchStart = Math.max(0, pos - 32);
        for (let j = pos - 1; j >= searchStart; j -= 1) {
            if (/\s/.test(text[j])) return j + 1;
        }
        return pos;
    };
    // Prose that opens right after a tools batch leads with the orchestrator's
    // `\n---\n` wire delimiter (still emitted for multi-iteration turns). It is
    // protocol, not content — drop it (and surrounding blank lines) without
    // touching real content indentation, exactly as the old segmenter did.
    const pushProse = (raw) => {
        let t = raw;
        const prevTools = segments.length && segments[segments.length - 1].kind === 'tools';
        if (prevTools) {
            t = t.replace(/^(?:[ \t]*\r?\n)*[ \t]*---[ \t]*(?:\r?\n|$)/, '');
            t = t.replace(/^(?:[ \t]*\r?\n)+/, '');
        }
        if (t.trim()) segments.push({ kind: 'prose', text: t });
    };
    while (i < sorted.length) {
        // Form the batch from the original coordinate before snapping. Cards
        // sharing a persisted position must remain together and in wire order.
        const rawPos = clamp(sorted[i].pos);
        const batch = [];
        while (i < sorted.length && clamp(sorted[i].pos) === rawPos) {
            batch.push(sorted[i]);
            i += 1;
        }
        const pos = snapAwayFromWordInterior(rawPos);
        if (pos > cursor) {
            pushProse(text.slice(cursor, pos));
            cursor = pos;
        }
        segments.push({ kind: 'tools', cards: batch });
    }
    if (cursor < len) pushProse(text.slice(cursor));
    return segments;
}

// #1914: split an assistant message's content at typed-part positions into
// ordered segments — prose runs and the parts between them — so a reload can
// re-render each component as its OWN bubble in document order (mirroring the
// live ``flushStreamParts`` interrupt). Each prose segment carries its
// [start,end) range in the content coordinate space so the caller can slice the
// message's position-stamped tool events into the right bubble. Returns a
// single whole-content prose segment when there are no parts.
export function splitContentByParts(content, parts) {
    const text = String(content || '');
    const len = text.length;
    const valid = (Array.isArray(parts) ? parts : [])
        .filter((p) => p && typeof p.type === 'string');
    const sorted = [...valid].sort((a, b) => (a.pos || 0) - (b.pos || 0));
    const clamp = (p) => Math.max(0, Math.min(len, p == null ? len : p));
    const segments = [];
    let cursor = 0;
    for (const part of sorted) {
        const pos = clamp(part.pos);
        if (pos > cursor) {
            segments.push({ kind: 'prose', text: text.slice(cursor, pos), start: cursor, end: pos });
            cursor = pos;
        }
        segments.push({ kind: 'part', part });
    }
    if (cursor < len || segments.length === 0) {
        segments.push({ kind: 'prose', text: text.slice(cursor), start: cursor, end: len });
    }
    return segments;
}

// #1914: a safe, generic core part renderer — a system "notice" card. Proves
// the typed-part system is console-wired (no longer host-only) and gives a
// real registered renderer the path can exercise. Feature-specific renderers
// (todo #1894, citations, A2A artifacts, …) register additively on top. All
// text is escaped — part data is host/agent-influenceable, so the renderer
// OWNS sanitization (the registry contract).
function noticePartRenderer(data) {
    const esc = deps().escapeHtml;
    const d = (data && typeof data === 'object') ? data : { body: data };
    const levels = ['info', 'success', 'warning', 'error'];
    const level = levels.includes(d.level) ? d.level : 'info';
    const title = d.title == null ? '' : String(d.title);
    const body = d.body == null ? '' : String(d.body);
    const titleHtml = title ? `<div class="part-notice-title">${esc(title)}</div>` : '';
    const bodyHtml = body ? `<div class="part-notice-body">${esc(body)}</div>` : '';
    return `<div class="part-notice part-notice-${level}">${titleHtml}${bodyHtml}</div>`;
}

// #1894: neutralize a free-form, (transitively) agent/user-influenceable todo
// string before it is escaped and painted. Mirrors the pre-turn ``_inert``
// treatment (agent/preturn_state.py): collapse whitespace, drop non-printable /
// control chars (incl. the 0x1e stream-sentinel byte, so a title can never
// smuggle wire framing back into the DOM), and collapse any run of 2+ dashes to
// one so a value like ``--- END ---`` can't fake an operational-block boundary.
// Length-capped. ``deps().escapeHtml`` still HTML-escapes on top of this.
function _inertTodoText(text, maxLen = 200) {
    let s = String(text == null ? '' : text).replace(/\s+/g, ' ').trim();
    // Drop C0/C1 control chars and DEL (incl. \x1e); keep printable text.
    s = s.replace(/[\u0000-\u001f\u007f-\u009f]/g, '');
    s = s.replace(/-{2,}/g, '-');
    return s.slice(0, maxLen);
}

// #1894: render a todo mutation (delta) as its own first-class component
// bubble. The part carries the shaped item
// ``{id,title,status,scope,priority,terminal_condition,links[],updated_at}``
// emitted by ``TodoFeature._emit_todo_part``. The console owns sanitization:
// free-form fields (title / terminal_condition / link titles) run through
// ``_inertTodoText`` then ``escapeHtml``; status/scope/priority come from
// controlled vocabularies but are still class-guarded before use in a
// classname. Delta semantics — each mutation renders one card in stream order;
// a cross-session rollup panel is a separate surface (a follow-up).
const _TODO_STATUSES = ['open', 'in_progress', 'waiting', 'done', 'blocked', 'cancelled'];
const _TODO_PRIORITIES = ['low', 'normal', 'high', 'urgent'];
// Only these link URL schemes are safe to hyperlink; anything else (javascript:,
// data:, …) renders as inert text so a crafted link can't inject a live URI.
function _safeTodoUrl(url) {
    const u = String(url == null ? '' : url).trim();
    if (!u) return '';
    if (/^https?:\/\//i.test(u) || u.startsWith('/')) return u;
    return '';
}
function todoPartRenderer(data) {
    const esc = deps().escapeHtml;
    const d = (data && typeof data === 'object') ? data : {};

    const status = _TODO_STATUSES.includes(d.status) ? d.status : 'open';
    const priority = _TODO_PRIORITIES.includes(d.priority) ? d.priority : '';
    const scope = typeof d.scope === 'string' && /^[a-z_]{1,32}$/.test(d.scope) ? d.scope : '';
    const title = _inertTodoText(d.title || d.id || 'todo', 160);
    const terminal = _inertTodoText(d.terminal_condition, 200);

    const statusLabel = status.replace(/_/g, ' ');
    const chipHtml =
        `<span class="todo-status-chip todo-status-${status}">${esc(statusLabel)}</span>`;
    const metaBits = [];
    if (scope) metaBits.push(`<span class="todo-scope">${esc(scope)}</span>`);
    if (priority) {
        metaBits.push(
            `<span class="todo-priority todo-priority-${priority}">${esc(priority)}</span>`,
        );
    }
    const metaHtml = metaBits.length
        ? `<div class="todo-meta">${metaBits.join('')}</div>`
        : '';
    const titleHtml = `<div class="todo-title">${esc(title)}</div>`;
    const terminalHtml = terminal
        ? `<div class="todo-terminal">done when: ${esc(terminal)}</div>`
        : '';

    let linksHtml = '';
    const links = Array.isArray(d.links) ? d.links : [];
    const linkChips = [];
    for (const link of links) {
        if (!link || typeof link !== 'object') continue;
        const type = _inertTodoText(link.type, 32);
        const target = _inertTodoText(link.target, 80);
        const label = _inertTodoText(link.title, 80);
        const text = label || (type && target ? `${type}: ${target}` : (type || target));
        if (!text) continue;
        const href = _safeTodoUrl(link.url);
        if (href) {
            linkChips.push(
                `<a class="todo-link" href="${esc(href)}" target="_blank" ` +
                `rel="noopener noreferrer">${esc(text)}</a>`,
            );
        } else {
            linkChips.push(`<span class="todo-link">${esc(text)}</span>`);
        }
    }
    if (linkChips.length) {
        linksHtml = `<div class="todo-links">${linkChips.join('')}</div>`;
    }

    return (
        `<div class="part-todo todo-status-${status}">` +
        `<div class="todo-header">${chipHtml}${titleHtml}</div>` +
        `${metaHtml}${terminalHtml}${linksHtml}` +
        `</div>`
    );
}

// #2081: a persisted, reference-based channel pairing card. The part carries
// only ``{channel_type}`` (NOT the QR bytes), so it rides the turn that asked
// for the link and persists in that conversation — surviving a hard refresh
// instead of orphaning as a live SSE bubble (#1918). It resolves the CURRENT
// state on the fly from the host: ``GET /api/agent/channels/<type>/link-qr.png``
// → 200 paints the scannable QR (in-chat sanitizer strips ``data:`` URIs, so it
// must load over http); 404 → the QR expired or the channel is already linked,
// so we show a "say 'link <channel>' for a fresh code" note. Because the QR
// rotates (~20s) and eventually expires, an active card refreshes the image
// periodically (bounded) so a live pairing session shows the current code.
function channelLinkPartRenderer(data, context) {
    const esc = deps().escapeHtml;
    const d = (data && typeof data === 'object') ? data : {};
    const channelType = String(d.channel_type || '').trim().toLowerCase();
    const ownerAgent = context && context.ownerAgent != null ? context.ownerAgent : null;

    const card = document.createElement('div');
    card.className = 'message agent-message channel-link-card';
    // Same guard as the serving endpoint (also a path-traversal guard).
    if (!/^[a-z0-9_]{1,32}$/.test(channelType)) {
        card.textContent = 'Channel link unavailable.';
        return card;
    }
    card.dataset.channelType = channelType;
    const label = channelType.charAt(0).toUpperCase() + channelType.slice(1);

    const attribution = document.createElement('div');
    attribution.className = 'channel-link-attribution';
    const icon = typeof deps().kicon === 'function' ? deps().kicon('bird') : '';
    attribution.innerHTML = `${icon} <span>${esc(label)} pairing</span>`;
    card.appendChild(attribution);

    const api = deps().api || {};
    // Pin the QR URL to the agent that OWNS this card's pane (#2081), not the
    // currently-selected host agent: a live stream can keep painting into a
    // detached pane after the user switches agents, and a history replay can
    // render a persisted card while the selection has changed. Falls back to
    // ``buildAgentUrl`` (selected agent) only when no owner/`buildAgentUrlFor`.
    const buildUrl = (ownerAgent && typeof api.buildAgentUrlFor === 'function')
        ? (p) => api.buildAgentUrlFor(p, ownerAgent)
        : (typeof api.buildAgentUrl === 'function'
            ? api.buildAgentUrl.bind(api)
            : (p) => p);
    const getKey = typeof api.getApiKey === 'function' ? api.getApiKey.bind(api) : () => '';
    const path = `/api/agent/channels/${channelType}/link-qr.png`;
    const qrUrl = () => {
        const base = buildUrl(path);
        const sep = base.includes('?') ? '&' : '?';
        // ``ts`` defeats the endpoint's ``no-store`` so a rotated QR reloads.
        let url = `${base}${sep}ts=${Date.now()}`;
        const key = getKey();
        if (key) url += `&api_key=${encodeURIComponent(key)}`;
        return url;
    };

    const img = document.createElement('img');
    img.className = 'channel-link-qr-image';
    img.alt = `${channelType} pairing QR`;
    img.style.maxWidth = '320px';
    img.style.width = '100%';
    img.style.imageRendering = 'pixelated';
    img.style.background = '#fff';
    img.style.padding = '12px';
    img.style.borderRadius = '8px';
    card.appendChild(img);

    let refreshTimer = null;
    let retryTimer = null;
    let errorRetries = 0;
    let loadedOnce = false;
    // Observers (browser only) that keep the QR live: one tears the refresh down
    // when the card is removed, one forces an immediate fresh fetch the instant
    // the card becomes visible again after an agent-switch detach.
    let removalObserver = null;
    let visibilityObserver = null;
    // A FRESH link's QR PNG can land a beat AFTER this card renders: the pairing
    // tool returns (emitting the part on the turn) while the QR itself arrives
    // over a separate ``channel.link_qr`` event the host persists
    // asynchronously (#2081). So a first-load 404 is usually that race, not an
    // expired code — retry over a bounded window before declaring the code dead,
    // or a QR that lands milliseconds later would be lost forever (the image's
    // onerror would otherwise stop refresh permanently).
    const FRESH_LINK_RETRY_MS = 1500;
    const FRESH_LINK_MAX_RETRIES = 8;  // ~12s bounded grace for the PNG to land
    const stopRefresh = () => {
        if (refreshTimer) {
            clearInterval(refreshTimer);
            refreshTimer = null;
        }
        if (retryTimer) {
            clearTimeout(retryTimer);
            retryTimer = null;
        }
        if (removalObserver) { removalObserver.disconnect(); removalObserver = null; }
        if (visibilityObserver) { visibilityObserver.disconnect(); visibilityObserver = null; }
    };
    const showExpiredNote = () => {
        stopRefresh();
        img.remove();
        if (!card.querySelector('.channel-link-note')) {
            const note = document.createElement('div');
            note.className = 'channel-link-note';
            note.textContent =
                `QR expired or ${label} already linked — say "link ${label}" for a fresh code.`;
            card.appendChild(note);
        }
    };
    // Once a real QR has ever painted, a subsequent 404 IS a genuine
    // expiry/link (linking clears the PNG) — show the honest note immediately,
    // no grace window.
    img.onload = () => { loadedOnce = true; };
    img.onerror = () => {
        if (!loadedOnce && errorRetries < FRESH_LINK_MAX_RETRIES) {
            errorRetries += 1;
            if (retryTimer) clearTimeout(retryTimer);
            retryTimer = setTimeout(() => { img.src = qrUrl(); }, FRESH_LINK_RETRY_MS);
            if (retryTimer && typeof retryTimer.unref === 'function') retryTimer.unref();
            return;
        }
        showExpiredNote();
    };
    img.src = qrUrl();

    let ticks = 0;
    refreshTimer = setInterval(() => {
        ticks += 1;
        // PERMANENT teardown only when the card is GENUINELY gone — spliced out
        // of its own parent (history reload, direct removal) → ``parentNode`` is
        // null — or the safety cap. Deliberately NOT ``isConnected``: a plain
        // agent switch detaches the whole pane subtree from #chat-container
        // while keeping the card inside its (now-disconnected) pane for later
        // remount (mountChatPane), so ``isConnected`` would be false there and
        // permanently kill the refresh — the QR would be stale on switch-back.
        // ``parentNode`` stays set across that detach.
        if (card.parentNode === null || ticks > 30) {
            stopRefresh();
            return;
        }
        // PAUSE (don't fetch) whenever the card isn't in the live document —
        // whether the pane was detached for a remountable agent switch OR
        // discarded by ``wipeAgentChatPane`` (pane.innerHTML = '', which orphans
        // the message subtree while ``card.parentNode`` still points at its
        // detached ``.message-content``). Either way an off-screen card must not
        // poll ``link-qr.png``. A retained card resumes fetching the next tick
        // after it reconnects; a discarded one keeps idling harmlessly until the
        // MutationObserver below or the cap clears it — no endpoint traffic
        // either way.
        if (card.isConnected === false) return;
        img.src = qrUrl();
    }, 15000);
    // Don't hold the event loop open (browser setInterval has no unref; Node
    // timers do — keeps unit tests from hanging on the pending interval).
    if (refreshTimer && typeof refreshTimer.unref === 'function') refreshTimer.unref();

    // Also cut the interval the instant the card leaves the DOM, rather than
    // waiting for the next tick to notice it was removed — a removed card must
    // never keep hammering the endpoint (#2170). A MutationObserver scoped to
    // the card's parent (browser only; the mocked DOM in unit tests has no
    // observer) tears the refresh down on removal. It watches the card's OWN
    // parent, so an ancestor pane detaching (agent switch) never trips it —
    // only the card being spliced out of that parent does (``parentNode``
    // flips to null), matching the interval's teardown condition above.
    const MO = (typeof window !== 'undefined' && window.MutationObserver) || null;
    const IO = (typeof window !== 'undefined' && window.IntersectionObserver) || null;
    if (MO || IO) {
        // Defer until the caller has appended the card, so ``parentNode`` exists.
        const startObserving = () => {
            const parent = card.parentNode;
            if (!parent) return;
            if (MO) {
                removalObserver = new MO(() => {
                    if (card.parentNode === null) stopRefresh();  // disconnects both
                });
                removalObserver.observe(parent, { childList: true });
            }
            // The interval PAUSES fetching while the card is off-screen (agent
            // switch), so a code that rotated during the absence would stay
            // stale for up to one interval after switch-back. An
            // IntersectionObserver forces a fresh fetch the instant the card
            // becomes visible again — no wait, no stale QR (#2170). Only fetches
            // while a live QR image is still mounted (not after the expired note
            // replaced it).
            if (IO) {
                visibilityObserver = new IO((entries) => {
                    for (const e of entries) {
                        if (e.isIntersecting && card.contains(img)) img.src = qrUrl();
                    }
                });
                visibilityObserver.observe(card);
            }
        };
        if (typeof queueMicrotask === 'function') {
            queueMicrotask(startObserving);
        } else {
            Promise.resolve().then(startObserving);
        }
    }

    return card;
}

/**
 * Register the console's built-in core part renderers (#1914). Called from
 * ``initChat`` so the standalone sovereign console — not just Frinz-style
 * embedders — renders typed component bubbles. Idempotent: re-registering a
 * type overwrites, so a host may override a core renderer after init.
 */
export function registerCoreParts() {
    registerPartRenderer('notice', noticePartRenderer);
    registerPartRenderer('channel_link', channelLinkPartRenderer);
    registerPartRenderer('todo', todoPartRenderer);
    registerPartRenderer('artifact', (data, context) => artifactPartRenderer(data,
        { ...context, workspaceRoot: getOverlayRoot() }, deps().api));
}

// ============================================================================
// Dynamic thinking-status phase (functional words)
// ============================================================================
//
// The thinking indicator used to be a single static "Thinking…". These
// helpers turn the SAME stream signals the renderer already parses (tool
// markers, thinking thoughts, revise sentinels, prose) into a one-word
// description of what the agent is doing right now — "Searching…",
// "Reading…", "Running…", "Writing…". Functional only: every word is
// derived from a real signal, so it is never decorative theatre. The
// words are pure phase keys here; updateThinkingIndicator() resolves each
// to a (themeable, localizable) label.

// Maps a tool name (the `<name>` from a `🔧 Calling <name>...` marker) to
// the status phase shown while that tool runs. Tuned against the live
// Kestrel tool inventory (core + feature extensions: fs_*, git_*,
// recall_*, schedule_*, council_*, health_*, say_*, etc.). First rule
// that matches wins, so ORDER MATTERS — the specific verbs (search,
// recall, orchestration, speak, run, push) lead, then the broad mutation
// family, then the broad read family last. Token boundaries are deliberate:
// bare `web` would mis-flag `webhooks_*`, and bare `ask` would mis-flag
// `*_task` — both are pinned by the unit tests.
const TOOL_PHASE_RULES = [
    // Search / lookup. Require web_search (not bare "web") so webhooks_* falls through.
    [/search|web_search|websearch|browse|lookup|google|recursive_query|\bfind\b/i, 'searching'],
    // Memory / recall.
    [/recall|remember|memory|episode|state_of_mind|consolidat|_fact|fact_|\bfact\b/i, 'remembering'],
    // Sub-agent / task orchestration / council. `ask_` (not bare "ask") so "task" is excluded.
    [/ask_|consult|delegate|subagent|dispatch|council|deploy_agent|_task\b|task_|_child\b|child_|list_peers|terminate_child/i, 'consulting'],
    // Vision / documents we "look" at.
    [/image|vision|\bsee\b|\blook\b|photo|screenshot|camera|ccda|visual/i, 'looking'],
    // Speech out / in.
    [/\bspeak\b|\btts\b|say_/i, 'speaking'],
    [/transcribe|\bstt\b|\blisten/i, 'listening'],
    // Run / execute.
    [/\brun_|run_script|\bexec\b|execute|shell|bash|\bcmd\b|\bcommand\b|python|\bscript\b/i, 'running'],
    // Git/forge push-ish (before writing so create_pr/create_issue read as a push, not a write).
    [/push|commit|create_pr|merge_pr|create_issue|create_branch|comment|github/i, 'pushing'],
    // Mutations: write / create / save / set / register / update / delete / send / import-export.
    // NOTE: tokens use bare substrings (not \b) where they must match after an
    // underscore — `\badd_` would miss `strategy_add_blocker`, `\bsend\b` would
    // miss `channels_send`. The tool corpus has no false positives for these.
    [/write|edit|create|save|append|patch|update|register|set_|rename|rotate|enable|disable|mark_|store|add|delete|remove|purge|empty_|restore|send|export|import|approve|deny|deploy|put_/i, 'writing'],
    // Reads: list / get / status / history / log / diff / view / show / query / stats / check.
    // Same bare-substring rule for list/check/query so `fs_list`, `health_check`,
    // and `health_query_resources` resolve (an underscore kills a leading \b).
    [/read|\bget|fetch|\bload|\bcat\b|view|open|list|status|history|\blog\b|_log\b|diff|show|stats|query|peek|inspect|check|count|verify/i, 'reading'],
];

// Resolve a tool name to a status phase, defaulting to the honest generic
// "working" when no rule matches (better than guessing a wrong verb).
export function toolStatusPhase(name) {
    const n = String(name || '');
    for (const [re, phase] of TOOL_PHASE_RULES) {
        if (re.test(n)) return phase;
    }
    return 'working';
}

// How much of the cumulative stream tail the phase derivation rescans per
// packet. A tool marker is short and the phase-determining (last) marker
// is always near the tail — at the very tail during tool execution, since
// nothing else streams then — so this window captures the current phase in
// every realistic case while bounding the per-packet rescan to O(window)
// instead of O(full response).
const STATUS_SCAN_WINDOW = 4096;

// Derive the prose-composition phase from a slice of the visible stream.
// #1659: tool verbs no longer come from text scanning — the streaming loop
// sets a tool's verb directly from its typed TOOL start sentinel (via
// ``toolStatusPhase``). This now answers a narrower question: is the agent
// composing answer prose? Non-whitespace visible text (ignoring the legacy
// `---` wire delimiter) → ``writing``; otherwise null so the caller keeps
// the prior phase (e.g. the in-flight tool's verb between sentinels).
export function statusPhaseForChunk(chunk) {
    const prose = String(chunk || '').replace(/-{3,}/g, '').trim();
    return prose ? 'writing' : null;
}

// Phase → i18n label key. Resolved through the same theme catalog as the
// static `chat_thinking` fallback, so the word localizes and themes
// (falconry says "Scouting…" where plain says "Searching…").
const STATUS_PHASE_LABEL_KEYS = {
    thinking: 'chat_thinking',
    reasoning: 'chat_status_reasoning',
    searching: 'chat_status_searching',
    reading: 'chat_status_reading',
    writing: 'chat_status_writing',
    running: 'chat_status_running',
    pushing: 'chat_status_pushing',
    remembering: 'chat_status_remembering',
    looking: 'chat_status_looking',
    consulting: 'chat_status_consulting',
    speaking: 'chat_status_speaking',
    listening: 'chat_status_listening',
    working: 'chat_status_working',
    revising: 'chat_status_revising',
};

// English fallbacks for when the theme catalog hasn't loaded a key (first
// paint, fetch failure, or a custom theme that omits it). `chat_thinking`
// also ships inline in the HTML, so the indicator is never blank.
const STATUS_PHASE_FALLBACK = {
    thinking: 'Thinking...',
    reasoning: 'Reasoning...',
    searching: 'Searching...',
    reading: 'Reading...',
    writing: 'Writing...',
    running: 'Running...',
    pushing: 'Pushing...',
    remembering: 'Remembering...',
    looking: 'Looking...',
    consulting: 'Consulting...',
    speaking: 'Speaking...',
    listening: 'Listening...',
    working: 'Working...',
    revising: 'Revising...',
};

// Paint a phase word into the thinking indicator's text span. Keeps
// `data-label-key` in sync so a mid-stream theme/locale switch re-hydrates
// to the CURRENT phase word (via theme.js) instead of snapping back to the
// static "Thinking…" baseline.
function applyThinkingStatusWord(phase) {
    if (!thinkingIndicator) return;
    const textEl = thinkingIndicator.querySelector('.thinking-text');
    if (!textEl) return;
    const key = STATUS_PHASE_LABEL_KEYS[phase] || 'chat_thinking';
    let word = STATUS_PHASE_FALLBACK[phase] || STATUS_PHASE_FALLBACK.thinking;
    try {
        const labels = (typeof window !== 'undefined'
            && window.KestrelTheme
            && window.KestrelTheme.getCurrentLabels)
            ? window.KestrelTheme.getCurrentLabels()
            : null;
        if (labels && Object.prototype.hasOwnProperty.call(labels, key)) {
            word = labels[key];
        }
    } catch (_) { /* keep the English fallback */ }
    textEl.setAttribute('data-label-key', key);
    textEl.textContent = word;
}

// Render a group of structured tool cards (one per tool lifecycle) into the
// same ``.tool-activity-container`` markup the emoji path produced — the CSS
// is unchanged; only the data source moved from regex-scraped text to typed
// events (#1659).
export function renderToolCardsHtml(cards, ctx = {}) {
    if (!cards || !cards.length) return '';
    const callsHtml = cards.map((card) => {
        // #2038 ticket 06: feature tool-output renderer dispatch hook. The tool
        // card path is positional (segmented by stream position) and was NOT
        // `registerPartRenderer`-driven, so customizing a tool's inline card
        // requires a dispatch hook HERE. A matching feature renderer returns an
        // INERT HTML STRING that core sanitizes (return-based contract); a
        // misbehaving / absent renderer falls back to the default card below.
        const custom = renderToolCardViaRegistry(card, ctx);
        if (custom != null) return custom;
        const n = card.events.length;
        const eventCount = n === 1 ? '1 event' : `${n} events`;
        const detail = card.detail ? ` · ${card.detail}` : '';
        const meta = `${card.status}${detail} · ${eventCount}`;
        const activityHtml = card.events
            .map(toolEventDisplayLine)
            .map(renderToolActivityLineHtml)
            .join('');
        return `
        <details class="tool-activity-expandable tool-activity-call">
            <summary class="tool-activity-summary">
                <span>${deps().escapeHtml(`Tool call: ${card.name}`)}</span>
                <span class="tool-activity-count">${deps().escapeHtml(meta)}</span>
            </summary>
            <div class="tool-activity-list">${activityHtml}</div>
        </details>
    `;
    }).join('');
    return `<div class="tool-activity-container">${callsHtml}</div>`;
}

// Attribute-escaper for the renderer-wrapper id (renderers.js wraps sanitized
// output in `[data-ui-ext-renderer]`). Reuses the shared text escaper, which is
// sufficient for a quoted attribute value.
function _rendererAttrEscape(s) {
    return deps().escapeHtml(String(s == null ? '' : s));
}

// Try a registered feature renderer for this tool card. Returns sanitized markup
// or null (no match / bad output → core default card). The renderer's `render`
// gets a defensive copy of the card payload so it cannot mutate core state.
function renderToolCardViaRegistry(card, ctx = {}) {
    const renderer = findToolRenderer(card.name, ctx);
    if (!renderer) return null;
    const sanitize = (deps().markdown && deps().markdown.sanitizeHtml) || null;
    if (typeof sanitize !== 'function') return null; // fail closed: no sanitizer → default card
    const payload = {
        tool: card.name,
        status: card.status,
        detail: card.detail,
        events: Array.isArray(card.events) ? card.events.slice() : [],
    };
    return renderToSafeHtml(renderer, payload, { ...ctx, card: payload }, sanitize, _rendererAttrEscape);
}

// After core builds live DOM from a sanitized tool-card string, invoke any
// matched renderer's optional `mount(rootEl, ctx)` hook (canvas/chart/handlers)
// on the renderer-owned roots. No-op when no renderer mounted.
export function mountToolRenderers(containerEl, ctx = {}) {
    return mountRenderers(containerEl, ctx);
}

/**
 * Render a full assistant message to an HTML string: tool runs become grouped
 * cards placed by position, prose becomes markdown, in document order. The
 * single shared renderer for the streaming bubble, the finalized bubble, and
 * the history-reload path, so all three agree on layout. ``streaming`` selects
 * the partial-tolerant markdown pass; ``toolEvents`` is the structured tool
 * activity (live sentinel parts, or persisted ``tool_events`` metadata).
 */
export function renderAgentContentHtml(content, { streaming = false, toolEvents = null } = {}) {
    const markdown = deps().markdown;
    const renderProse = streaming ? markdown.renderStreamingMarkdown : markdown.renderMarkdown;
    const events = normalizeToolEvents(toolEvents);
    if (!events.length) {
        return renderProse(content);
    }
    const cards = groupToolCards(events);
    const segments = buildToolSegmentsByPos(content, cards);
    return segments
        .map((seg, i) => {
            if (seg.kind === 'tools') return renderToolCardsHtml(seg.cards);
            const cls = i === 0 ? 'response-content response-prelude' : 'response-content';
            return `<div class="${cls}">${renderProse(seg.text)}</div>`;
        })
        .join('');
}

async function finalizeAgentContent(contentDiv, content, toolEvents = null) {
    const markdown = deps().markdown;
    unmountRenderers(contentDiv, { retire: 'children' });
    // No tool activity → the plain finalize path (markdown + highlight +
    // mermaid in one shot). Keeps the common turn on the simplest route.
    if (!normalizeToolEvents(toolEvents).length) {
        await markdown.finalizeMarkdown(contentDiv, content);
        return;
    }
    // With tool runs: one innerHTML write keeps card/prose ordering exact;
    // highlight + mermaid + math then run once over the whole container.
    contentDiv.innerHTML = renderAgentContentHtml(content, { toolEvents });
    // #2038 ticket 06: run any feature tool renderer's `mount` hook on the
    // sanitized, now-live tool-card roots (canvas/chart/click handlers).
    mountToolRenderers(contentDiv);
    markdown.highlightCodeBlocks(contentDiv);
    await markdown.renderMermaidDiagrams(contentDiv);
    if (markdown.renderMath) await markdown.renderMath(contentDiv);
}

/**
 * Detect and strip in-band revise sentinels from a chat-stream chunk.
 *
 * Returns ``{ textBefore, textAfter, sawSentinel }``. ``textBefore``
 * contains the chunk with all complete sentinel markers removed.
 * ``textAfter`` is kept for the legacy call shape but is always empty.
 * Incomplete sentinels are buffered by the streaming loop before this
 * helper runs, so wire metadata should never be rendered as prose.
 */
function stripReviseSentinel(chunk) {
    return stripStreamSentinels(chunk);
}

function findNextStreamSentinel(chunk, fromIndex = 0) {
    let found = null;
    for (const spec of STREAM_SENTINELS) {
        const idx = chunk.indexOf(spec.prefix, fromIndex);
        if (idx >= 0 && (!found || idx < found.idx)) {
            found = { ...spec, idx };
        }
    }
    return found;
}

function stripStreamSentinels(chunk) {
    let textBefore = '';
    let sawSentinel = false;
    const thoughts = [];
    const tools = [];
    const retractions = [];
    // #1914: typed component parts ({type,data,id?}) parsed out of this chunk,
    // each stamped with its clean-text offset like a tool event.
    const parts = [];
    // #1914: a shared monotonic counter over TOOL and PART sentinels in this
    // packet records their WIRE order, so the streaming loop can interleave
    // tool cards and component bubbles exactly as they arrived even when both
    // sit at the same clean-text offset (e.g. tool-done, PART, tool-start).
    let seq = 0;
    let pos = 0;
    // #1547: a revise sentinel marks the boundary between the agent's
    // pre-revision prose and its post-revision (post-tool) synthesis.
    // Removing the sentinel without a separator welds them into
    // "...let me check.The answer is 42." We weld a paragraph break at
    // every such boundary. Three positions are possible relative to this
    // packet's visible text, and each is reported so the streaming loop
    // (which alone holds `fullContent`, the left side of a packet-edge
    // boundary) can finish the weld:
    //   * mid-packet  — both sides present here → welded inline below.
    //   * leading     — sentinel precedes this packet's first visible
    //                   char (left side is the previous packet) →
    //                   `leadingReviseBoundary`.
    //   * trailing    — sentinel after the last visible char (right side
    //                   is the next packet) → `reviseBoundaryPending`.
    let reviseBoundaryPending = false;
    let leadingReviseBoundary = false;
    let sawVisible = false;

    const appendVisible = (seg) => {
        if (!seg) return;
        if (reviseBoundaryPending && /\S/.test(seg)) {
            // Weld only when we'd otherwise glue two non-whitespace
            // chars. When `textBefore` is empty the left side lives in a
            // previous packet (`fullContent`); leave that weld to the
            // loop via `leadingReviseBoundary` and don't break here.
            if (textBefore && !/\s$/.test(textBefore) && !/^\s/.test(seg)) {
                textBefore += '\n\n';
            }
            reviseBoundaryPending = false;
        }
        textBefore += seg;
        if (/\S/.test(seg)) sawVisible = true;
    };

    while (pos < chunk.length) {
        const found = findNextStreamSentinel(chunk, pos);
        if (!found) {
            appendVisible(chunk.slice(pos));
            break;
        }

        appendVisible(chunk.slice(pos, found.idx));

        const payloadStart = found.idx + found.prefix.length;
        const closeIdx = chunk.indexOf(found.suffix, payloadStart);
        if (closeIdx < 0) {
            if (found.kind === 'revise') sawSentinel = true;
            break;
        }

        const payloadText = chunk.slice(payloadStart, closeIdx);
        if (found.kind === 'revise') {
            sawSentinel = true;
            reviseBoundaryPending = true;
            // A revise sentinel ahead of any visible char in this packet
            // means the boundary spans the packet edge — the loop welds
            // this packet's leading prose against the prior fullContent.
            if (!sawVisible) leadingReviseBoundary = true;
        } else if (found.kind === 'retract') {
            try {
                const payload = JSON.parse(payloadText);
                if (payload && typeof payload.request_id === 'string' && payload.request_id) {
                    retractions.push({ requestId: payload.request_id, pos: textBefore.length });
                }
            } catch (_) {
                // Invalid wire metadata cannot acquire authority over a turn.
            }
        } else if (found.kind === 'tool') {
            try {
                const payload = JSON.parse(payloadText);
                if (payload && payload.phase) {
                    // pos = offset into THIS packet's clean text; the loop
                    // adds the cumulative content length to make it absolute.
                    tools.push({ ...payload, pos: textBefore.length, seq: seq++ });
                }
            } catch (_) {
                // Malformed UI metadata should not corrupt visible text.
            }
        } else if (found.kind === 'part') {
            try {
                const payload = JSON.parse(payloadText);
                // A part needs a string ``type`` (renderer key); drop anything
                // malformed so a bad PART payload never breaks the stream.
                if (payload && typeof payload.type === 'string') {
                    parts.push({ ...payload, pos: textBefore.length, seq: seq++ });
                }
            } catch (_) {
                // Malformed UI metadata should not corrupt visible text.
            }
        } else {
            try {
                const payload = JSON.parse(payloadText);
                if (payload && payload.content) thoughts.push(payload);
            } catch (_) {
                // Malformed UI metadata should not corrupt visible text.
            }
        }
        pos = closeIdx + found.suffix.length;
    }

    return {
        textBefore,
        textAfter: '',
        sawSentinel,
        thoughts,
        tools,
        parts,
        retractions,
        reviseBoundaryPending,
        leadingReviseBoundary,
    };
}

function appendThinkingItems(target, thoughts) {
    if (!target || !thoughts || thoughts.length === 0) return;
    for (const thought of thoughts) {
        const content = typeof thought === 'string' ? thought : (thought.content || '');
        if (!content) continue;
        const provider = typeof thought === 'object' ? (thought.provider || '') : '';
        const last = target[target.length - 1];
        const lastProvider = typeof last === 'object' ? (last.provider || '') : '';
        if (last && lastProvider === provider) {
            if (typeof last === 'string') {
                target[target.length - 1] = last + content;
            } else {
                last.content = (last.content || '') + content;
            }
        } else {
            target.push(typeof thought === 'string' ? { content, provider } : { ...thought, content, provider });
        }
    }
}

function findLastOpenStreamSentinel(text) {
    let found = null;
    for (const spec of STREAM_SENTINELS) {
        const idx = text.lastIndexOf(spec.prefix);
        if (idx >= 0 && (!found || idx > found.idx)) {
            found = { ...spec, idx };
        }
    }
    return found;
}

function trimPartialStreamSentinel(text) {
    for (const spec of STREAM_SENTINELS) {
        const maxCheck = Math.min(text.length, spec.prefix.length - 1);
        for (let i = maxCheck; i > 0; i--) {
            const tail = text.slice(text.length - i);
            if (spec.prefix.startsWith(tail)) {
                return {
                    text: text.slice(0, text.length - i),
                    buffer: tail,
                };
            }
        }
    }
    return { text, buffer: '' };
}

// ============================================================================
// DOM References
// ============================================================================

let _chatRoot = document;

export function setChatRoot(el) {
    _chatRoot = el || document;
}

// `registerHeaderAction` is the public embedder API (#1623/#1627). As of the
// slot-extension epic (#2038, ticket 02) it is a THIN SHIM over the slot
// registry: each action becomes a contribution in the `chat-header-actions`
// zone, so there is exactly one action-registration mechanism, not two. The
// public signature/behavior is preserved — embedders pass the same
// `{ id, title, label, icon, onClick }` shape and the same button renders.
export function registerHeaderAction(action) {
    if (!action || !action.id) return;
    UI.register({
        slot: 'chat-header-actions',
        id: action.id,
        order: typeof action.order === 'number' ? action.order : undefined,
        render: (container) => renderHeaderActionButton(container, action),
    });
    renderHeaderActions();
}

function chatComponentApi() {
    return {
        setChatDeps,
        normalizeToolEvents,
        renderAgentContentHtml,
        renderModelFooterHtml,
        renderToolCardsHtml,
        setChatRoot,
        registerHeaderAction,
        registerPartRenderer,
        registerRenderer,
        mountToolRenderers,
        registerCoreParts,
        appendMessagePart,
        splitContentByParts,
        mountChatPane,
        wipeAgentChatPane,
        initChat,
        subscribeSSE,
        connectNotifications,
        handleSignalCompleted,
        handleRestartStatus,
        disconnectNotifications,
        updateThinkingIndicator,
        refreshAgentThinkingDot,
        stopAgent,
        prepareHostStop,
        updateComposerModeToggle,
        sendMessage,
        updateContextStatus,
        addMessageStreaming,
        updateStreamingMessage,
        finalizeStreamingMessage,
        addMessage,
        loadModels,
        clearChat,
    };
}

// Apply injected deps; return the public chat surface. Does NOT mount/init.
export function createChatComponent(config = {}) {
    if (config.deps) setChatDeps(config.deps);
    if (config.container) setChatRoot(config.container);
    return chatComponentApi();
}

// Mount into a container and initialize.
export function mount(containerEl, config = {}) {
    if (config.deps) setChatDeps(config.deps);
    setChatRoot(containerEl || document);
    initChat();
    return chatComponentApi();
}

function el(id) {
    return _chatRoot === document
        ? document.getElementById(id)
        : _chatRoot.querySelector('#' + id);
}

// The command-autocomplete dropdown is a position:fixed viewport overlay
// appended to document.body (like a toast), so it lives OUTSIDE the chat
// root. Look it up document-scoped rather than via the root-scoped el(),
// otherwise a container-mounted console (#1644) can't find it and the
// autocomplete silently breaks.
function autocompleteEl() {
    return document.getElementById('command-autocomplete');
}

function renderHeaderActions() {
    let slot = el('chat-header-actions');
    if (!slot) {
        // Nothing to mount and no anchor yet — don't materialize an empty zone.
        if (UI.contributions('chat-header-actions').length === 0) return;
        const root = (_chatRoot === document ? document : _chatRoot);
        const header = root.querySelector ? root.querySelector('.chat-header') : null;
        if (!header) return;
        slot = document.createElement('div');
        slot.id = 'chat-header-actions';
        header.appendChild(slot);
    }
    UI.renderSlot('chat-header-actions', { element: slot, api: deps().api });
}

// Builds a single header-action button into the registry-owned container.
// Factored out of the old `renderHeaderActions` so the slot registry drives
// per-contribution rendering while the exact button markup (and its #1650 XSS
// posture) is preserved verbatim.
function renderHeaderActionButton(container, action) {
    const btn = document.createElement('button');
    btn.className = 'chat-header-action';
    btn.title = action.title || '';
    // `registerHeaderAction` is the exported embedder API (#1623/#1627),
    // so label/icon can be third-party supplied. `label` is always text —
    // escape it. `icon` is an icon slot: pass a DOM Node for rich/SVG icons
    // (appended safely), or a string treated as embedder-trusted markup for
    // simple glyphs. Never interpolate an untrusted string as the icon (#1650).
    // Duck-type the Node check (nodeType) so it's realm-safe (an icon built
    // in another window/iframe still appends) rather than `instanceof Node`.
    const iconIsNode = action.icon
        && typeof action.icon === 'object'
        && typeof action.icon.nodeType === 'number';
    const sep = action.icon && action.label ? ' ' : '';
    if (iconIsNode) {
        btn.appendChild(action.icon);
        if (action.label) {
            btn.appendChild(document.createTextNode(sep + action.label));
        }
    } else {
        btn.innerHTML =
            (action.icon || '') +
            (action.label ? sep + escapeHtml(action.label) : '');
    }
    const handler = (event) => action.onClick && action.onClick(event);
    btn.addEventListener('click', handler);
    container.appendChild(btn);
}

let chatContainer = null;
let messageInput = null;
let sendButton = null;
let modelSelector = null;
let thinkingIndicator = null;
// #1662 attachment composer elements (bound in initChat).
let attachButton = null;
let attachInput = null;
let attachTray = null;
let composerModeToggle = null;  // #1257 send-while-busy mode toggle

// Shared model selector instance
let sharedModelSelector = null;
// Embeddings section controller + the popover that houses both sections (#2264).
let embeddingSelector = null;
let modelSettingsPopover = null;
// One-time guard: the selector claim auto-release bridge (capabilities:changed →
// claims.onCapabilitiesChanged) is wired once, then forwards to whatever
// selector is live. See loadModels(). (#2047)
let _selectorClaimAutoReleaseWired = false;

// Autocomplete state
let autocompleteSelectedIndex = -1;

/**
 * Resolve the live #chat-container scroll viewport. Looked up fresh
 * because callers may run before initChat() has populated the cached
 * ref (e.g. early agent-select firing in parallel with init).
 */
function getChatContainer() {
    return chatContainer || el('chat-container');
}

/**
 * #2909: the single seam every append in this module uses to tell the
 * stick-to-bottom controller that content landed.
 *
 * There are two destinations and the caller does not have to know which.
 * A write into the MOUNTED pane is the live scroll box's business, so it
 * goes to `maybeScrollToBottom` / `forceScrollToBottom` and the box's own
 * geometry decides. A write into a DETACHED pane — a backgrounded agent
 * that is still streaming, a task notification pinned to the stream's
 * agent, a history repaint into a conversation the reader switched away
 * from — must not touch the box at all: that state belongs to whatever
 * conversation is on screen, and moving it (or raising "Jump to latest"
 * over it) would answer for content that is not in it. It is recorded on
 * the detached pane's own record instead, so the announcement is waiting
 * when the reader comes back rather than having never been made.
 *
 * `force` marks a user-originated write (their send, their queued
 * follow-up): the user just acted, so following re-engages either way.
 */
function noteChatAppend(target, { force = false } = {}) {
    const c = getChatContainer();
    if (c && target && target.parentNode === c) {
        if (force) forceScrollToBottom(c);
        else maybeScrollToBottom(c);
        return;
    }
    const pane = resolveDetachedPane(target, c);
    if (!pane) return;
    if (force) notePaneUserAction(pane);
    else notePaneAppend(pane);
}

/**
 * Find the pane record a detached write landed in, so `noteChatAppend`
 * can record against the right conversation.
 *
 * Matched by element identity rather than the pane element's
 * ``dataset.agent``, because the standalone null-key pane carries no
 * dataset at all (see getOrCreateChatPane). Returns null for a write
 * nested INSIDE the mounted pane: the container is the authority there
 * and the pane's saved fields are stale until it detaches, so writing
 * them would plant state that the next detach overwrites anyway.
 */
function resolveDetachedPane(target, container) {
    const pane = findPaneForElement(target);
    return pane && !(container && pane.element.parentNode === container) ? pane : null;
}

function findPaneForElement(target) {
    if (!target) return null;
    const panes = deps().state.chatPanes;
    if (!panes || typeof panes.values !== 'function') return null;
    for (const pane of panes.values()) {
        const el = pane && pane.element;
        if (!el) continue;
        const hit = el === target
            || (typeof el.contains === 'function' && el.contains(target));
        if (!hit) continue;
        return pane;
    }
    return null;
}

/**
 * Resolve the chat pane element a write should target. When called
 * with no arg, defaults to the currently-mounted agent's pane — this
 * is what no-arg consumers (e.g. the aside-reply pipe) rely on so a single
 * helper signature works for both "write to the visible chat" and
 * "write to a specific agent's detached pane".
 */
function resolvePaneElement(paneElement) {
    if (paneElement) return paneElement;
    if (deps().state.mountedChatAgent === undefined) return null;
    const pane = deps().state.chatPanes.get(deps().state.mountedChatAgent);
    return pane ? pane.element : null;
}

// Aux SSE renders (task notifications, A2A wakes, restart status) belong to the
// agent the notification stream is bound to (notificationAgent) — NOT whatever
// pane is mounted now. Pinning to the mounted pane leaked another agent's
// wake/notification into the visible pane when the user switched agents
// mid-turn. Fall back to the mounted pane when no stream agent is set
// (single-agent hosts / pre-connect). A handler that awaits before it is done
// passes the agent it captured on entry: a reconnect for another agent can
// rebind `notificationAgent` while it waits.
function notificationPaneObject(agent = notificationAgent) {
    if (agent != null) {
        return deps().getOrCreateChatPane(agent) || resolvePaneObject();
    }
    return resolvePaneObject();
}
function notificationPaneElement(agent = notificationAgent) {
    const pane = notificationPaneObject(agent);
    return pane ? pane.element : resolvePaneElement();
}

/**
 * Mount the named agent's pane into #chat-container, swapping out
 * whichever pane (if any) is currently mounted. Does NOT bump any
 * generation — agent switching never invalidates a stream's pane. If
 * the incoming pane has unrendered mermaid (deferred during streaming
 * on a detached fragment, see updateStreamingMessage / finalize), run
 * the mermaid pass now that it's live and clear the flag.
 */
export function mountChatPane(agentName) {
    const target = deps().getOrCreateChatPane(agentName);
    const container = getChatContainer();
    if (!container) {
        // Pre-init or chat-disabled host — record the intent so the
        // first real mount picks up the right agent. The pane stays
        // detached in the JS heap.
        deps().state.mountedChatAgent = agentName;
        return target;
    }

    // Detach the currently-mounted pane (if any), saving its scroll.
    if (deps().state.mountedChatAgent !== undefined) {
        const current = deps().state.chatPanes.get(deps().state.mountedChatAgent);
        if (current && messageInput) {
            current.draftText = messageInput.value;
        }
        if (current && current.element.parentNode === container) {
            current.scrollPos = container.scrollTop;
            // #2909: follow state rides with the pane exactly like
            // scrollPos — otherwise switching away from a scrolled-up
            // conversation and back re-engages tail-following by accident.
            // Both halves travel: `unseenTail` is the reader's unacknowledged
            // "content arrived below you" (the Jump-to-latest pill), and
            // dropping it would silently retract an announcement this
            // conversation had already made.
            const follow = getFollowState(container);
            current.followLive = follow.following;
            current.unseenTail = follow.unseenTail;
            current.element.remove();
        }
    }

    // An embedder can reactivate a surface while another surface owns
    // mountedChatAgent. Preserve every cached pane physically in this
    // viewport before retiring the leftover DOM: pane lifetime belongs to
    // the agent, including while it is detached for background work.
    for (const pane of deps().state.chatPanes.values()) {
        if (pane?.element?.parentNode === container) pane.element.remove();
    }

    // Empty the container of any leftover non-pane children (defensive
    // against pre-migration HTML that mounted welcome content directly
    // into #chat-container without going through a pane).
    unmountRenderers(container, { retire: 'children' });
    container.innerHTML = '';
    container.appendChild(target.element);
    deps().state.mountedChatAgent = agentName;

    // Restore scroll to where the user left this agent's conversation.
    container.scrollTop = target.scrollPos;
    // #2909: and the follow state that went with it. A pane left at the
    // tail comes back at the tail — content may have streamed in while it
    // was detached, so the saved pixel offset is no longer the bottom.
    // (`installScrollFollow` here rather than only in initChat: embedders
    // mount panes into a container this module never wired otherwise.)
    installScrollFollow(container);
    if (target.followLive === false) {
        setFollowState(container, {
            following: false,
            unseenTail: target.unseenTail === true,
        });
    } else {
        // Following: the mount snaps to the tail, so by definition
        // nothing is left unseen — force clears the flag for us.
        forceScrollToBottom(container);
    }
    if (messageInput) {
        messageInput.value = target.draftText || '';
        autosizeComposer();
    }

    // Mermaid finalization was deferred while the pane was detached —
    // some renderers refuse to operate on disconnected nodes. Render
    // now that the pane is live.
    if (target.hasUnrenderedMermaid) {
        try {
            deps().markdown.renderMermaidDiagrams(target.element);
        } catch (e) {
            console.warn('mermaid render on mount failed:', e);
        }
        target.hasUnrenderedMermaid = false;
    }
    // #1257: mode is per-pane (like session). Reflect the now-visible
    // agent's send-while-busy mode on the toggle.
    updateComposerModeToggle();
    // #1662: attachments stage per-pane; show the now-mounted agent's tray.
    renderAttachmentTray();
    return target;
}

/**
 * Mark (or unmark) a pane as awaiting the session of a new conversation the
 * user just asked for.
 *
 * An empty pane is ambiguous: it is either cold — nothing has claimed it, so
 * #714 may auto-load the most recent conversation into it — or freshly
 * cleared by the user, whose new session is still being minted. Those look
 * identical in the DOM, and they only ever behaved differently because every
 * new-conversation path left a placeholder card behind, making the pane
 * non-empty by accident. This flag says which one it is, so the answer does
 * not depend on decoration.
 *
 * Set it before the mint request goes out and clear it once the session is
 * adopted or the attempt fails — a flag left set would suppress auto-load on
 * that pane for the rest of the session.
 */
export function setPaneAwaitingNewSession(agentName, awaiting) {
    const pane = deps().getOrCreateChatPane(agentName);
    pane.awaitingNewSession = !!awaiting;
}

/**
 * Wipe ONE agent's pane and bump that agent's pane-local generation.
 * Used for within-agent context changes — clear chat, new chat,
 * conversation switch, soft/hard delete of the active conversation.
 * Streams dispatched against the old generation drop their DOM writes
 * (their server-side response still persists to the agent's DB).
 *
 * Crucially, this does NOT touch any other agent's pane: a switch of
 * conversations on Agent A while Agent B is mid-stream must leave B's
 * chunks painting into B's pane uninterrupted.
 */
export function wipeAgentChatPane(agentName, html = '') {
    const pane = deps().getOrCreateChatPane(agentName);
    pane.generation += 1;
    pane.streamingMsgDiv = null;
    pane.streamBaseline = 0;
    pane.streamRawContentLength = 0;
    pane.fullContent = '';
    pane.thinkingItems = [];
    pane.sessionId = null;
    pane.hasUnrenderedMermaid = false;
    pane.pendingRevise = false;
    pane.reviseConsumedRequestId = null;
    // #1257: a within-agent context change (clear chat, new chat,
    // conversation switch, delete) discards any queued follow-up — it
    // belonged to the conversation the user just left. The chip DOM
    // goes with the innerHTML reset below; null the field too.
    pane.queuedMessage = null;
    pane.queuedHostStopGeneration = null;
    unmountRenderers(pane.element, { retire: 'children' });
    pane.element.innerHTML = html;
    pane.scrollPos = 0;
    // #2909: a cleared pane is a fresh conversation — follow its tail,
    // with nothing unread behind the reader (the content the pill would
    // have pointed at just went away with the innerHTML reset).
    pane.followLive = true;
    pane.unseenTail = false;
    const container = getChatContainer();
    if (container && pane.element.parentNode === container) {
        setFollowState(container, { following: true });
    }
}

// ============================================================================
// Initialization
// ============================================================================

// ===== #1662 attachment composer =====
// Staged attachments live on the MOUNTED agent's pane (pane.pendingAttachments),
// so switching agents shows that agent's own staged files. Paste/drop mark an
// image `inline:true` (sent as vision THIS turn); the attach button stages a
// `inline:false` lazy ref the agent reads on demand. The backend re-validates
// kind/mime and magic-number-checks the bytes — these flags are a hint, not a
// trust boundary.

function _composerPane() {
    return deps().getOrCreateChatPane(deps().api.getHostAgent());
}

function _stagedAttachments(pane) {
    if (!pane.pendingAttachments) pane.pendingAttachments = [];
    return pane.pendingAttachments;
}

function attachmentThumbHtml(att) {
    const esc = deps().escapeHtml;
    const name = esc(att.name || 'attachment');
    const hash = esc(att.hash || '');
    const inner = (att.kind === 'image' && att.url)
        ? `<img src="${esc(att.url)}" alt="${name}">`
        : `<span class="attachment-doc-icon" aria-hidden="true">&#128196;</span>`
          + `<span class="attachment-doc-name">${name}</span>`;
    return `<div class="attachment-thumb" data-hash="${hash}" title="${name}">`
        + inner
        + `<button type="button" class="attachment-thumb-remove" data-hash="${hash}"`
        + ` aria-label="Remove ${name}">&times;</button></div>`;
}

function renderAttachmentTray() {
    if (!attachTray) return;
    const staged = _stagedAttachments(_composerPane());
    if (!staged.length) {
        attachTray.innerHTML = '';
        attachTray.style.display = 'none';
        return;
    }
    attachTray.innerHTML = staged.map(attachmentThumbHtml).join('');
    attachTray.style.display = 'flex';
}

function removeStagedAttachment(hash) {
    const pane = _composerPane();
    pane.pendingAttachments = _stagedAttachments(pane).filter(a => a.hash !== hash);
    renderAttachmentTray();
}

function uploadAndStage(file, inline) {
    // Capture the target pane NOW (upload is async; the user could switch
    // agents before it resolves — the file must land on the pane it was added
    // to). Track the in-flight promise on that pane so a send can wait for it
    // (#1662 — don't drop a file the user is still uploading).
    const pane = _composerPane();
    pane.pendingUploads = pane.pendingUploads || new Set();
    const p = (async () => {
        try {
            const ref = await deps().api.uploadAttachment(file);
            if (!ref || !ref.hash) throw new Error('upload returned no reference');
            const isImage = ref.kind === 'image'
                || String(ref.mime || '').startsWith('image/');
            _stagedAttachments(pane).push({
                hash: ref.hash,
                kind: ref.kind || (isImage ? 'image' : 'document'),
                mime: ref.mime || null,
                name: ref.name || file.name || 'attachment',
                url: ref.url || null,
                // Only an image can ride inline (vision this turn); the backend
                // enforces this regardless of what we send.
                inline: !!inline && isImage,
            });
            renderAttachmentTray();
        } catch (err) {
            const detail = err && err.message ? err.message : 'Request failed.';
            deps().toast.error(`Attachment upload failed: ${detail}`);
        }
    })();
    pane.pendingUploads.add(p);
    p.finally(() => pane.pendingUploads.delete(p));
    return p;
}

// Resolve when this pane's in-flight attachment uploads have all settled, so a
// turn never sends before its files are staged.
async function awaitPendingUploads(pane) {
    if (pane && pane.pendingUploads && pane.pendingUploads.size) {
        await Promise.all([...pane.pendingUploads]);
    }
}

function handleComposerFiles(fileList, inline) {
    for (const file of Array.from(fileList || [])) uploadAndStage(file, inline);
}

function handleComposerPaste(event) {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    let took = false;
    for (const item of items) {
        if (item.kind === 'file' && String(item.type || '').startsWith('image/')) {
            const file = item.getAsFile();
            if (file) { uploadAndStage(file, true); took = true; }
        }
    }
    // Only swallow the paste when we actually took an image; normal text paste
    // must pass through untouched.
    if (took) event.preventDefault();
}

function handleComposerDrop(event) {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (!files || !files.length) return;
    event.preventDefault();
    // Dropped files share the paste intent: images ride inline (eager vision);
    // documents fall back to lazy refs (the backend forces inline=false).
    handleComposerFiles(files, true);
}

// Pull the staged attachments for the current send and clear the tray. Returns
// the plain array of {hash,kind,mime,name,inline} the stream POST carries.
function takeStagedAttachments(pane) {
    const staged = (pane.pendingAttachments || []).slice();
    if (staged.length) {
        pane.pendingAttachments = [];
        renderAttachmentTray();
    }
    return staged;
}

function refreshChatElements() {
    // mount() can reactivate an already-wired surface after another root.
    // Refresh references even then, without repeating listeners/pane bootstrap.
    chatContainer = el('chat-container');
    messageInput = el('message-input');
    sendButton = el('send-button');
    modelSelector = el('model-selector');
    thinkingIndicator = el('thinking-indicator');
    composerModeToggle = el('composer-mode-toggle');
    attachButton = el('attach-button');
    attachInput = el('attach-input');
    attachTray = el('attachment-tray');
}

export function initAttachmentComposer() {
    refreshChatElements();
    attachButton?.addEventListener('click', () => attachInput?.click());
    attachInput?.addEventListener('change', () => {
        if (attachInput.files) handleComposerFiles(attachInput.files, false);
        attachInput.value = '';  // allow re-selecting the same file
    });
    messageInput?.addEventListener('paste', handleComposerPaste);
    const dropZone = el('input-area') || chatContainer;
    dropZone?.addEventListener('dragover', (e) => e.preventDefault());
    dropZone?.addEventListener('drop', handleComposerDrop);
    attachTray?.addEventListener('click', (e) => {
        const btn = e.target instanceof Element
            ? e.target.closest('.attachment-thumb-remove') : null;
        if (btn) removeStagedAttachment(btn.getAttribute('data-hash'));
    });
    renderAttachmentTray();
}

export function initChat() {
    // #879: skip wiring when the host has its own chat surface.  The chat
    // panel's DOM was removed by initNavigation(); attaching listeners now
    // would just no-op against missing nodes, but the explicit gate makes
    // the intent legible and keeps SharedModelSelector / autocomplete from
    // initializing in a host that doesn't render any of it.
    if (!deps().api.hasCapability('chat')) return;
    // #2197: wire a chat surface once. An embedder mount race reached here
    // twice for one container; the second pass re-ran the pane bootstrap and
    // doubled every listener below. The marker sits on the #chat-container
    // being wired, so the same DOM reached through another root is still
    // recognised, and replaced chat markup is wired afresh.
    refreshChatElements();
    if (chatContainer?.dataset.kestrelChatMounted) return;
    // #1914: wire the console's core typed-part renderers so component bubbles
    // (notice today; todo via #1894, citations, …) render in the standalone
    // sovereign console, not only in Frinz-style embedders.
    registerCoreParts();

    // Initial-pane migration: HTML ships welcome content baked into
    // #chat-container. Move that content into a pane element so the
    // pane-cache invariants hold from the very first frame — bare
    // chatContainer children would survive selectAgent's swap and end
    // up rendered alongside the new agent's pane.
    //
    // The host-agent is null at init (selectAgent hasn't run); the
    // null-keyed pane is what standalone mode uses for its only
    // conversation. In multi_agent mode, the first selectAgent call swaps
    // this pane out via mountChatPane.
    if (chatContainer) {
        const initialAgent = deps().api.getHostAgent();
        const initialPane = deps().getOrCreateChatPane(initialAgent);
        // Move existing children (welcome card, demo banners, etc.)
        // into the pane element and clear the container before mount.
        // Never the pane itself (#2197): appending a node into itself
        // throws HierarchyRequestError and aborts init mid-way.
        for (const child of Array.from(chatContainer.childNodes)) {
            if (child !== initialPane.element) {
                initialPane.element.appendChild(child);
            }
        }
        chatContainer.appendChild(initialPane.element);
        deps().state.mountedChatAgent = initialAgent;
        // #2909: the scroll listener that owns the stick-to-bottom flag.
        // Standalone hosts never call mountChatPane, so wire it here too.
        installScrollFollow(chatContainer);
    }

    // Event listeners
    sendButton?.addEventListener('click', () => sendMessage());
    // #1257 send-while-busy mode toggle. Reflect the initial mounted
    // agent's mode (default 'interrupt').
    composerModeToggle?.addEventListener('click', toggleComposerMode);
    updateComposerModeToggle();

    // Ensure every external link rendered in chat opens in a new tab.
    // Markdown links go through marked's renderer (already adds target=_blank),
    // but anchors injected via innerHTML (system messages, notifications,
    // tool-result HTML) bypass marked. A delegated listener on the chat
    // container backstops both paths without preventing default — middle-click,
    // Cmd-click, and right-click "open in new tab" keep their native behavior.
    chatContainer?.addEventListener('click', (event) => {
        const anchor = event.target instanceof Element
            ? event.target.closest('a[href]')
            : null;
        if (!anchor) return;
        const href = anchor.getAttribute('href') || '';
        // Leave in-page anchors and javascript: hrefs alone.
        if (!href || href.startsWith('#') || href.toLowerCase().startsWith('javascript:')) return;
        if (anchor.getAttribute('target') !== '_blank') {
            anchor.setAttribute('target', '_blank');
            anchor.setAttribute('rel', 'noopener noreferrer');
        }
    });

    // Stop button for cancelling requests
    const stopButton = el('stop-button');
    stopButton?.addEventListener('click', stopRequest);

    // Input events for autocomplete
    messageInput?.addEventListener('input', handleInput);
    messageInput?.addEventListener('keydown', handleKeydown);
    messageInput?.addEventListener('blur', () => {
        setTimeout(hideCommandAutocomplete, 200);
    });
    // Auto-grow: size the composer for any restored content now, and
    // re-clamp when the panel height changes.
    autosizeComposer();
    if (typeof window.addEventListener === 'function') {
        window.addEventListener('resize', autosizeComposer);
    }

    // #1662: attachment composer (attach button, paste/drop, thumbnail tray).
    initAttachmentComposer();

    // Note: Model selector events are now handled by SharedModelSelector in loadModels()

    // SSE notifications and context status are loaded after agent selection:
    // - MultiAgent mode: selectAgent() handles both
    // - Standalone mode: app.js init handles both after loadAgents()
    renderHeaderActions();

    // UI extension slots (#2038, ticket 02): first-pass render of the input-row
    // zones. No feature is registered yet, so these render empty — wiring the
    // call sites is the contract; features mount later via UI.register.
    const root = (_chatRoot === document ? document : _chatRoot);
    const inputActionsSlot = root.querySelector
        ? root.querySelector('[data-slot="chat-input-actions"]')
        : null;
    if (inputActionsSlot) {
        UI.renderSlot('chat-input-actions', { element: inputActionsSlot, api: deps().api });
    }
    const footerStatusSlot = root.querySelector
        ? root.querySelector('[data-slot="input-footer-status"]')
        : null;
    if (footerStatusSlot) {
        UI.renderSlot('input-footer-status', { element: footerStatusSlot, api: deps().api });
    }

    if (chatContainer) chatContainer.dataset.kestrelChatMounted = 'true';
}

// ============================================================================
// SSE Task Notifications
// ============================================================================

let notificationEventSource = null;
let notificationReconnectTimeout = null;
// The agent the notification SSE stream is bound to, captured at connect time.
// Aux renders (task notifications, A2A wakes, restart status) pin to THIS
// agent's pane, not whatever is mounted now — otherwise switching agents
// mid-turn leaks another agent's wake/notification into the visible pane.
let notificationAgent = null;

// Subscribers registered via subscribeSSE. Kept in module state (not attached
// directly to notificationEventSource) so subscriptions survive reconnects —
// each new EventSource re-attaches every handler in this list. See #748.
const sseSubscribers = [];

/**
 * Subscribe to a named SSE event on the notification stream.
 *
 * Other modules (e.g. Security) call this to receive server-pushed events
 * without reaching into `notificationEventSource` directly. The handler is
 * stored in a module-scoped list and re-attached on every (re)connect, so
 * subscribers keep working across network drops.
 *
 * @param {string} eventType  Name matching the server-side `event:` field
 * @param {(evt: MessageEvent) => void} handler
 */
export function subscribeSSE(eventType, handler) {
    sseSubscribers.push({ eventType, handler });
    if (notificationEventSource) {
        notificationEventSource.addEventListener(eventType, handler);
    }
}

/**
 * Connect to the SSE notifications endpoint for real-time task updates.
 * Automatically reconnects on disconnect with exponential backoff.
 */
export function connectNotifications() {
    // #879: the SSE notification stream is multiplexed — chat consumes
    // task/streaming events for the thinking indicator, Security.init()
    // consumes approval_request / approval_withdrawn for the modal queue
    // (#748).  A host that disables chat but keeps permissions/approval
    // prompts on still needs the stream open, otherwise the approval
    // modal never fires.  Open the connection if EITHER consumer is
    // active; only skip when none of them are.
    const needed = deps().api.hasCapability('chat')
        || deps().api.hasCapability('permissions')
        || deps().api.hasCapability('audit')
        || deps().api.hasCapability('sovereignty');
    if (!needed) return;
    if (notificationEventSource) {
        notificationEventSource.close();
    }

    // EventSource can't send custom headers. Standalone server: pass the
    // bootstrap API key as a query param. OAuth: the session cookie rides
    // automatically. Embedded hosts using a non-API-key auth scheme (e.g.
    // BearerToken) must authenticate /api/agent/notifications/sse via cookie
    // or their own middleware — the host controls that path.
    const apiKey = deps().api.getApiKey();

    try {
        const ssePath = deps().api.buildAgentUrl('/api/agent/notifications/sse');
        const sseUrl = apiKey ? `${ssePath}?api_key=${encodeURIComponent(apiKey)}` : ssePath;
        // Pin aux renders to the agent this stream is for (captured here,
        // not read at handler time — getHostAgent() changes on agent switch).
        notificationAgent = deps().api.getHostAgent();
        notificationEventSource = new EventSource(sseUrl);

        notificationEventSource.addEventListener('connected', (e) => {
            console.log('SSE notifications connected');
            // Reset backoff counter — connection is healthy
            reconnectAttempts = 0;
            // Clear any pending reconnect
            if (notificationReconnectTimeout) {
                clearTimeout(notificationReconnectTimeout);
                notificationReconnectTimeout = null;
            }
        });

        notificationEventSource.addEventListener('task_notification', (e) => {
            try {
                const data = JSON.parse(e.data);
                showTaskNotification(data.message, data.type);
            } catch (err) {
                console.error('Failed to parse task notification:', err);
            }
        });

        // Constitutional honesty signal — Wave 5C of #1048.
        //
        // The event marks the tool boundary, but it should not clear
        // already-visible prose. The in-band sentinel is stripped from
        // the chat stream; prose before and after it remains visible.
        notificationEventSource.addEventListener('revising', (e) => {
            try {
                const data = JSON.parse(e.data);
                const targetRequestId = data && data.request_id;
                if (!targetRequestId) return;
                for (const [agentName, pane] of deps().state.chatPanes) {
                    const paneRequestId = deps().api.getCurrentStreamRequestId(agentName);
                    if (paneRequestId !== targetRequestId) continue;
                    // Already consumed (likely by the in-band path
                    // landing first) — don't re-arm.
                    if (pane.reviseConsumedRequestId === targetRequestId) return;
                    if (!pane.streamingMsgDiv) return;
                    pane.pendingRevise = true;
                    pane.reviseConsumedRequestId = targetRequestId;
                    return;
                }
            } catch (err) {
                console.error('Failed to handle revising event:', err);
            }
        });

        // #1522: an autonomous cognition wake (e.g. an A2A reply
        // resuming an asked question) runs as a background turn — it is
        // NOT driven by sendMessage, so the chat pane never sees its
        // stream. The dispatcher emits `signal_completed` after the
        // turn logs; render the response into the active pane so the
        // open chat shows it live instead of only on a manual refresh.
        notificationEventSource.addEventListener('signal_completed', (e) => {
            try {
                const data = JSON.parse(e.data);
                handleSignalCompleted(data);
            } catch (err) {
                console.error('Failed to handle signal_completed event:', err);
            }
        });

        // #1551: restart/update is an audited deployment primitive. The
        // coordinator emits `restart_status` as it drives a request
        // through its lifecycle (pending → executing → completed, plus
        // deferred/rejected/refused/canceled). Render each as a system/status
        // bubble so the Sovereign sees the request first-class rather
        // than only via the agent's prose.
        notificationEventSource.addEventListener('restart_status', (e) => {
            try {
                const data = JSON.parse(e.data);
                handleRestartStatus(data);
            } catch (err) {
                console.error('Failed to handle restart_status event:', err);
            }
        });

        // #2081: the pairing QR is no longer a live SSE bubble. It rides the
        // turn as a persisted ``channel_link`` typed part (registerCoreParts →
        // channelLinkPartRenderer) that resolves the current QR state on the
        // fly, so it survives refresh in the conversation that asked for it
        // instead of orphaning into an empty pane on SSE reconnect.

        notificationEventSource.addEventListener('ping', () => {
            // Keepalive - no action needed
        });

        // Re-attach every subscriber to this fresh EventSource so subscriptions
        // survive reconnects (the old EventSource is discarded).
        for (const { eventType, handler } of sseSubscribers) {
            notificationEventSource.addEventListener(eventType, handler);
        }

        notificationEventSource.addEventListener('error', (e) => {
            console.warn('SSE notification error, will reconnect...');
            notificationEventSource?.close();
            notificationEventSource = null;
            scheduleReconnect();
        });

        notificationEventSource.onerror = () => {
            // Fallback error handler
            notificationEventSource?.close();
            notificationEventSource = null;
            scheduleReconnect();
        };
    } catch (e) {
        console.error('Failed to connect to SSE notifications:', e);
        scheduleReconnect();
    }
}

/**
 * Schedule a reconnection attempt with exponential backoff.
 *
 * Stops retrying after MAX_RECONNECT_ATTEMPTS consecutive failures so a
 * persistent auth error (e.g. wrong API key) doesn't flood the server with
 * repeated 401 requests. reconnectAttempts is reset to 0 when a connection
 * is established successfully (see 'connected' handler in connectNotifications).
 */
const MAX_RECONNECT_ATTEMPTS = 10;
let reconnectAttempts = 0;
function scheduleReconnect() {
    if (notificationReconnectTimeout) return;

    if (reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
        console.warn(
            `SSE notifications: giving up after ${MAX_RECONNECT_ATTEMPTS} failed attempts. ` +
            'Check that KESTREL_API_KEY matches the running server.'
        );
        return;
    }

    // Exponential backoff: 1s, 2s, 4s, 8s, max 30s
    const delay = Math.min(1000 * Math.pow(2, reconnectAttempts), 30000);
    reconnectAttempts++;

    notificationReconnectTimeout = setTimeout(() => {
        notificationReconnectTimeout = null;
        connectNotifications();
    }, delay);
}

/**
 * Show a task notification in the chat interface.
 *
 * Notifications target the pane of the agent the SSE stream was opened
 * for (`notificationAgent`), NOT whatever pane is mounted now — switch
 * agents mid-turn and the earlier agent's task results must keep landing
 * in its own conversation. That pane is therefore frequently detached,
 * which is why the append below goes through `noteChatAppend` rather than
 * touching the viewport directly. Per-agent notification streams for every
 * loaded agent remain out of scope for the parallel-chat change.
 */
function showTaskNotification(message, type) {
    // Reset reconnect attempts on successful notification
    reconnectAttempts = 0;

    const paneElement = notificationPaneElement();
    if (!paneElement) return;

    // `message` is not local-user authored — it carries A2A peer `sender`
    // identities and task failure text passed straight through from remote
    // submitters (see agent/event_manager.describe_background_task). Escape
    // the copy inserted into the pane HTML; Toast renders its own copy through
    // textContent and must receive the original text to avoid showing entities.
    const safeMessage = deps().escapeHtml(message);

    const div = document.createElement('div');
    div.className = 'message notification-message';

    // Style based on type
    let bgColor, borderColor;
    switch (type) {
        case 'completed':
            bgColor = 'rgba(34, 197, 94, 0.1)';  // green
            borderColor = 'rgba(34, 197, 94, 0.3)';
            break;
        case 'failed':
            bgColor = 'rgba(239, 68, 68, 0.1)';  // red
            borderColor = 'rgba(239, 68, 68, 0.3)';
            break;
        case 'canceled':
            bgColor = 'rgba(245, 158, 11, 0.1)';  // amber
            borderColor = 'rgba(245, 158, 11, 0.3)';
            break;
        default:
            bgColor = 'rgba(59, 130, 246, 0.1)';  // blue
            borderColor = 'rgba(59, 130, 246, 0.3)';
    }

    div.style.cssText = `
        background: ${bgColor};
        border: 1px solid ${borderColor};
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.875rem;
    `;

    div.innerHTML = `
        <div class="notification-content">
            ${safeMessage}
        </div>
    `;

    paneElement.appendChild(div);
    // #2909: the notification stream is pinned to `notificationAgent`, which
    // is NOT necessarily the mounted agent — the bubble above may have landed
    // in a detached pane, whose follow state noteChatAppend records without
    // touching the viewport the reader is actually watching.
    noteChatAppend(paneElement);

    // Also show a Toast notification
    deps().toast.show(message, type === 'failed' ? 'error' : 'info');
}

// Dedupe set for rendered cognition wakes (#1522). EventSource
// reconnects and the dispatcher's startup-replay sweep can redeliver the
// same `signal_completed`; keying on signal_id keeps the pane from
// double-painting one wake.
const renderedWakeSignalIds = new Set();

// #3655: how long to keep asking for a wake's stored reply when it is not
// readable yet. The event can reach the browser before the row it names can
// be read; past the last delay the bubble says it holds a truncated preview.
const WAKE_REPLY_RETRY_DELAYS_MS = [250, 750, 1500];

function waitMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Read a wake's stored reply by its row id, retrying briefly (#3655).
 *
 * Returns the reply text, or null once every attempt has failed. Any failed
 * read is retried: a 404 is the commonest (the row is not readable yet), but
 * a transient error deserves the same short second chance.
 */
async function fetchWakeReply(messageId, agent) {
    for (let attempt = 0; ; attempt++) {
        try {
            const message = await deps().api.getMessage(messageId, agent);
            if (message && message.role === 'assistant'
                && typeof message.content === 'string') {
                return message.content;
            }
        } catch (err) {
            // Not readable yet, or failed: retried below while attempts last.
        }
        if (attempt >= WAKE_REPLY_RETRY_DELAYS_MS.length) return null;
        await waitMs(WAKE_REPLY_RETRY_DELAYS_MS[attempt]);
    }
}

/** Whether ``target`` already shows the stored row ``messageId``. */
function paneShowsMessage(target, messageId) {
    const id = String(messageId);
    return Array.from(target.children || []).some(
        (child) => child.dataset && child.dataset.messageId === id);
}

/**
 * Fill a wake bubble whose event summary is not the whole reply (#3655).
 *
 * The summary is shown as a labelled preview, never as the reply. When the
 * event names the stored row, the full reply replaces it; otherwise, or when
 * the row cannot be read, the label stays and offers to load the message.
 */
async function resolveWakeReply(wake) {
    const { div, contentDiv, notice, messageId, agent, sessionId, target } = wake;
    notice.innerHTML = '';
    const label = document.createElement('span');
    notice.appendChild(label);

    if (messageId != null) {
        label.textContent = 'Truncated preview. Loading the full reply…';
        const full = await fetchWakeReply(messageId, agent);
        if (full !== null) {
            div.dataset.messageId = String(messageId);
            contentDiv.classList.remove('signal-wake-preview');
            await finalizeAgentContent(contentDiv, full);
            notice.remove();
            noteChatAppend(target);
            return;
        }
        label.textContent = 'Truncated preview. The full reply could not be loaded.';
    } else if (sessionId) {
        label.textContent = 'Truncated preview. The full reply is in this conversation.';
    } else {
        label.textContent = 'Truncated preview. The full reply is not available here.';
        return;
    }

    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'signal-wake-load-full';
    button.textContent = 'Load full message';
    button.addEventListener('click', () => {
        if (messageId != null) {
            resolveWakeReply(wake);
        } else if (typeof window !== 'undefined'
            && typeof window.loadConversation === 'function') {
            // No row to read by id: reload the conversation the reply was
            // stored in, which replaces this bubble with the transcript.
            window.loadConversation(sessionId, { force: true, expectedAgent: agent });
        }
    });
    notice.appendChild(button);
}

/**
 * Render an autonomous cognition wake into the active chat pane (#1522).
 *
 * A non-user-prompt turn — an A2A reply resuming an asked question, a
 * scheduled wake, etc. — runs in the dispatcher background and never
 * streams through the chat composer, so the open chat would otherwise
 * stay blank until a manual refresh re-loaded history. The dispatcher
 * emits `signal_completed` after the turn logs; this handler appends the
 * agent's response to the visible pane in real time.
 *
 * Scope is deliberately narrow:
 *   - `visibility === 'user_visible'` — INTERNAL/ADMIN signals stay off
 *     the chat stream.
 *   - `mode === 'cognition'` — only agent turns render as chat messages;
 *     ACTION-mode side effects don't.
 *   - non-empty `result_summary` — metadata-only emits have nothing to
 *     paint (the body lives in chat history instead).
 *   - `session_id` matches the destination pane's conversation, when the
 *     wake declares one (#2877).
 *
 * The notifications SSE stream is pinned to the selected agent (same as
 * task notifications), so the agent's pane is the correct destination.
 * That is not sufficient on its own: a wake bound to an originating chat
 * session (#2877 routes a Talon job completion back into the session that
 * dispatched it, as #1809 does for restarts) persists into THAT
 * conversation, and the pane may have been switched to another one while
 * the job ran. Painting it there would show the reader a turn that is not
 * in the transcript they are looking at — and that reappears in the other
 * conversation on reload. A session-less wake (unattended cron/CLI work)
 * still renders into the pane, the pre-#2877 behavior; so does one that
 * arrives before the pane has bound a conversation.
 *
 * `result_summary` is capped (#3655): 2 KB on the event, less for sources
 * that shorten it themselves. Only a summary the dispatcher marks
 * `result_summary_complete` is rendered as the reply. Any other is shown as
 * a labelled preview while the full reply loads from the stored row the
 * event names (`reply_message_id`). A pane that already shows that row
 * (history loaded after the reply was stored) gets no second copy.
 */
export async function handleSignalCompleted(payload) {
    if (!payload || typeof payload !== 'object') return;
    if (payload.visibility !== 'user_visible') return;
    if (payload.mode !== 'cognition') return;
    const body = payload.result_summary;
    if (!body) return;

    // The agent whose stream announced this wake, captured before the first
    // await. Switching agents while the bubble renders reconnects the stream
    // and rebinds `notificationAgent`; the reply must still be read from the
    // agent that wrote it, since another agent's database can hold a
    // different message under the same id (#3655).
    const wakeAgent = notificationAgent;
    const paneObject = notificationPaneObject(wakeAgent);
    const paneSession = (paneObject && paneObject.sessionId) || null;
    const wakeSession = payload.session_id || null;
    if (wakeSession && paneSession && wakeSession !== paneSession) return;

    const sigId = payload.signal_id;
    if (sigId) {
        if (renderedWakeSignalIds.has(sigId)) return;
        renderedWakeSignalIds.add(sigId);
    }

    const target = (paneObject && paneObject.element) || notificationPaneElement(wakeAgent);
    if (!target) return;

    const messageId = payload.reply_message_id ?? null;
    if (messageId != null && paneShowsMessage(target, messageId)) return;

    const div = document.createElement('div');
    div.className = 'message agent-message signal-wake-message';

    const attribution = document.createElement('div');
    attribution.className = 'signal-wake-attribution';
    const source = String(payload.source || 'signal');
    const caller = payload.caller ? ` · ${payload.caller}` : '';
    attribution.innerHTML =
        `${deps().kicon('bird')} <span>Autonomous wake (${deps().escapeHtml(source)}${deps().escapeHtml(caller)})</span>`;
    div.appendChild(attribution);

    const complete = payload.result_summary_complete === true;
    let notice = null;
    if (!complete) {
        notice = document.createElement('div');
        notice.className = 'signal-wake-truncation';
        div.appendChild(notice);
    }

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    if (!complete) contentDiv.classList.add('signal-wake-preview');
    await finalizeAgentContent(contentDiv, String(body));
    div.appendChild(contentDiv);
    if (complete && messageId != null) div.dataset.messageId = String(messageId);

    target.appendChild(div);

    noteChatAppend(target);

    if (!complete) {
        await resolveWakeReply({
            div,
            contentDiv,
            notice,
            messageId,
            agent: wakeAgent,
            sessionId: wakeSession,
            target,
        });
    }
}

/**
 * Render a persisted autonomous wake or operator notice with attribution and
 * expandable audit details. The history API projects operator fallbacks with
 * the operator_notice role, using trusted storage metadata.
 *
 * Pass the history pane, or omit it to use the currently mounted pane.
 */
export function renderHistoryNotice(msg, target = null) {
    if (!target) {
        const visibleAgent = state.mountedChatAgent;
        const visiblePane = visibleAgent === undefined
            ? null : state.chatPanes.get(visibleAgent);
        target = visiblePane
            ? visiblePane.element : document.getElementById('chat-container');
    }
    if (!target) return;

    const isOperatorNotice = msg.role === 'operator_notice';
    const wake = msg.metadata?.signal_wake || {};
    const operatorSources = msg.metadata?.operator_signal_sources;
    const source = isOperatorNotice && Array.isArray(operatorSources)
        ? operatorSources.join(', ') : '';

    const div = document.createElement('div');
    div.className = isOperatorNotice
        ? 'message operator-notice-message signal-wake-message'
        : 'message agent-message signal-wake-message';
    if (msg.id) div.dataset.messageId = msg.id;

    if (msg.id) {
        div.appendChild(buildMessageKebab(msg, div, deps().api));
    }

    const attribution = document.createElement('div');
    attribution.className = 'signal-wake-attribution';
    const label = document.createElement('span');
    label.textContent = isOperatorNotice
        ? (source ? `Operator notice · ${source}` : 'Operator notice')
        : `🐦 Autonomous wake (${wake.source || 'signal'})`;
    attribution.appendChild(label);
    div.appendChild(attribution);

    // The raw wake prompt stays available for audit, collapsed by default.
    const isEncrypted = msg.encrypted && !state.showDecrypted;
    if (!isEncrypted && msg.content) {
        const details = document.createElement('details');
        details.className = 'signal-wake-details';
        const summary = document.createElement('summary');
        summary.textContent = isOperatorNotice ? 'Show notice' : 'wake context';
        details.appendChild(summary);
        const pre = document.createElement('div');
        pre.className = 'message-content signal-wake-prompt';
        pre.textContent = String(msg.content);
        details.appendChild(pre);
        div.appendChild(details);
    }

    target.appendChild(div);
    return div;
}

// State → accent colour for the restart-status bubble's left border.
const RESTART_STATE_ACCENTS = {
    pending: 'rgba(59, 130, 246, 0.8)',    // blue — filed / deferred
    escalated: 'rgba(239, 68, 68, 0.95)',  // red — busy bound overridden
    updating: 'rgba(168, 85, 247, 0.8)',   // purple — update profile running
    executing: 'rgba(245, 158, 11, 0.9)',  // amber — restart dispatched
    completed: 'rgba(34, 197, 94, 0.9)',   // green — landed
    rejected: 'rgba(239, 68, 68, 0.9)',    // red — terminal reject
    refused: 'rgba(239, 68, 68, 0.9)',     // red — would boot into Safe Mode
    canceled: 'rgba(245, 158, 11, 0.8)',   // amber — canceled by agent
};

/**
 * Stream-boundary interrupt (#1560, generalized #1914): seal the pane's
 * in-flight assistant bubble at its CURRENT content so a non-prose element
 * (restart-status bubble, typed component part) can land below it in
 * chronological order, then null the streaming pointer so the streaming loop
 * opens a fresh bubble for any subsequent chunk.
 *
 * Without this the interrupting element appears below the live bubble while
 * the agent's text keeps filling the bubble above — making the bubble above
 * look chronologically later than the one below.
 */
function sealStreamingBubble(paneObj) {
    if (!paneObj || !paneObj.streamingMsgDiv) return;
    try {
        const live = paneObj.streamingMsgDiv;
        const rawLen = Number(paneObj.streamRawContentLength) || 0;
        const baseline = paneObj.streamBaseline || 0;
        // #1914: a bubble can hold tool cards with no prose (``rawLen`` doesn't
        // advance for tool-only packets). Treat it as blank ONLY when it has
        // neither prose nor tool cards — otherwise removing it would drop the
        // tool card for the common ``tool done → PART → answer`` ordering.
        const toolCardsInBubble =
            (paneObj.toolEvents || []).length - (paneObj.toolEventsBaseline || 0);
        if (rawLen <= baseline && toolCardsInBubble <= 0) {
            // Boundary hit during the no-content preamble — the bubble was
            // just allocated and nothing (prose or card) was written into it.
            // Removing it (rather than finalizing) avoids a blank assistant
            // bubble sitting above the interrupting element.
            live.remove();
        } else {
            const contentDiv = live.querySelector('.message-content');
            if (contentDiv) contentDiv.classList.remove('streaming');
            // Use the RAW cumulative content length the streaming loop
            // publishes, not the rendered ``textContent.length`` — markdown /
            // code fences / thinking bubbles make the rendered length diverge
            // from the raw string, which would corrupt
            // ``fullContent.slice(streamBaseline)`` on the next chunk write.
            paneObj.streamBaseline = rawLen;
        }
        // #1659: tool cards already rendered in the sealed bubble belong to it —
        // snapshot the count so the post-boundary bubble only renders tool
        // events that arrive AFTER here. Index-based (not pos-based) so a
        // tool-only packet, which doesn't advance the content length, can't
        // collide with the baseline and re-render an already-shown card.
        paneObj.toolEventsBaseline = (paneObj.toolEvents || []).length;
        paneObj.streamingMsgDiv = null;
    } catch (err) {
        console.warn('sealStreamingBubble: stream-boundary finalize failed', err);
    }
}

/**
 * Render each typed component part (#1914) emitted in a packet as its own
 * agent bubble, in stream order. Seals the in-flight prose bubble first so the
 * component lands chronologically below it; the next prose chunk opens a fresh
 * bubble (``sealStreamingBubble`` nulls ``streamingMsgDiv``). Delegates the
 * markup to the registered renderer for ``part.type`` via ``appendMessagePart``
 * (which already isolates a throwing renderer and falls back to escaped text).
 */
function flushStreamParts(paneObj, parts) {
    if (!paneObj || !Array.isArray(parts)) return;
    for (const part of parts) {
        if (!part || typeof part.type !== 'string') continue;
        sealStreamingBubble(paneObj);
        try {
            appendMessagePart(part.type, part.data, paneObj.element);
        } catch (err) {
            console.error('flushStreamParts: appendMessagePart failed', err);
        }
    }
}

/**
 * Render a restart/update lifecycle event as a chat-visible system
 * bubble (#1551).
 *
 * A restart is an audited deployment primitive; the Sovereign needs
 * first-class evidence it was requested and where it stands, rather
 * than trusting the agent's prose. The coordinator emits one
 * `restart_status` event per lifecycle transition; this paints each
 * into the active pane with the request id, requesting agent,
 * operation, target ref/profile, policy/urgency, current state, and
 * any deferral reason.
 */
export function handleRestartStatus(payload, targetEl = null) {
    if (!payload || typeof payload !== 'object') return;
    const requestId = String(payload.request_id || '');
    if (!requestId) return;

    // Resolve both the pane element (where the bubble lands) and the
    // pane object (so we can detect an active assistant stream and
    // interrupt it cleanly — #1560 stream-boundary). When ``targetEl``
    // is supplied (chat-history reload repainting the trail, #1816) it
    // pins the bubble to that conversation's pane and there is no live
    // stream to interrupt, so the pane object is skipped.
    const paneObj = targetEl ? null : notificationPaneObject();
    const target = targetEl || (paneObj ? paneObj.element : resolvePaneElement());
    if (!target) return;

    const state = String(payload.status || 'pending');

    // Stable dedupe key from #1562. Format ``{request_id}:{state}``.
    // The backend always populates ``dedupe_signature``; the fallback
    // is for legacy/test payloads that pre-date the field. Volatile
    // fields like ``deferral_reason`` (age text changing every cron
    // poll after #1558) are intentionally excluded so the same
    // (request, state) pair updates one bubble in place instead of
    // spawning duplicates (the 7f9ee2dab18b 3-bubbles-for-1-row case).
    const dedupeSig = String(
        payload.dedupe_signature || `${requestId}:${state}`,
    );

    // Find-or-update: if a bubble for this exact (request, state)
    // already exists, repaint its body inline so the latest
    // ``deferral_reason`` / ``status_reason`` are visible without
    // a new DOM row appearing. Genuine state transitions carry a
    // different signature and still produce a fresh bubble below.
    const existing = target.querySelector(
        `.restart-status-message[data-dedupe-signature="${
            cssAttrEscape(dedupeSig)
        }"]`,
    );
    if (existing) {
        renderRestartStatusBody(existing, payload);
        return;
    }

    // Stream-boundary interrupt (#1560): if an assistant stream is
    // currently writing into the pane, finalize the in-flight bubble
    // at its CURRENT content so the upcoming status bubble lands in
    // chronological order, then null the streaming pointer so the
    // streaming loop opens a fresh bubble below the status on its
    // next chunk. Without this the status appears below the live
    // bubble while the agent's text continues filling the bubble
    // above — making the bubble above look chronologically later
    // than the bubble below.
    sealStreamingBubble(paneObj);

    const div = document.createElement('div');
    div.className = 'message restart-status-message';
    div.dataset.requestId = requestId;
    div.dataset.state = state;
    div.dataset.dedupeSignature = dedupeSig;
    // Keep the legacy ``data-status-sig`` attr for any external CSS
    // / tests that still inspect it; it now equals ``dedupe-signature``.
    div.dataset.statusSig = dedupeSig;
    const accent = RESTART_STATE_ACCENTS[state] || RESTART_STATE_ACCENTS.pending;
    div.style.borderLeftColor = accent;
    renderRestartStatusBody(div, payload);
    target.appendChild(div);
    // #2909: `target` is the notification agent's pane (possibly detached)
    // or an explicit `targetEl` from a history repaint — neither is
    // necessarily what the reader is looking at, which is exactly the
    // discrimination noteChatAppend makes.
    noteChatAppend(target);
}



/**
 * Render the body (header + rows) of a restart_status bubble. Used
 * both on initial create and on in-place update — calling it again
 * on the same div repaints the bubble's body without moving it,
 * which is how same-(request, state) dedupe surfaces a fresh
 * ``deferral_reason`` to the user (#1560).
 */
function renderRestartStatusBody(div, payload) {
    const requestId = String(payload.request_id || div.dataset.requestId || '');
    const state = String(payload.status || div.dataset.state || 'pending');
    const deferralReason = String(payload.deferral_reason || '');
    const statusReason = String(payload.status_reason || '');
    const isUpdate = String(payload.operation || '') === 'update_then_restart';
    const shortId = requestId.length > 12 ? requestId.slice(0, 12) : requestId;

    const rows = [];
    const operationLabel = isUpdate ? 'update + restart' : 'restart';
    rows.push(['Operation', operationLabel]);
    if (isUpdate) {
        if (payload.update_profile) rows.push(['Profile', String(payload.update_profile)]);
        if (payload.target_ref) rows.push(['Target ref', String(payload.target_ref)]);
    }
    rows.push(['Policy / urgency',
        `${String(payload.policy || '—')} · ${String(payload.urgency || '—')}`]);
    const requestedByName = String(payload.requested_by_agent_name || '').trim();
    const requestedByAgent = String(payload.requested_by_agent || '').trim();
    if (requestedByName || requestedByAgent) {
        rows.push(['Requested by', requestedByName || requestedByAgent]);
    }
    if (payload.reason) rows.push(['Reason', String(payload.reason)]);
    const rawRequestAge = payload.request_age_seconds;
    const requestAge = Number(rawRequestAge);
    if (rawRequestAge !== null && rawRequestAge !== undefined
        && Number.isFinite(requestAge) && requestAge >= 0) {
        rows.push(['Request age', `${Math.round(requestAge)}s`]);
    }
    const rawDeferralAge = payload.deferral_age_seconds;
    const deferralAge = Number(rawDeferralAge);
    if (rawDeferralAge !== null && rawDeferralAge !== undefined
        && Number.isFinite(deferralAge) && deferralAge >= 0) {
        rows.push(['Continuous deferral', `${Math.round(deferralAge)}s`]);
    }
    const blocker = payload.blocker && typeof payload.blocker === 'object'
        ? payload.blocker : null;
    if (blocker) {
        if (blocker.kind) rows.push(['Blocker kind', String(blocker.kind)]);
        if (blocker.count !== null && blocker.count !== undefined) {
            rows.push(['Blocker count', String(blocker.count)]);
        }
        const rawOldestAge = blocker.oldest_age_seconds;
        const oldestAge = Number(rawOldestAge);
        if (rawOldestAge !== null && rawOldestAge !== undefined
            && Number.isFinite(oldestAge) && oldestAge >= 0) {
            rows.push(['Blocker oldest', `${Math.round(oldestAge)}s`]);
        }
    }
    if (payload.escalated) rows.push(['Escalation', 'busy deferral bound reached']);
    if (deferralReason) rows.push(['Deferred', deferralReason]);
    else if (statusReason) rows.push(['Detail', statusReason]);

    const detailRows = rows.map(([k, v]) =>
        `<div class="restart-status-row">` +
        `<span class="restart-status-key">${deps().escapeHtml(k)}</span>` +
        `<span class="restart-status-val">${deps().escapeHtml(v)}</span></div>`
    ).join('');

    div.innerHTML =
        `<div class="restart-status-header">` +
        `${deps().kicon('refresh')} ` +
        `<span class="restart-status-title">Restart request ${deps().escapeHtml(shortId)}</span>` +
        `<span class="restart-status-state restart-status-state-${deps().escapeHtml(state)}">` +
        `${deps().escapeHtml(state)}</span></div>` +
        `<div class="restart-status-body">${detailRows}</div>`;
}


/**
 * Resolve the chat pane *object* (not just the element) so callers
 * can inspect / mutate streaming state. Mirrors ``resolvePaneElement``
 * but returns the full pane record.
 */
function resolvePaneObject() {
    if (deps().state.mountedChatAgent === undefined) return null;
    return deps().state.chatPanes.get(deps().state.mountedChatAgent) || null;
}


/**
 * Minimal CSS-attribute-selector escaper: doubles internal quotes
 * and backslashes so the dedupe_signature (which can include ``:``
 * but is otherwise safe) survives interpolation into a
 * ``[data-dedupe-signature="…"]`` selector. The signature shape is
 * ``{uuid4-hex}:{state}`` — no quotes or backslashes are possible.
 * This guard exists so a future format change cannot silently break
 * the dedupe lookup or open an injection vector.
 */
function cssAttrEscape(value) {
    return String(value).replace(/(["\\])/g, '\\$1');
}

/**
 * Disconnect SSE notifications (call when leaving page).
 */
export function disconnectNotifications() {
    if (notificationReconnectTimeout) {
        clearTimeout(notificationReconnectTimeout);
        notificationReconnectTimeout = null;
    }
    if (notificationEventSource) {
        notificationEventSource.close();
        notificationEventSource = null;
    }
}

// ============================================================================
// Thinking Indicator
// ============================================================================

/**
 * Refresh the thinking indicator + input/send disable state from
 * `state.waitingAgents`. Only the *currently selected* agent's status
 * controls the visible UI — that way switching to Agent B while Agent A
 * is mid-stream doesn't make B's input look busy. Call this whenever
 * the waiting set changes OR the selected agent changes.
 */
export function updateThinkingIndicator() {
    const current = deps().api.getHostAgent();
    const busy = isAgentBusy(current);
    if (thinkingIndicator) {
        thinkingIndicator.style.display = busy ? 'flex' : 'none';
        // Drive the one-word status from the visible agent's current
        // stream phase (set on the pane by the streaming loop). Falls
        // back to the generic "Thinking…" when no phase is recorded yet.
        if (busy) {
            const pane = deps().state.chatPanes.get(current);
            applyThinkingStatusWord((pane && pane.statusPhase) || 'thinking');
        }
    }
    // #1255: composer stays editable while the agent is streaming.
    // Hitting Enter mid-stream is the universal interrupt pattern
    // (ChatGPT, Claude.ai, Cursor); sendMessage detects the busy
    // state and routes through stopAgent before dispatching the new
    // turn. The disable lines that used to live here forced the user
    // to click Stop, wait, then start typing — an extra click and a
    // state transition for what is by far the most common path of
    // "I'd like to redirect mid-answer."
}

/**
 * Toggle the per-agent thinking pulse + per-agent stop control on a
 * sidebar agent row. Driven by `state.waitingAgents`. Called from
 * sendMessage start / finally / catch so the dot lights up while the
 * agent has work in flight, even when a different agent is visible.
 *
 * Selector matches the shared card shell rendered by mountAgentList(), whether
 * the host uses the default console row or an adopted companion renderer.
 * No-op if the card hasn't been rendered yet (early init).
 */
export function refreshAgentThinkingDot(agentName) {
    if (typeof document === 'undefined') return;
    const row = document.querySelector(`.agent-card[data-agent-name="${CSS.escape(String(agentName))}"]`);
    if (!row) return;
    const busy = isAgentBusy(agentName);
    row.classList.toggle('agent-thinking', busy);
}

// ============================================================================
// Stop Request
// ============================================================================

/**
 * Stop the currently-visible agent's streaming request. Wired to the
 * chat-pane Stop button. Use stopAgent(name) for the per-agent stop
 * control rendered in the sidebar agent list.
 */
async function stopRequest() {
    return stopAgent(deps().api.getHostAgent());
}

function hasTerminalStopReceipt(error) {
    const details = error?.body?.error?.details;
    return Array.isArray(details) && details.some((outcome) => (
        outcome
        && typeof outcome === 'object'
        && typeof outcome.receipt_id === 'string'
        && outcome.receipt_id.length > 0
    ));
}

function stopFailureRequiresFreshOperation(error) {
    if (hasTerminalStopReceipt(error)) return true;
    const canonicalError = error?.body?.error;
    if (canonicalError?.code !== 'stop_not_confirmed') return false;
    const details = canonicalError.details;
    return Array.isArray(details) && details.some((outcome) => (
        outcome
        && typeof outcome === 'object'
        && !outcome.receipt_id
        && (
            outcome.detail === (
                'Cancellation may have completed, but its durable '
                + 'Stop receipt could not be persisted'
            )
            || outcome.detail === 'An exact Stop operation is already in progress'
            || outcome.detail === 'Stop operation identity conflicts with durable evidence'
        )
    ));
}

/**
 * Stop a specific agent's in-flight stream. Aborts client-side via
 * the per-agent AbortController, and tells the server to halt by
 * routing the /stop POST to that agent's endpoint (NOT the currently-
 * selected agent's, which is what the un-overloaded deps().api.stop would do).
 *
 * Exposed so the sidebar agent list can render a per-agent stop
 * affordance — clicking "Stop A" while viewing B must reach A's
 * backend, not B's.
 */
export async function stopAgentDetailed(agentName) {
    // #1257: Stop = stop everything. Clear any queued follow-up
    // SYNCHRONOUSLY, before the abort and before the awaited /stop
    // POST. This must precede every await: if `deps().api.stop()` is slow,
    // the in-flight turn's stream can complete (normally — e.g. no
    // abort controller was registered yet, so `wasAborted` stays
    // false) and reach its `finally` with `pane.queuedMessage` still
    // set, dispatching the message the user just cancelled. Clearing
    // first closes that window — by the time any other async context
    // runs, the queue is already gone. The finally's `!wasAborted`
    // guard is a redundant second layer, not the primary one. (The
    // queued chip's own × cancels ONLY the queued message while
    // letting the turn run; that path is in renderQueuedChip.) Use
    // the map directly so we don't conjure a pane for an agent that
    // never had one.
    const requestId = fenceLocalAgentStop(agentName);
    const retainedRequestIds = unconfirmedStopRequestIds();
    const retainedCorrelationIds = unconfirmedStopCorrelationIds();
    let correlationId = retainedCorrelationIds.get(agentName) || null;
    if (!correlationId) {
        correlationId = newChatRequestId();
        retainedCorrelationIds.set(agentName, correlationId);
    }
    let response = null;
    let stopOutcomes = [];
    try {
        // Pass agentName explicitly so the stop POST hits this agent's
        // endpoint regardless of which agent is currently selected.
        response = await deps().api.stop(
            requestId,
            agentName,
            correlationId,
        );
        stopOutcomes = Array.isArray(response?.stop_outcomes)
            ? response.stop_outcomes
            : [];
        const confirmed = response?.success === true
            && stopOutcomes.length > 0
            && stopOutcomes.every(
                (outcome) => outcome?.disposition === 'stopped'
                    || outcome?.disposition === 'already_complete'
            );
        if (!confirmed) {
            console.error(`Cooperative Stop was not confirmed on ${agentName}`);
            refreshAgentThinkingDot(agentName);
            if (agentName === deps().api.getHostAgent()) {
                updateThinkingIndicator();
            }
            return {
                confirmed: false,
                outcomes: stopOutcomes.length > 0
                    ? stopOutcomes
                    : [{
                        resolved_target: agentName,
                        disposition: 'unreachable',
                        detail: 'Cooperative Stop returned no target outcome',
                    }],
                response,
            };
        }
    } catch (e) {
        console.error(`Error stopping request on ${agentName}:`, e);
        // A receipt-bearing failure is definitive and immutable for this
        // operation ID. Retain the exact request address, but let the next
        // reconciliation allocate a fresh operation so it can observe that
        // the old turn subsequently completed. Transport/malformed failures
        // remain ambiguous and must replay the original durable operation.
        if (stopFailureRequiresFreshOperation(e)) {
            retainedCorrelationIds.delete(agentName);
        }
        refreshAgentThinkingDot(agentName);
        if (agentName === deps().api.getHostAgent()) {
            updateThinkingIndicator();
        }
        const typedErrorOutcomes = Array.isArray(e?.body?.error?.details)
            ? e.body.error.details.filter((outcome) => (
                outcome && typeof outcome === 'object'
                && (outcome.disposition === 'refused'
                    || outcome.disposition === 'unreachable')
            ))
            : [];
        return {
            confirmed: false,
            outcomes: typedErrorOutcomes.length > 0
                ? typedErrorOutcomes
                : [{
                    resolved_target: agentName,
                    disposition: 'unreachable',
                    detail: e && e.message ? e.message : 'Cooperative Stop request failed',
                }],
            error: e,
        };
    }

    unconfirmedStopAgents().delete(agentName);
    retainedRequestIds.delete(agentName);
    retainedCorrelationIds.delete(agentName);
    deps().api.completeCurrentStreamRequestId(agentName, requestId);
    deps().state.waitingAgents.delete(agentName);
    refreshAgentThinkingDot(agentName);
    if (agentName === deps().api.getHostAgent()) {
        updateThinkingIndicator();
    }
    return {
        confirmed: true,
        outcomes: stopOutcomes,
        response,
    };
}

/**
 * Backward-compatible boolean Stop result for chat interrupt/queue callers.
 * Card surfaces use stopAgentDetailed() so typed partial outcomes stay visible.
 */
export async function stopAgent(agentName) {
    const result = await stopAgentDetailed(agentName);
    return result.confirmed;
}

/**
 * Fence browser-owned work for one agent before cooperative Stop can yield.
 * This performs no HTTP request and never touches process lifecycle.
 */
function fenceLocalAgentStop(agentName) {
    const pane = deps().state.chatPanes.get(agentName);
    if (pane) {
        pane.queuedMessage = null;
        pane.queuedHostStopGeneration = null;
        clearQueuedChip(pane);
    }

    // The server-side turn may outlive the locally aborted response stream.
    // Set this before abort() so the prior stream's microtask/finally cannot
    // erase the only guard against opening an overlapping backend turn.
    unconfirmedStopAgents().add(agentName);
    refreshAgentThinkingDot(agentName);
    if (agentName === deps().api.getHostAgent()) {
        updateThinkingIndicator();
    }

    const abortController = deps().api.getStreamAbortController(agentName);
    if (abortController) {
        try { abortController.abort(); } catch (_) { /* noop */ }
    }

    const retainedRequestIds = unconfirmedStopRequestIds();
    let requestId = retainedRequestIds.get(agentName) || null;
    if (!requestId) {
        requestId = deps().api.getCurrentStreamRequestId(agentName);
        if (requestId) retainedRequestIds.set(agentName, requestId);
    }
    return requestId;
}

/**
 * Fence every browser-owned stream and queued follow-up before Host Stop.
 * Returns a settlement hook for the component to call with typed outcomes.
 */
export function prepareHostStop(items = []) {
    const currentState = deps().state;
    // Invalidate every send that started before the host fence. Those sends may
    // currently be awaiting an attachment upload or a per-agent Stop and have
    // not yet published a request for the host snapshot to observe.
    currentState.hostStopGeneration = hostStopGeneration() + 1;
    const localNames = new Set([
        ...currentState.waitingAgents,
        ...unconfirmedStopAgents(),
    ]);
    const stopGeneration = currentState.hostStopGeneration;
    const fencedRequestIds = new Map();

    // A queue belongs to the work being stopped even if its stream has already
    // left waitingAgents during the same event-loop turn. Clear all pane queues
    // before the host request is allowed to yield.
    for (const pane of currentState.chatPanes.values()) {
        pane.queuedMessage = null;
        pane.queuedHostStopGeneration = null;
        clearQueuedChip(pane);
    }
    for (const name of localNames) {
        fencedRequestIds.set(name, fenceLocalAgentStop(name));
    }

    const addressToName = new Map();
    for (const item of Array.isArray(items) ? items : []) {
        if (!item || typeof item.name !== 'string' || !item.name) continue;
        const localKey = localNames.has(item.name)
            ? item.name
            : (localNames.size === 1 && localNames.has(null) ? null : item.name);
        for (const address of [
            item.name,
            item.id,
            item.raw && item.raw.id,
            item.raw && item.raw.did,
            item.raw && item.raw.routing_name,
        ]) {
            if (typeof address === 'string' && address) {
                addressToName.set(address, localKey);
            }
        }
    }

    return (response, _error, expectedCorrelationId = null) => {
        const evidence = validateHostStopEnvelope(response, expectedCorrelationId);
        const outcomes = evidence ? evidence.outcomes : [];
        const correlationId = evidence ? evidence.correlationId : null;
        const confirmedNames = new Set();
        for (const outcome of outcomes) {
            if (!['stopped', 'already_complete'].includes(outcome.disposition)) {
                continue;
            }
            for (const address of [outcome.agent_id, outcome.resolved_target]) {
                if (addressToName.has(address)) {
                    confirmedNames.add(addressToName.get(address));
                }
            }
        }
        const retainedRequestIds = unconfirmedStopRequestIds();
        const retainedCorrelationIds = unconfirmedStopCorrelationIds();
        for (const name of localNames) {
            // A host receipt belongs to the browser fence that created this
            // settlement hook, not to every later turn sharing the same agent
            // name. A per-agent reconciliation can release the old fence and
            // start a new turn while Host Stop is still waiting on another
            // target; a second Host Stop can likewise supersede this one.
            const stillOwnsFence = hostStopGeneration() === stopGeneration
                && unconfirmedStopAgents().has(name)
                && (retainedRequestIds.get(name) ?? null) === fencedRequestIds.get(name);
            if (confirmedNames.has(name) && stillOwnsFence) {
                unconfirmedStopAgents().delete(name);
                retainedRequestIds.delete(name);
                retainedCorrelationIds.delete(name);
                currentState.waitingAgents.delete(name);
            }
            refreshAgentThinkingDot(name);
        }
        updateThinkingIndicator();
    };
}

/**
 * Mint a session id for a pane that is about to send without one (#3654).
 *
 * The same spelling the server mints (`new_session_id`: a UUID4), so the id is
 * one the store files and indexes like any other. `randomUUID` exists only in
 * a secure context; a console served over plain http on a LAN address has
 * `getRandomValues` but not `randomUUID`, so the v4 layout is built from it.
 */
export function mintChatSessionId() {
    const cryptoApi = globalThis.crypto;
    if (typeof cryptoApi?.randomUUID === 'function') {
        return cryptoApi.randomUUID();
    }
    const bytes = cryptoApi.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function newChatRequestId() {
    const randomUuid = globalThis.crypto?.randomUUID;
    if (typeof randomUuid === 'function') {
        return randomUuid.call(globalThis.crypto);
    }
    // Cancellation identity is uniqueness, not a secret. The timestamp and
    // two independent random components keep legacy browsers turn-addressable
    // without introducing a dependency on response headers.
    return `ui-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}-${Math.random().toString(36).slice(2)}`;
}

// ============================================================================
// Queue Mode (#1257)
// ============================================================================

const QUEUED_CHIP_CLASS = 'queued-message-chip';

/**
 * Render (or replace) the pending-queued-message chip at the bottom of
 * an agent's pane. Queue mode holds exactly ONE pending message; a
 * re-Enter replaces the chip so the user always sees precisely what
 * will be sent when the in-flight turn finishes. The chip lives in
 * pane.element (like message bubbles) so it travels with the pane
 * across agent switches and shows when the user returns.
 */
function renderQueuedChip(pane, agentName, text) {
    clearQueuedChip(pane);
    if (!pane || !pane.element) return;
    const chip = document.createElement('div');
    chip.className = QUEUED_CHIP_CLASS;
    const label = document.createElement('span');
    label.className = 'queued-message-text';
    label.textContent = text;
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'queued-message-cancel';
    cancel.title = 'Cancel queued message';
    cancel.textContent = '×';  // ×
    // Cancel ONLY the queued message — the in-flight turn keeps
    // running. (The big Stop button cancels both; see stopAgent.)
    cancel.addEventListener('click', () => {
        pane.queuedMessage = null;
        pane.queuedHostStopGeneration = null;
        clearQueuedChip(pane);
    });
    chip.appendChild(label);
    chip.appendChild(cancel);
    pane.element.appendChild(chip);
    // Scroll the real viewport, not pane.element: `.chat-container-pane`
    // is `display: contents` so it has no scroll box. Mirror the
    // addMessage/updateStreamingMessage pattern — a chip queued for a
    // backgrounded agent must not yank the visible pane. The chip is the
    // user's OWN follow-up, so it forces (#2909): the user just acted, put
    // them where the action landed — or, for a detached pane, make sure it
    // is at that action when they return to it.
    noteChatAppend(pane.element, { force: true });
}

/** Remove the queued-message chip from a pane, if present. */
function clearQueuedChip(pane) {
    if (!pane || !pane.element) return;
    const existing = pane.element.querySelector('.' + QUEUED_CHIP_CLASS);
    if (existing) existing.remove();
}

/**
 * Reflect the mounted agent's composerMode on the toggle button.
 * Mode is per-pane (like session), so the control always shows the
 * VISIBLE agent's mode — called on init and on every pane mount.
 */
export function updateComposerModeToggle() {
    if (!composerModeToggle) return;
    const current = deps().api.getHostAgent();
    const pane = deps().state.chatPanes.get(current);
    const mode = (pane && pane.composerMode) || 'interrupt';
    composerModeToggle.dataset.mode = mode;
    composerModeToggle.textContent = mode === 'queue' ? 'Queue' : 'Interrupt';
    composerModeToggle.title = mode === 'queue'
        ? 'Send-while-busy: queue this message and send it when the agent finishes. Click to switch to Interrupt.'
        : 'Send-while-busy: stop the current turn and send now. Click to switch to Queue.';
}

/** Toggle the mounted agent's send-while-busy mode (per-pane). */
function toggleComposerMode() {
    const pane = deps().getOrCreateChatPane(deps().api.getHostAgent());
    pane.composerMode = pane.composerMode === 'queue' ? 'interrupt' : 'queue';
    updateComposerModeToggle();
}

// ============================================================================
// Send Message
// ============================================================================

/**
 * Dispatch a chat turn.
 *
 * Normal call (Enter / Send click): reads the composer textarea and
 * the currently-mounted host agent.
 *
 * #1257 queued re-dispatch: the completing turn's finally calls
 * ``sendMessage(queuedText, originalAgent)`` so the queued message
 * lands against the agent it was queued for — NOT whatever agent the
 * user happens to be viewing when the prior turn finishes. Without
 * the explicit agent, an agent switch between queueing and dispatch
 * would misroute the message.
 */
export async function sendMessage(
    overrideText,
    overrideAgent,
    expectedHostStopGeneration = undefined,
) {
    const fromComposer = overrideText === undefined;
    const text = (fromComposer ? messageInput.value : overrideText).trim();

    // Capture the dispatch agent and pin the dispatch's pane up front,
    // BEFORE any await — the user could mount a different agent's pane
    // before the first stream chunk arrives, and the user's typed text
    // must always land in the agent it was dispatched against.
    const dispatchAgent = overrideAgent !== undefined
        ? overrideAgent
        : deps().api.getHostAgent();
    const dispatchHostStopGeneration = expectedHostStopGeneration === undefined
        ? hostStopGeneration()
        : expectedHostStopGeneration;
    const hostStopInvalidatedDispatch = () => (
        hostStopGeneration() !== dispatchHostStopGeneration
    );
    if (!text || hostStopInvalidatedDispatch()) return;

    const pane = deps().getOrCreateChatPane(dispatchAgent);

    // #1662: if the user hit Enter while a pasted/dropped file is still
    // uploading, wait for it so the turn carries the attachment instead of
    // dropping it (and leaving it staged for the next turn).
    if (fromComposer) await awaitPendingUploads(pane);
    if (hostStopInvalidatedDispatch()) return;

    // A failed/unreachable Stop is not an ordinary busy turn: the local
    // stream was already aborted, so there is no completion ``finally`` left
    // that can drain queue mode. Retry the acknowledgement without consuming
    // the composer or staged attachments. Only a confirmed Stop may proceed.
    if (unconfirmedStopAgents().has(dispatchAgent)) {
        const stopConfirmed = await stopAgent(dispatchAgent);
        if (!stopConfirmed || hostStopInvalidatedDispatch()) return;
    }

    // Send-while-busy. Behavior depends on the pane's composerMode.
    if (isAgentBusy(dispatchAgent)) {
        if (pane.composerMode === 'queue') {
            // #1257 queue mode: stash the message and surface it as a
            // pending chip. The completing turn's finally dispatches
            // it. Re-Enter while something is already queued REPLACES
            // it — single-slot queue (multi-message queue is a
            // deferred follow-up). Do NOT interrupt the in-flight turn.
            pane.queuedMessage = text;
            pane.queuedHostStopGeneration = dispatchHostStopGeneration;
            // #1662: stash this turn's staged attachments with the queued
            // message so they ride the eventual re-dispatch; clear the tray now.
            if (fromComposer) pane.queuedAttachments = takeStagedAttachments(pane);
            if (fromComposer) {
                messageInput.value = '';
                autosizeComposer();
            }
            renderQueuedChip(pane, dispatchAgent, text);
            return;
        }
        // #1255 interrupt mode (default): stop the in-flight turn
        // before dispatching the new one. ``stopAgent`` aborts the
        // client-side fetch synchronously and awaits the server's
        // ``/api/agent/stop`` ack, so the cancellation is registered
        // server-side BEFORE the next ``streamInvoke`` POST opens; the
        // backend's loop-level checkpoints (#1256) then halt the prior
        // turn cleanly. Without this, two streams for the same agent
        // would race and the prior turn's chunks could keep painting
        // into the pane after the new user message had already been
        // rendered. Note: ``stopAgent`` removes the agent from
        // ``state.waitingAgents`` itself, so the subsequent ``add``
        // below is the correct next state.
        const stopConfirmed = await stopAgent(dispatchAgent);
        if (!stopConfirmed || hostStopInvalidatedDispatch()) return;
    }

    // #1573: claim this turn's ownership of the pane's stream paint
    // state. `generation` only bumps on a *conversation* change, so two
    // turns of the SAME conversation (the interrupt case: type a steer
    // mid-stream, the prior turn aborts while the new one starts) share
    // `pane.streamingMsgDiv`/`pane.streamBaseline`. The prior turn's
    // loop is still unwinding when the new turn opens its bubble —
    // `await stopAgent` aborts the fetch but does NOT await the prior
    // loop's `finally` — so a trailing paint from the prior turn lands
    // in the NEW bubble, welding "…org chart.You're right." into one
    // turn with no boundary. A monotonic per-turn token fixes it: the
    // streaming loop captures `turnId` and only paints/recreates/tears
    // down the pane bubble while `pane.activeTurnId === turnId`. Bumping
    // here orphans any still-live prior loop. (Queue mode returned
    // above without reaching this, so a queued message never orphans
    // the turn it's waiting on.)
    const turnId = ++pane.activeTurnId;
    const ownsStream = () => pane.activeTurnId === turnId;

    // Seal any bubble a prior turn left behind. An interrupted turn's
    // abort path nulls bookkeeping in its `finally` but never finalizes
    // its partial bubble, so it lingers with the live `.streaming`
    // affordance. Strip it (so the partial pre-interrupt turn reads as a
    // completed bubble) and detach it from the pane so THIS turn opens
    // its own fresh bubble below it — a hard turn boundary in the live
    // stream, mirroring the #1560 restart-status boundary.
    if (pane.streamingMsgDiv) {
        const staleContent = pane.streamingMsgDiv.querySelector('.message-content');
        if (staleContent) staleContent.classList.remove('streaming');
        pane.streamingMsgDiv = null;
        pane.streamBaseline = 0;
    }

    // Capture the pane-local generation. This dispatch's DOM writes
    // gate on `pane.generation === dispatchGeneration`. Agent switches
    // do NOT bump generation — only within-agent context changes
    // (clear chat, new conversation, soft/hard delete) do, so streams
    // keep painting through agent switches but stop the moment the
    // user changes the conversation underneath them.
    const dispatchGeneration = pane.generation;

    // Read the dispatch agent's session id from its pane (the
    // currentSessionId getter resolves to the mounted agent — at this
    // point the user could have already switched, so go through the
    // pane directly).
    //
    // #3654: a turn never leaves without a session. A pane holding none (a
    // cold load before auto-load committed, a purge of the open conversation)
    // starts a fresh one here. Sending none left the choice to the server's
    // 30-minute rule, which filed the turn into whatever conversation was
    // newest: for an agent that chains its own work, its autonomous session.
    if (!pane.sessionId) pane.sessionId = mintChatSessionId();
    const sessionId = pane.sessionId;

    // #1662: the attachments for THIS turn. A composer send takes whatever is
    // staged in the tray; a queued re-dispatch (fromComposer false) carries the
    // attachments stashed when it was queued.
    const turnAttachments = fromComposer
        ? takeStagedAttachments(pane)
        : (pane.queuedAttachments || []);
    pane.queuedAttachments = [];

    const userMessage = await addMessage('user', text, pane.element, turnAttachments);
    if (hostStopInvalidatedDispatch()) {
        if (userMessage && typeof userMessage.remove === 'function') userMessage.remove();
        return;
    }
    // Only clear the composer when the text CAME from it. A #1257
    // queued re-dispatch passes overrideText and must not wipe
    // whatever the user has since typed for the (possibly different)
    // currently-mounted agent.
    if (fromComposer) {
        messageInput.value = '';
        autosizeComposer();
    }
    deps().state.waitingAgents.add(dispatchAgent);
    // Reset the dynamic status word for this turn; the streaming loop
    // advances it (reasoning → tool verb → writing) as signals arrive.
    pane.statusPhase = 'thinking';
    updateThinkingIndicator();
    refreshAgentThinkingDot(dispatchAgent);

    // DO NOT send model/provider overrides from the chat UI. The server
    // already knows each agent's persisted mandate (set via POST
    // /api/model/set when the user picked from the dropdown). Sending
    // state.selectedModel/selectedProvider here was a bug: those vars
    // don't update when the user switches agents, so a stale override
    // from the previous agent would silently reroute the new agent's
    // chat to a different model. Source of truth: server mandate.

    // Pane-fresh = "no within-agent context change since dispatch."
    // Visible-and-fresh = also the agent the user is actively viewing;
    // used to gate global-singleton updates (model selector, footer).
    const isPaneFresh = () => pane.generation === dispatchGeneration;
    const isCurrentVisible = () =>
        isPaneFresh() && deps().api.getHostAgent() === dispatchAgent;

    // Record this turn's current stream phase on the pane (per-agent, like
    // the busy flag) and repaint the indicator only when this dispatch's
    // agent is the one on screen — switching to Agent B mustn't show A's
    // phase word. Gate on ownsStream() like the streaming DOM writes (#1573):
    // an interrupted prior turn can still process a late chunk while the new
    // turn streams; without this guard its setStatusPhase would clobber the
    // active turn's word on the shared pane.
    const setStatusPhase = (phase) => {
        if (!phase || !ownsStream()) return;
        pane.statusPhase = phase;
        if (isCurrentVisible()) updateThinkingIndicator();
    };

    let wasAborted = false;
    // Allocate one exact turn address for streaming, fallback, and explicitly
    // non-streaming delivery. The API publishes it before either fetch awaits.
    const clientRequestId = newChatRequestId();

    try {
        if (deps().state.useStreaming) {
            const msgDiv = addMessageStreaming('agent', pane.element);
            msgDiv.dataset.streamRequestId = clientRequestId;
            pane.streamingMsgDiv = msgDiv;
            // Cumulative content offset of the CURRENT streaming bubble's
            // first character. Stays at 0 for a normal stream; bumped
            // when ``handleRestartStatus`` interrupts mid-stream and the
            // loop opens a fresh bubble below the status (#1560). The
            // slice ``fullContent.slice(pane.streamBaseline)`` is what
            // the active bubble displays.
            pane.streamBaseline = 0;
            // Raw cumulative content length the streaming loop
            // publishes for off-path observers (#1560). Starts at 0
            // because no chunks have arrived yet — see comments at
            // the ``fullContent += chunk`` site below.
            pane.streamRawContentLength = 0;
            pane.thinkingItems = [];
            pane.toolEvents = [];
            pane.toolEventsBaseline = 0;
            let fullContent = '';
            // #1914: thinking bubbles render in only ONE bubble of a
            // multi-bubble (parts) turn. Set once the bubble that owns the
            // reasoning is finalized, so later segments + the trailing finalize
            // don't duplicate it.
            let thinkingClaimed = false;

            try {
                // Pass dispatchAgent EXPLICITLY to streamInvoke so the
                // URL is pinned to this dispatch's agent, even if the
                // user switches mid-flight or a 401 refresh forces a
                // retry. Without this the URL would be recaptured
                // from state.selectedHostAgent at fetch time.
                // Wave 5E: cross-chunk parser buffer for partial
                // sentinels. ReadableStream chunking isn't guaranteed
                // to preserve server yields, so a sentinel can split
                // anywhere — including INSIDE the prefix string
                // ("\x1eKESTREL:REV" / "ISE:{...}\x1e..."). We hold
                // back two cases:
                //   (A) Full prefix present but no closing \\x1e
                //   (B) Partial prefix at chunk tail (any non-empty
                //       prefix of REVISE_SENTINEL_PREFIX)
                let sentinelBuffer = '';
                // #1547: carries a revise-boundary weld across packet
                // edges. Set when a revise sentinel ended a packet with
                // no visible char after it; consumed when the next
                // packet's leading visible text is welded onto fullContent.
                let pendingReviseBoundary = false;
                for await (const rawChunk of deps().api.streamInvoke(
                    text,
                    null,
                    sessionId,
                    null,
                    false,
                    dispatchAgent,
                    turnAttachments,
                    clientRequestId,
                )) {
                    const merged = sentinelBuffer + rawChunk;
                    sentinelBuffer = '';
                    let processable = merged;
                    // Case A: a full prefix without close in this
                    // chunk — buffer everything from prefix on.
                    const lastOpen = findLastOpenStreamSentinel(merged);
                    if (lastOpen) {
                        const closeAfter = merged.indexOf(
                            lastOpen.suffix,
                            lastOpen.idx + lastOpen.prefix.length,
                        );
                        if (closeAfter < 0) {
                            processable = merged.slice(0, lastOpen.idx);
                            sentinelBuffer = merged.slice(lastOpen.idx);
                        }
                    }
                    // Strip any complete sentinels in processable.
                    // Revise markers and thinking markers are wire
                    // metadata; visible prose stays in the accumulator.
                    let { textBefore, textAfter, sawSentinel, thoughts, tools, parts, retractions, reviseBoundaryPending, leadingReviseBoundary } =
                        stripStreamSentinels(processable);
                    if (thoughts.length) {
                        appendThinkingItems(pane.thinkingItems, thoughts);
                        // Thinking thoughts arrive in their own packets
                        // (no visible chunk), so reflect "Reasoning…" here
                        // before the !chunk `continue` below skips the rest.
                        setStatusPhase('reasoning');
                    }
                    // Case B: a PARTIAL prefix at the tail of post-
                    // strip output — happens when a chunk splits
                    // INSIDE the prefix string ("\x1eKESTREL:REV" then
                    // "ISE:..."). Run AFTER strip so we don't
                    // misidentify the closing \\x1e of a just-stripped
                    // sentinel as a new prefix start. Codex P2 of #1089.
                    if (!sentinelBuffer) {
                        const target = textBefore;
                        if (target.length > 0) {
                            const trimmed = trimPartialStreamSentinel(target);
                            if (trimmed.buffer) {
                                sentinelBuffer = trimmed.buffer;
                                textBefore = trimmed.text;
                            }
                        }
                    }
                    if (sawSentinel) {
                        // Mark this request's revise as consumed so a
                        // delayed SSE arriving after the in-band path is
                        // treated as a no-op.
                        const rid = deps().api.getCurrentStreamRequestId(dispatchAgent);
                        if (rid) pane.reviseConsumedRequestId = rid;
                    }
                    // A legacy SSE revising event can still arrive before
                    // the in-band sentinel. Clear the flag without clearing
                    // the visible accumulator; the sentinel itself is the
                    // only thing that should disappear. #1547: the SSE
                    // event is the reliability backup for the in-band
                    // sentinel, so it ALSO arms the revise boundary — if
                    // the sentinel is ever absent/lost, the pre/post prose
                    // still welds instead of gluing on a period.
                    if (pane.pendingRevise) {
                        pane.pendingRevise = false;
                        pendingReviseBoundary = true;
                    }
                    const retraction = retractions.findLast(item => item.requestId === clientRequestId);
                    if (retraction && isPaneFresh() && ownsStream()) {
                        // The frame is ordered with the prose. Keep every real
                        // tool/part from this packet, rebased around the removed
                        // prefix, and retain previously mounted components.
                        textBefore = textBefore.slice(retraction.pos);
                        tools = tools.map(item => ({ ...item, pos: Math.max(0, item.pos - retraction.pos) }));
                        parts = parts.map(item => ({ ...item, pos: Math.max(0, item.pos - retraction.pos) }));
                        for (const bubble of Array.from(pane.element.children)) {
                            if (bubble.dataset.streamRequestId !== clientRequestId) continue;
                            const events = bubble._streamToolEvents || [];
                            if (events.length) {
                                updateStreamingMessage(bubble, '', pane.element, [],
                                    events.map(item => ({ ...item, pos: 0 })));
                                bubble.querySelector('.message-content')?.classList.remove('streaming');
                            } else {
                                unmountRenderers(bubble, { retire: 'children' });
                                bubble.remove();
                            }
                        }
                        pane.toolEvents = pane.toolEvents.map(item => ({ ...item, pos: 0 }));
                        pane.toolEventsBaseline = pane.toolEvents.length;
                        pane.streamingMsgDiv = null;
                        pane.streamBaseline = 0;
                        pane.streamRawContentLength = 0;
                        fullContent = '';
                        pendingReviseBoundary = false;
                        reviseBoundaryPending = false;
                        leadingReviseBoundary = false;
                    }
                    const chunk = sawSentinel ? textBefore + textAfter : textBefore;
                    const haveTools = tools && tools.length;
                    // #1914: a PART-only packet (a component bubble emitted as
                    // its own sentinel yield) must also fall through so the
                    // bubble renders now — like a tool-only packet.
                    const haveParts = parts && parts.length;
                    if (!chunk && !haveTools && !haveParts) {
                        // Metadata-only packet (revise/think, no visible text
                        // and no tool event): a revise sentinel still arms the
                        // boundary for the next packet (#1547) and surfaces
                        // "Revising…" now, since this `continue` skips the
                        // phase update at the `fullContent += chunk` site below.
                        if (reviseBoundaryPending || leadingReviseBoundary) {
                            pendingReviseBoundary = true;
                            setStatusPhase('revising');
                        }
                        continue;
                    }
                    // #1659: a tool-only packet (no visible prose) falls
                    // THROUGH so its card is recorded once and painted now —
                    // the orchestrator emits long-running tool starts as their
                    // own sentinel-only yields, so they must not look idle.
                    // #1547: weld the packet-edge revise boundary — a
                    // prior packet ended on a revise sentinel (carried in
                    // `pendingReviseBoundary`), or this packet opened with
                    // one (`leadingReviseBoundary`). Either way the left
                    // side is the accumulated `fullContent`; don't glue
                    // "...check.The answer".
                    // #2970: a pre/post tool join with NO revise boundary is
                    // not welded here — the server streams its separator as
                    // visible text, so the bytes render verbatim.
                    if ((pendingReviseBoundary || leadingReviseBoundary)
                        && /^\S/.test(chunk)
                        && fullContent && !/\s$/.test(fullContent)) {
                        fullContent += '\n\n';
                    }
                    // #1659: tool sentinels in this packet sit after the
                    // (welded) prose already accumulated — record absolute
                    // positions so the renderer places each card correctly.
                    const chunkBase = fullContent.length;
                    const recordTool = (t) => {
                        pane.toolEvents.push({ ...t, pos: chunkBase + (t.pos || 0) });
                    };
                    // #1914: paint the current streaming bubble with the live
                    // slice; never spawns an empty bubble (so a part seal with no
                    // trailing prose doesn't leave a blank bubble below it).
                    const paintLiveSlice = () => {
                        if (!(isPaneFresh() && ownsStream())) return;
                        const baseline = pane.streamBaseline || 0;
                        const slice = fullContent.slice(baseline);
                        if (!slice && !paneStreamToolEvents(pane).length) return;
                        if (!pane.streamingMsgDiv) {
                            pane.streamingMsgDiv = addMessageStreaming('agent', pane.element);
                            pane.streamingMsgDiv.dataset.streamRequestId = clientRequestId;
                        }
                        updateStreamingMessage(
                            pane.streamingMsgDiv, slice,
                            pane.element,
                            // #1914: only the unclaimed (first) bubble shows
                            // reasoning, so it isn't repeated in later segments.
                            thinkingClaimed ? [] : pane.thinkingItems,
                            paneStreamToolEvents(pane),
                        );
                    };
                    // #1914: finalize the prose/tool bubble being sealed before a
                    // part so its final-only render passes (mermaid/math/code
                    // highlight) run live, not only on reload. Reasoning is folded
                    // into whichever bubble first claims it.
                    const finalizeBeforePart = async () => {
                        if (!(isPaneFresh() && ownsStream() && pane.streamingMsgDiv)) return;
                        const segBaseline = pane.streamBaseline || 0;
                        const hasContent = fullContent.length > segBaseline;
                        const hasCards =
                            ((pane.toolEvents || []).length - (pane.toolEventsBaseline || 0)) > 0;
                        if (!hasContent && !hasCards) return;
                        const includeThinking = !thinkingClaimed;
                        await finalizeStreamingMessage(
                            pane.streamingMsgDiv, fullContent.slice(segBaseline), pane,
                            { includeThinking },
                        );
                        if (includeThinking && pane.thinkingItems && pane.thinkingItems.length) {
                            thinkingClaimed = true;
                        }
                    };
                    if (haveParts) {
                        // #1914: a stream packet can coalesce prose + PART + more
                        // prose (and even tool sentinels). Split the chunk at each
                        // part's clean-text offset so every component renders at
                        // its position, AND record tool events in WIRE order (by
                        // ``seq``) relative to the parts — a tool emitted before a
                        // part lands in the bubble above it; one emitted after
                        // lands in the bubble below. Keeps the live order identical
                        // to the persisted/reload order.
                        const sortedParts = parts.slice()
                            .sort((a, b) => (a.seq || 0) - (b.seq || 0));
                        // Tools are already in wire order in ``tools``; walk them
                        // in lockstep, flushing those that precede each part.
                        let toolIdx = 0;
                        const recordToolsBeforeSeq = (limitSeq) => {
                            while (toolIdx < tools.length
                                && (tools[toolIdx].seq || 0) < limitSeq) {
                                recordTool(tools[toolIdx++]);
                            }
                        };
                        let segCursor = 0;
                        for (const part of sortedParts) {
                            recordToolsBeforeSeq(part.seq || 0);
                            const cut = Math.max(
                                segCursor, Math.min(chunk.length, part.pos || 0),
                            );
                            fullContent += chunk.slice(segCursor, cut);
                            segCursor = cut;
                            pane.streamRawContentLength = fullContent.length;
                            paintLiveSlice();
                            await finalizeBeforePart();
                            if (isPaneFresh() && ownsStream()) {
                                flushStreamParts(pane, [part]);
                            }
                        }
                        // Tools after the last part belong to the trailing bubble.
                        while (toolIdx < tools.length) recordTool(tools[toolIdx++]);
                        // Trailing prose after the last part opens a fresh bubble.
                        fullContent += chunk.slice(segCursor);
                        paintLiveSlice();
                    } else {
                        // No parts: record all tool events (unchanged from the
                        // pre-#1914 path — tool-only packets and trailing
                        // done/error markers at ``pos`` == chunk end still render).
                        if (tools && tools.length) for (const t of tools) recordTool(t);
                        fullContent += chunk;
                    }
                    // Advance the dynamic status word: an in-flight tool's
                    // verb, or "Writing…" once answer prose flows. A revise
                    // sentinel with no trailing prose surfaces "Revising…".
                    // Derive from the CUMULATIVE tail, not just this packet —
                    // ReadableStream can split a tool marker across packets
                    // ("🔧 Calling web_" then "search..."), which matches in
                    // neither half; the cumulative tail always holds the
                    // completed marker once it arrives, and the tail window
                    // bounds the per-packet rescan cost. `setStatusPhase` is
                    // a no-op on null, so a phase-less packet keeps the prior
                    // word.
                    let nextPhase = statusPhaseForChunk(
                        fullContent.slice(-STATUS_SCAN_WINDOW),
                    );
                    if (!nextPhase && (reviseBoundaryPending || leadingReviseBoundary)) {
                        nextPhase = 'revising';
                    }
                    setStatusPhase(nextPhase);
                    // #1659: a tool that started this packet sets its verb
                    // (overriding "Writing…") — the freshest signal wins.
                    if (tools && tools.length) {
                        const lastStart = [...tools].reverse().find((t) => t.phase === 'start');
                        if (lastStart) setStatusPhase(toolStatusPhase(lastStart.name));
                    }
                    // #1560 / #1562: expose the RAW cumulative content
                    // length to off-path observers (specifically
                    // ``handleRestartStatus`` deciding the
                    // stream-boundary baseline). Reading the rendered
                    // DOM ``textContent.length`` would diverge from
                    // the raw string for markdown / code fences /
                    // thinking bubbles, corrupting the post-status
                    // slice (codex P1 round 1).
                    pane.streamRawContentLength = fullContent.length;
                    // The carried/leading boundary is resolved once VISIBLE
                    // prose welds against it. A tool-only packet (chunk === '')
                    // falls through here without welding, so it must NOT clear
                    // a carried boundary (#1659) — otherwise pre-tool prose →
                    // revise → tool-start → answer glues the answer on. Keep it
                    // pending; OR-in any trailing boundary this packet ended on.
                    pendingReviseBoundary = chunk
                        ? reviseBoundaryPending
                        : (pendingReviseBoundary || reviseBoundaryPending);
                    // Per-pane gate only — chunks DO paint into the
                    // dispatch agent's pane element even when that
                    // pane is detached (the user is viewing a
                    // different agent). When they come back, the
                    // streaming text is already there.
                    // #1573: also gate on `ownsStream()` — a prior
                    // turn that was interrupted must not paint (or
                    // recreate) the new turn's bubble while it unwinds.
                    // #1914: when the packet had parts, the segmented block
                    // above already painted every prose segment and the trailing
                    // remainder around the part bubbles, so skip this paint.
                    if (!haveParts && isPaneFresh() && ownsStream()) {
                        // #1560 stream-boundary: if a restart_status
                        // landed mid-stream, ``handleRestartStatus``
                        // nulled ``pane.streamingMsgDiv``; open a
                        // fresh bubble for the post-status remainder
                        // so the lifecycle stays chronological in the
                        // DOM. (Same-turn — `ownsStream()` still true.)
                        if (!pane.streamingMsgDiv) {
                            pane.streamingMsgDiv = addMessageStreaming(
                                'agent', pane.element,
                            );
                            pane.streamingMsgDiv.dataset.streamRequestId = clientRequestId;
                        }
                        const baseline = pane.streamBaseline || 0;
                        const slice = fullContent.slice(baseline);
                        updateStreamingMessage(
                            pane.streamingMsgDiv, slice,
                            pane.element, pane.thinkingItems,
                            paneStreamToolEvents(pane),
                        );
                    }
                }
                if (isPaneFresh() && ownsStream() && pane.streamingMsgDiv) {
                    const baseline = pane.streamBaseline || 0;
                    const slice = fullContent.slice(baseline);
                    await finalizeStreamingMessage(
                        pane.streamingMsgDiv, slice, pane,
                        // #1914: if a pre-part bubble already claimed the
                        // reasoning, don't duplicate it on the trailing bubble.
                        { includeThinking: !thinkingClaimed },
                    );
                }
                if (isCurrentVisible()) {
                    await checkForModelChange(fullContent);
                    // #2068: an agent-driven set_model lands the MODEL_CHANGED
                    // marker in the tool-result card, not in fullContent — so
                    // re-sync the selector from the server when this turn used
                    // the tool.
                    await syncSelectorIfModelToolUsed(pane);
                }
            } catch (streamError) {
                if (streamError.name === 'AbortError') {
                    wasAborted = true;
                    throw streamError;
                }
                if (streamError.status === 404 || streamError.status === 405) {
                    console.log('Streaming not available, falling back to standard invoke');
                    deps().state.useStreaming = false;
                    msgDiv.remove();
                    // invokeForAgent pins the URL to dispatchAgent —
                    // unprefixed invoke() routes via the currently
                    // selected agent and would land on the wrong
                    // backend if the user has switched.
                    const response = await deps().api.invokeForAgent(
                        text, null, sessionId, null, dispatchAgent, clientRequestId,
                    );
                    if (isPaneFresh() && ownsStream()) {
                        await addMessage(
                            'agent', response.response, pane.element, null,
                            { model: response.model, provider: response.provider },
                        );
                    }
                    if (isCurrentVisible() && ownsStream()) {
                        await checkForModelChange(response.response);
                    }
                } else {
                    throw streamError;
                }
            }
        } else {
            const response = await deps().api.invokeForAgent(
                text, null, sessionId, null, dispatchAgent, clientRequestId,
            );
            if (isPaneFresh() && ownsStream()) {
                await addMessage(
                    'agent', response.response, pane.element, null,
                    { model: response.model, provider: response.provider },
                );
            }
            if (isCurrentVisible() && ownsStream()) {
                await checkForModelChange(response.response);
            }
        }
    } catch (e) {
        if (e && e.name === 'AbortError') {
            wasAborted = true;
        } else if (isPaneFresh() && ownsStream()) {
            addTextMessage('agent', `Error: ${e && e.message ? e.message : 'Request failed.'}`, pane.element);
        } else {
            console.warn(
                `stream error on ${dispatchAgent} (pane stale):`,
                e && e.message ? e.message : 'Request failed.',
            );
        }
    } finally {
        // #1573: only tear down the pane's stream state if THIS turn
        // still owns it. A prior interrupted turn's `finally` runs after
        // the new turn has already claimed the pane and opened its
        // bubble; without this guard it would null the new turn's
        // `streamingMsgDiv` (forcing a spurious extra bubble) and reset
        // its baseline mid-stream. The new turn's own `finally` does the
        // real teardown when it finishes.
        if (ownsStream()) {
            pane.streamingMsgDiv = null;
            pane.streamBaseline = 0;
            pane.streamRawContentLength = 0;
            pane.pendingRevise = false;
            pane.reviseConsumedRequestId = null;
            // Busy state is shared per-agent across turns. Only the turn
            // that still owns the pane may clear it — otherwise a prior
            // interrupted turn that runs to completion (the no-abort-
            // controller case in the #1255 note) would un-mark the ACTIVE
            // new turn as busy: its spinner vanishes and the next send
            // skips the interrupt path. The newest dispatch always owns,
            // so the last turn to settle does the real cleanup.
            deps().state.waitingAgents.delete(dispatchAgent);
            deps().api.completeCurrentStreamRequestId(
                dispatchAgent,
                clientRequestId,
            );
        }
        refreshAgentThinkingDot(dispatchAgent);
        // Drive the visible thinking indicator from whatever agent the
        // user is currently looking at, not the dispatch agent. (Reflects
        // `waitingAgents`, so it's correct whether or not this turn just
        // cleared the agent — an orphaned prior turn leaves it busy.)
        updateThinkingIndicator();
        // Context status touches a global singleton — gate on visible.
        if (isCurrentVisible()) {
            updateContextStatus();
        }
        // #2248: nudge the conversations pane to reload so the active tile's
        // message_count + preview learn this turn's exchange. Only the owning,
        // non-aborted turn signals (an orphaned prior turn's late finally must
        // not); the debounced dispatch is a no-op when the pane isn't mounted.
        if (ownsStream() && !wasAborted) {
            // #2254: carry this turn's learned session id + agent so the pane
            // can highlight the active row for an organic (just-typed) session.
            notifyConversationsStale(pane.sessionId, dispatchAgent);
        }
        // Toast the user when a non-visible agent finishes responding,
        // so a long-running answer on Agent A surfaces while they're
        // chatting with Agent B. Skipped on aborts, on stale panes, and
        // on an orphaned prior turn (it's not the real completion).
        if (ownsStream() && !wasAborted && isPaneFresh() && deps().api.getHostAgent() !== dispatchAgent) {
            const label = dispatchAgent || 'agent';
            deps().toast.info(`${label} finished responding`);
        }
        // #1257 queue mode: if a follow-up was queued while this turn
        // streamed, dispatch it now the turn has fully settled. ALWAYS
        // clear the stored message + chip here; only RE-dispatch when
        //   * the turn wasn't user-aborted — Stop = stop everything,
        //     including the queue (stopAgent also clears it eagerly so
        //     the chip vanishes on click; this is the belt-and-braces
        //     half), and
        //   * the pane is still fresh — a conversation switch
        //     mid-turn discards the stale queue.
        // A prior-turn ERROR still dispatches (the user queued it
        // deliberately; a route failure shouldn't silently eat their
        // next input). queueMicrotask defers the dispatch past this
        // finally's own unwind so the queued sendMessage starts from a
        // clean async context instead of re-entering mid-cleanup —
        // the ordering lesson from #1255's review.
        // #1573: only the owning turn drains the queue. A queued message
        // is stashed against the turn currently streaming; an orphaned
        // prior turn's late `finally` must not fire the message the user
        // queued against the ACTIVE turn.
        if (ownsStream() && pane.queuedMessage != null) {
            const queued = pane.queuedMessage;
            const queuedHostStopGeneration = pane.queuedHostStopGeneration
                ?? dispatchHostStopGeneration;
            pane.queuedMessage = null;
            pane.queuedHostStopGeneration = null;
            clearQueuedChip(pane);
            if (!wasAborted && isPaneFresh()) {
                queueMicrotask(() => {
                    // Re-check generation at fire time — a conversation
                    // switch could land between this finally and the
                    // microtask draining.
                    if (pane.generation !== dispatchGeneration
                        || hostStopGeneration() !== queuedHostStopGeneration) return;
                    sendMessage(
                        queued,
                        dispatchAgent,
                        queuedHostStopGeneration,
                    );
                });
            }
        }
    }
}

// ============================================================================
// Context Status Indicator
// ============================================================================

let contextStatusElement = null;

/**
 * Update the context status indicator.
 * Shows messages count and utilization percentage with color coding.
 *
 * When no conversation is active (`state.currentSessionId` is null, e.g. a
 * fresh chat pane before the user starts or selects a conversation) the
 * indicator is hidden rather than showing stale/aggregate data.  See #713 —
 * previously this case leaked the agent's global cross-session message
 * count into the footer and offered a Compact button based on that
 * aggregate, which made no sense.
 */
export async function updateContextStatus(expectedAgent = deps().api.getHostAgent()) {
    // #879: context-status footer is part of the chat surface.  No-op when
    // the host opted out so /api/agent/context-status isn't called on every
    // conversation change.
    if (!deps().api.hasCapability('chat')) return;
    try {
        if (!contextStatusElement) {
            createContextStatusElement();
        }
        if (!contextStatusElement) return;

        const sessionId = deps().state.currentSessionId || null;

        // No active conversation → hide the footer outright. The server
        // also returns idle/zeroed values for this case, but hiding
        // client-side avoids any flash of "0 msgs · 0%" during the RTT.
        if (!sessionId) {
            contextStatusElement.innerHTML = '';
            return;
        }

        const status = await deps().api.getContextStatus(sessionId);
        if (
            deps().api.getHostAgent() !== expectedAgent
            || deps().state.currentSessionId !== sessionId
        ) return;
        const { message_count, utilization_percent, status: contextState, warnings, route_cap, codex_thread } = status;
        const modelLabel = formatContextModelLabel(status);
        const measurementComplete = status.breakdown?.measurement_complete !== false;
        const partialLabel = measurementComplete
            ? ''
            : ' <span style="opacity:0.75;font-size:0.65rem;">partial</span>';
        const partialTooltip = measurementComplete
            ? ''
            : '\nMemory and RAG were deliberately not measured in this cheap poll; the percentage is a lower-bound projection.';

        // #1844: on openai:plan, codex holds the conversation thread
        // server-side while Kestrel sends only incremental turns — so
        // ``utilization_percent`` reflects Kestrel's per-turn payload, NOT
        // the server-side thread that actually fills the window and trips
        // codex's (lossy) auto-compaction. When the backend supplies the
        // real occupancy, drive the pill off THAT so a low per-turn reading
        // can't masquerade as a healthy context.
        const codexOcc = (codex_thread && typeof codex_thread.occupancy_percent === 'number')
            ? codex_thread.occupancy_percent
            : null;
        const effectiveUtil = (codexOcc != null) ? codexOcc : utilization_percent;

        // Color based on utilization
        let color, icon;
        if (effectiveUtil < 50) {
            color = '#22c55e';  // green
            icon = '●';
        } else if (effectiveUtil < 80) {
            color = '#eab308';  // yellow
            icon = '●';
        } else if (effectiveUtil < 95) {
            color = '#f97316';  // orange
            icon = deps().kicon('warning');
        } else {
            color = '#ef4444';  // red
            icon = deps().kicon('warning');
        }

        // Server-side thread tooltip note when the real occupancy drives
        // the pill (openai:plan), so the operator knows this is codex's
        // thread, not Kestrel's per-turn payload.
        let codexThreadTooltip = '';
        if (codexOcc != null) {
            const usedTok = Number(codex_thread.used_tokens || 0).toLocaleString();
            const winTok = codex_thread.window_tokens
                ? Number(codex_thread.window_tokens).toLocaleString()
                : '?';
            codexThreadTooltip = `\nCodex server-side thread: ${usedTok} / ${winTok} tokens (${codexOcc.toFixed(1)}%). Kestrel per-turn payload: ${utilization_percent.toFixed(1)}%.`;
        }

        // #1503: route per-turn cap labeling. On capped routes (notably
        // ``openai:plan`` on ChatGPT-Plus), ``TokenCounter`` already
        // returns the cap as ``context_limit`` — so the existing
        // utilization % above is ALREADY measured against the route
        // cap, modulo the response reserve. The route_cap block exists
        // so the UI can NAME the cap (instead of letting the operator
        // think they're full of the model's 256K window) and surface
        // the actionable knob in the tooltip. A separate percentage
        // segment would be redundant — operator just needs to know
        // what they're being limited by (codex round 2 P2 on #1503).
        let routeCapBadge = '';
        let routeCapTooltip = '';
        if (route_cap && route_cap.cap_tokens) {
            const routeLabel = _esc(route_cap.route || 'route');
            const capTok = Number(route_cap.cap_tokens || 0).toLocaleString();
            const projected = Number(route_cap.projected_turn_payload || 0).toLocaleString();
            const headroom = Number(route_cap.headroom_tokens || 0).toLocaleString();
            const knobHint = route_cap.knob
                ? `\nRaise via ${route_cap.knob} or [llm.route_context_caps] in kestrel.toml.`
                : '\nRaise via [llm.route_context_caps] in kestrel.toml.';
            // Cheap-poll path (full=false) skips RAG measurement —
            // mark the pill % as a FLOOR for capped routes with RAG
            // (codex round 1 P2 on #1503).
            const ragFloorHint = route_cap.includes_rag === false
                ? '\nRetrieval/RAG not measured in this poll — open breakdown for full picture.'
                : '';
            routeCapTooltip = `\nRoute cap (${routeLabel}): ${projected} / ${capTok} tokens used; ${headroom} tokens headroom.${_esc(knobHint)}${_esc(ragFloorHint)}`;
            routeCapBadge = ` <span style="color:${color};opacity:0.75;font-size:0.65rem;">@ ${routeLabel}</span>`;
        }

        contextStatusElement.style.color = color;

        // Show the Compact CTA only when LOCAL utilization is 70%+ — NOT
        // codex's server-side occupancy. `!compact` compacts Kestrel's stored
        // history; on openai:plan the adapter still sends only the latest
        // turn and relies on codex's server-side thread, so compacting local
        // history can't relieve the codex occupancy that drives effectiveUtil.
        // Offering it there would be a remedy that does nothing (codex review
        // round 4). The honest display above still reflects true occupancy;
        // the real codex-thread remediation is Stage 2 of #1844.
        const showCompact = utilization_percent >= 70;
        const compactButton = showCompact
            // The Compact button lives inside the clickable pill
            // span, so its click would bubble up to the pill's
            // ``openContextBreakdownPopup`` handler. Stop propagation
            // so clicking Compact only sends !compact (codex round
            // 1 P2 caught this regression).
            ? `<button onclick="event.stopPropagation(); window.compactContext()" style="
                    margin-left: 0.5rem;
                    padding: 0.125rem 0.375rem;
                    font-size: 0.625rem;
                    background: ${color};
                    color: white;
                    border: none;
                    border-radius: 3px;
                    cursor: pointer;
                    opacity: 0.9;
                " title="Compact older messages to free up context space">Compact</button>`
            : '';

        // Pill is clickable — opens the breakdown popup (#1310) which
        // renders the layered context taxonomy + warning labels +
        // silently-pruned auto-detect. ``onclick`` lives in a global
        // (``window.openContextBreakdownPopup``) so the popup module
        // can lazy-load without forcing a dependency cycle through
        // chat.js' export surface.
        contextStatusElement.innerHTML = `
            <span class="context-pill"
                  role="button"
                  tabindex="0"
                  onclick="window.openContextBreakdownPopup()"
                  onkeydown="if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); window.openContextBreakdownPopup(); }"
                  style="cursor: pointer; user-select: none;"
                  title="Click for per-section context breakdown · ${message_count} messages · ${effectiveUtil.toFixed(1)}% of window used · ${_esc(modelLabel)}${_esc(partialTooltip)}${_esc(codexThreadTooltip)}${warnings.length ? '\nWarnings: ' + warnings.join(', ') : ''}${_esc(routeCapTooltip)}">
                ${icon} ${message_count} msgs · ${effectiveUtil.toFixed(0)}%${partialLabel} <span style="opacity:0.75;font-size:0.65rem;">${_esc(modelLabel)}</span>${routeCapBadge}${compactButton}
            </span>
        `;

        // Show warning in chat if context is critically full
        if (contextState === 'critical' && warnings.length > 0) {
            showContextWarning(warnings);
        }
    } catch (e) {
        console.debug('Context status unavailable:', e.message);
    }
}

/**
 * Create the context status element in the UI.
 * Uses the existing #context-status element in the input footer.
 */
function createContextStatusElement() {
    // The element already exists in HTML (input footer), just return it
    contextStatusElement = el('context-status');
    return contextStatusElement;
}

/**
 * Show a context warning message in the chat. Targets the visible
 * agent's pane — context warnings are emitted from updateContextStatus
 * which itself only runs for the visible agent.
 */
function showContextWarning(warnings, paneElement = null) {
    const target = resolvePaneElement(paneElement);
    if (!target) return;

    // Don't show duplicate warnings
    if (target.querySelector('.context-warning')) return;

    const div = document.createElement('div');
    div.className = 'message system-message context-warning';
    div.style.cssText = `
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.875rem;
    `;
    div.innerHTML = `
        <strong>${deps().kicon('warning')} Context Warning:</strong> ${warnings.join('. ')}
        <br><small>Use <code>!compact</code> to summarize older messages, or start fresh with <code>!new-session</code></small>
    `;
    target.appendChild(div);
    // #2909: same routing as the other renderers — an explicit `paneElement`
    // may be detached, and only the mounted pane may move the viewport.
    noteChatAppend(target);
}

/**
 * Open the context-breakdown popup (#1310 / epic #1307).
 *
 * Reads ``/api/agent/context-status?full=true`` so RAG retrieval runs
 * for this on-demand call (the frequent footer poll passes
 * ``full=false`` and skips RAG). Renders the layered taxonomy Emma
 * signed off on in PR #1306:
 *
 *   System / Governance — mandatory (non-borrowable) vs optional rows
 *   Tools — schemas + scaffolding, "estimated" badge
 *   Conversation — total / kept-after-pruning / raw vs effective
 *   Memories — count + "not counted" badge if no retriever wired
 *   Retrieval / RAG — chunks + "estimated" badge, "skipped" when poll
 *   Reserve / Overhead — dynamic_context_overhead + response_reserve
 *
 * UI honesty invariant: never imply "compaction saved this" when only the
 * silent-prune path executed. The popup surfaces the plan's salvage
 * disposition whenever automatic salvage is disabled or a pruned row has no
 * persistent id.
 */
window.openContextBreakdownPopup = async function () {
    const sessionId = deps().state.currentSessionId || null;
    if (!sessionId) {
        Modal.show({
            title: 'Context breakdown',
            content: '<p style="margin:0;color:var(--text-secondary)">No active conversation — context breakdown is only meaningful within a session.</p>',
        });
        return;
    }

    const loadingModal = Modal.show({
        title: 'Context breakdown',
        content: '<p style="margin:0;color:var(--text-secondary)">Loading…</p>',
    });

    let status;
    try {
        status = await deps().api.getContextStatus(sessionId, { full: true });
    } catch (e) {
        // Backend error.detail from a non-OK response is surfaced as
        // ``e.message`` by the API client; that string is **not**
        // trusted (could contain HTML from a proxy / framework error
        // page). Escape before injecting (codex round 2 residual P1).
        loadingModal.replace({
            title: 'Context breakdown',
            content: `<p style="margin:0;color:var(--error)">Could not load breakdown: ${_esc(e && e.message ? e.message : e)}</p>`,
        });
        return;
    }

    if (!loadingModal.isCurrent()) return;
    let breakdownModal;
    breakdownModal = loadingModal.replace({
        title: 'Context breakdown',
        content: renderContextBreakdown(status),
        buttons: [
            ...((status.compaction_recommended)
                ? [{
                    label: 'Save older turns into a durable note (!compact)',
                    type: 'primary',
                    onClick: () => {
                        try {
                            breakdownModal.close();
                        } finally {
                            window.compactContext();
                        }
                    },
                }]
                : []),
            { label: 'Close', type: 'secondary', onClick: () => breakdownModal.close() },
        ],
    });
};

/** Escape a string for safe injection into HTML.
 *
 * Codex round 1 P1 caught a real XSS surface: backend strings
 * (subsection names, exception messages in ``breakdown.notes``, model
 * name) were being interpolated into a template literal handed to
 * ``Modal.show``, which calls ``innerHTML``. Any string that contains
 * ``<script>`` or event-handler-bearing tags would execute. All
 * dynamic text in ``renderContextBreakdown`` now flows through this.
 */
function _esc(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatContextModelLabel(status) {
    if (!status || status.model_source === 'no_assistant_turn') {
        return 'No assistant turn';
    }
    if (!status.model) {
        return 'Legacy turn · model unknown';
    }
    return status.provider ? `${status.provider}/${status.model}` : status.model;
}

/** Render the layered breakdown HTML for ``openContextBreakdownPopup``. */
export function renderContextBreakdown(status) {
    const fmt = (n) => Number(n || 0).toLocaleString();
    const breakdown = status.breakdown;
    if (!breakdown) {
        return '<p style="margin:0;color:var(--text-secondary)">Breakdown unavailable for this session.</p>';
    }
    const sections = breakdown.sections || {};
    const total = breakdown.total_measured || 0;
    const budget = breakdown.total_budget || 1;
    const pct = (n) => ((n / budget) * 100).toFixed(1);
    const modelLabel = formatContextModelLabel(status);

    // ``badge`` text is hard-coded by the renderer (never user-supplied)
    // — colors come from the renderer too. Safe to inline.
    const badge = (text, color) => `<span style="
        font-size: 0.625rem; font-weight: 600; padding: 0.125rem 0.375rem;
        border-radius: 999px; background: ${color}; color: white;
        margin-left: 0.5rem;">${_esc(text)}</span>`;

    // ``sectionRow`` ``name`` is hard-coded by callers; ``extras`` is
    // assembled from safe badge() output + escaped fragments; ``warning``
    // is renderer-supplied static text. Null tokens stay visibly unmeasured.
    const sectionRow = (name, tokens, extras = '', warning = '') => {
        const measured = tokens !== null && tokens !== undefined;
        const tokenLabel = measured ? fmt(tokens) : '—';
        const percentLabel = measured ? `(${pct(tokens)}%)` : '(not measured)';
        return `
        <div style="display:flex; justify-content:space-between; align-items:center; padding:0.4rem 0; border-bottom:1px solid var(--border-color);">
            <div>
                <span style="font-weight:500">${name}</span>
                ${extras}
                ${warning ? `<div style="font-size:0.7rem;color:#f97316;margin-top:0.15rem">${_esc(warning)}</div>` : ''}
            </div>
            <div style="font-variant-numeric: tabular-nums; color: var(--text-secondary);">
                <span style="color:var(--text-primary); font-weight:500">${tokenLabel}</span>
                <span style="margin-left:0.5rem; font-size:0.75rem">${percentLabel}</span>
            </div>
        </div>`;
    };

    // System sub-rows. Mandatory vs optional split per Emma's
    // taxonomy: anything in MANDATORY_SYSTEM_SUBSECTIONS (from B) is
    // marked non-borrowable.
    const MANDATORY = new Set(['constitution', 'soul', 'bootstrap_agents', 'state_of_mind']);
    const sys = sections.system || {};
    const sysSubs = (sys.subsections || []).map(s => `
        <div style="display:flex; justify-content:space-between; padding:0.2rem 0 0.2rem 1.5rem; font-size:0.85rem; color:var(--text-secondary)">
            <span>
                ${_esc(s.name)}
                ${MANDATORY.has(s.name) ? badge('mandatory', '#7c3aed') : badge('optional', '#64748b')}
            </span>
            <span style="font-variant-numeric: tabular-nums">${fmt(s.tokens)}</span>
        </div>
    `).join('');

    const tools = sections.tools || {};
    const toolsBadge = (tools.tokens || 0) > 0 ? badge('estimated', '#0891b2') : badge('not counted', '#64748b');

    const hist = sections.history || {};
    const histExtras = `<div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.15rem">
        ${fmt(hist.messages_kept_after_pruning || 0)} of ${fmt(hist.messages_total || 0)} messages kept after pruning ·
        raw ${fmt(hist.raw_tokens || 0)} tokens
    </div>`;
    // The conversation row can show the durable-salvage state badges already
    // recorded for prior spans, plus the current dry-run plan's disposition.
    // C / #1311: salvage-state badges come from
    // ``history.salvages`` which the endpoint attaches once C's
    // feature flag is enabled. Until then ``hist.salvages`` is
    // absent (or all-zero) and the badge row stays empty.
    const histBadges = [];
    const salv = (hist && hist.salvages) || {};
    if (salv.pointer_only_count) {
        histBadges.push(badge(`pointer-only salvage · ${salv.pointer_only_count}`, '#0891b2'));
    }
    if (salv.pointer_only_terminal_count) {
        histBadges.push(badge(`pointer-only — summary delayed · ${salv.pointer_only_terminal_count}`, '#0e7490'));
    }
    if (salv.pending_count) {
        histBadges.push(badge(`pending fold · ${salv.pending_count}`, '#f97316'));
    }
    if (salv.folded_count) {
        histBadges.push(badge(`folded · ${salv.folded_count}`, '#16a34a'));
    }
    if (salv.failed_count) {
        histBadges.push(badge(`failed fold · ${salv.failed_count}`, '#dc2626'));
    }
    // Legacy slot names retained for back-compat with D's existing
    // test fixtures (hist.pending_fold / hist.failed_fold). When the
    // backend rolls over fully to `history.salvages`, the legacy
    // slots will be unused and these two lines become dead code.
    if (hist.pending_fold) histBadges.push(badge('pending fold', '#f97316'));
    if (hist.failed_fold) histBadges.push(badge('failed fold', '#dc2626'));
    // Pre-C boundary annotation (Emma 2026-05-21 refinement on
    // question (a) — Option 1, no backfill, surfaces the boundary
    // honestly so the operator can see where salvage history begins).
    const preCNote = salv.pre_c_boundary_at
        ? `<div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.15rem">Salvage history begins ${_esc(salv.pre_c_boundary_at)} — older silently-pruned spans reachable via <code>!context restore</code> with <code>include_excluded=True</code> but were not salvaged at prune time.</div>`
        : '';
    const histExtrasFull = histBadges.join('') + histExtras + preCNote;
    // Compose the warning row. Two independent triggers:
    //   1. Legacy silent-prune still active (feature flag off / pre-C).
    //   2. Summariser falling behind: pending_count above the
    //      warn-threshold the backend surfaces (Emma 2026-05-21
    //      refinement on back-pressure).
    const warningParts = [];
    if (status.silently_pruned_path_active) {
        warningParts.push(
            'silently-pruned path active — automatic salvage is disabled or this projected prune contains in-memory/id-less messages that cannot be durably linked'
        );
    }
    const warnThreshold = salv.warn_threshold || 10;
    if (salv.pending_count && salv.pending_count > warnThreshold) {
        warningParts.push(
            `Summary worker is falling behind — ${salv.pending_count} spans waiting; older ones may surface as pointer-only-terminal. Salvage is still durable; only the summary is delayed.`
        );
    }
    const histWarning = warningParts.join(' · ');

    const ep = sections.episodes || {};
    const epExtras = (ep.count || 0) > 0
        ? `<span style="font-size:0.75rem;color:var(--text-secondary)"> · ${ep.count} ${ep.count === 1 ? 'episode' : 'episodes'}</span>`
        : '';

    const mem = sections.memories || {};
    const memBadge = mem.status === 'unknown'
        ? badge('unknown (cheap poll)', '#64748b')
        : (mem.status === 'skipped'
            ? badge('skipped', '#64748b')
            : (mem.wired ? '' : badge('not counted', '#64748b')));
    const memExcluded = mem.excluded ? badge('excluded — over budget', '#dc2626') : '';
    const memExtras = (mem.status === 'unknown' || mem.status === 'skipped'
        ? memBadge
        : mem.wired
        ? `<span style="font-size:0.75rem;color:var(--text-secondary)"> · ${mem.count || 0} memories</span>`
        : memBadge) + memExcluded;

    const rag = sections.rag || {};
    let ragBadge;
    if (rag.status === 'unknown') {
        ragBadge = badge('unknown (cheap poll)', '#64748b');
    } else if (rag.skipped) {
        ragBadge = badge('skipped', '#64748b');
    } else if (rag.excluded) {
        ragBadge = badge('excluded — over budget', '#dc2626');
    } else {
        ragBadge = badge('estimated', '#0891b2');
    }
    // Codex round 1 P2 caught the empty-query gap: the popup's
    // ``full=true`` call runs RAG against the last user turn (so the
    // figure matches what the next LLM turn would see). If we couldn't
    // reach a last-user-turn at request time, the endpoint passes an
    // empty query and the popup labels the row to avoid overstating
    // accuracy. ``rag.query_used_label`` is the explicit annotation
    // the endpoint surfaces; rendered only when present.
    const ragQueryLabel = rag.query_used_label
        ? `<div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.15rem">${_esc(rag.query_used_label)}</div>`
        : '';
    const ragExtras = ragBadge + (rag.chunks ? `<span style="font-size:0.75rem;color:var(--text-secondary)"> · ${rag.chunks} chunks</span>` : '') + ragQueryLabel;

    const dyn = sections.dynamic_context_overhead || {};
    const overheadRow = (dyn.applied)
        ? sectionRow('Reserve / Overhead — &lt;retrieved_context&gt; envelope', dyn.tokens)
        : '';

    const dynamicSection = `
        ${sectionRow('System / Governance', sys.tokens || 0)}
        ${sysSubs}
        ${sectionRow('Tools', tools.tokens || 0, toolsBadge + (tools.count ? `<span style="font-size:0.75rem;color:var(--text-secondary)"> · ${tools.count} ${tools.count === 1 ? 'tool' : 'tools'}</span>` : ''))}
        ${sectionRow('Conversation', hist.tokens, histExtrasFull, histWarning)}
        ${sectionRow('Memories — episodes', ep.tokens, epExtras)}
        ${sectionRow('Memories — retrieved', mem.tokens, memExtras)}
        ${sectionRow('Retrieval / RAG', rag.tokens, ragExtras)}
        ${overheadRow}
    `;

    const notes = (breakdown.notes || []).filter(Boolean);
    const notesBlock = notes.length
        ? `<details style="margin-top:1rem; font-size:0.8rem; color:var(--text-secondary)">
              <summary style="cursor:pointer">Measurement notes (${notes.length})</summary>
              <ul style="margin:0.5rem 0 0; padding-left:1.25rem">${notes.map(n => `<li>${_esc(n)}</li>`).join('')}</ul>
           </details>`
        : '';

    // Soft-session note: Emma's review explicitly asked to surface
    // that Kestrel sessions are tag filters on continuous agent
    // memory, not hard threads.
    const sessionNote = `
        <div style="margin-top:1rem; padding:0.75rem; background:var(--bg-tertiary, rgba(0,0,0,0.05)); border-radius:8px; font-size:0.75rem; color:var(--text-secondary)">
            This is one session's slice of context. Kestrel agents carry continuous cross-session episodic + semantic memory — sessions are tag filters on the same conversation store, not hard threads.
        </div>
    `;

    // #1503: Route per-turn cap section. Names the cap that the existing
    // whole-window number is already measuring against on capped routes
    // (TokenCounter returns the cap as context_limit on routes like
    // ``openai:plan``), and surfaces the actionable knob the operator
    // can raise. Hidden when no route cap applies.
    const rc = status.route_cap;
    let routeCapBlock = '';
    if (rc && rc.cap_tokens) {
        const rcUtil = Number(rc.utilization_percent || 0);
        let rcColor;
        if (rcUtil < 50) rcColor = '#22c55e';
        else if (rcUtil < 80) rcColor = '#eab308';
        else if (rcUtil < 95) rcColor = '#f97316';
        else rcColor = '#ef4444';
        const knobLine = rc.knob
            ? `Raise via <code>${_esc(rc.knob)}</code> env var, or <code>[llm.route_context_caps]</code> in <code>kestrel.toml</code>.`
            : `Raise via <code>[llm.route_context_caps]</code> in <code>kestrel.toml</code>.`;
        const headroomNote = rcUtil >= 95
            ? `<div style="font-size:0.75rem;color:${rcColor};margin-top:0.25rem;font-weight:500">Next turn will likely bust this cap and stall upstream.</div>`
            : '';
        // Popup runs full=true → includes_rag=true, so projection is
        // accurate. Surface the affirmation so users know the popup
        // figure isn't the same floor the pill shows.
        const ragNote = rc.includes_rag
            ? `<span style="color:#22c55e">✓ includes retrieval</span>`
            : `<span style="color:var(--text-secondary)">projection excludes retrieval — open the popup once for a RAG-included figure</span>`;
        routeCapBlock = `
            <div style="margin-bottom:0.5rem;padding:0.75rem;background:${rcColor}15;border-left:3px solid ${rcColor};border-radius:4px">
                <div style="display:flex;justify-content:space-between;align-items:baseline">
                    <div>
                        <div style="font-size:0.7rem;color:var(--text-secondary);text-transform:uppercase">Route per-turn cap</div>
                        <div style="font-size:1.1rem;font-weight:600;color:${rcColor}">${_esc(rc.route || 'route')} — ${rcUtil.toFixed(1)}%</div>
                    </div>
                    <div style="text-align:right;color:var(--text-secondary);font-size:0.85rem">
                        <div>${fmt(rc.projected_turn_payload)} / ${fmt(rc.cap_tokens)} tokens</div>
                        <div style="font-size:0.7rem;margin-top:0.15rem">${fmt(rc.headroom_tokens)} tokens of headroom</div>
                    </div>
                </div>
                ${headroomNote}
                <div style="font-size:0.7rem;margin-top:0.4rem">${ragNote}</div>
                <div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.4rem">
                    This cap is below the model's full context window — it's the binding constraint for the next turn on this route. ${knobLine}
                </div>
            </div>
        `;
    }

    // #1844: codex's TRUE server-side thread occupancy on openai:plan.
    // The "Window utilization" figure below measures Kestrel's per-turn
    // payload; on openai:plan codex accumulates the full thread server-side
    // and auto-compacts (lossily) when IT fills — which that figure can't
    // see. Surface the real occupancy prominently so a low whole-window
    // reading can't masquerade as a healthy context.
    const ct = status.codex_thread;
    let codexThreadBlock = '';
    if (ct && typeof ct.occupancy_percent === 'number') {
        const ctUtil = Number(ct.occupancy_percent || 0);
        let ctColor;
        if (ctUtil < 50) ctColor = '#22c55e';
        else if (ctUtil < 80) ctColor = '#eab308';
        else if (ctUtil < 95) ctColor = '#f97316';
        else ctColor = '#ef4444';
        const winNote = ct.window_tokens
            ? `${fmt(ct.used_tokens)} / ${fmt(ct.window_tokens)} tokens`
            : `${fmt(ct.used_tokens)} tokens`;
        codexThreadBlock = `
            <div style="margin-bottom:0.5rem;padding:0.75rem;background:${ctColor}15;border-left:3px solid ${ctColor};border-radius:4px">
                <div style="display:flex;justify-content:space-between;align-items:baseline">
                    <div>
                        <div style="font-size:0.7rem;color:var(--text-secondary);text-transform:uppercase">Codex server-side thread</div>
                        <div style="font-size:1.1rem;font-weight:600;color:${ctColor}">${ctUtil.toFixed(1)}% of window</div>
                    </div>
                    <div style="text-align:right;color:var(--text-secondary);font-size:0.85rem">
                        <div>${winNote}</div>
                    </div>
                </div>
                <div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.4rem">
                    On openai:plan, codex holds the conversation thread server-side. This is the real occupancy that triggers compaction — the "Window utilization" below only measures Kestrel's per-turn payload.
                </div>
            </div>
        `;
    }

    return `
        <div style="font-size:0.875rem">
            <div style="display:flex; justify-content:space-between; align-items:baseline; padding-bottom:0.75rem; border-bottom:2px solid var(--border-color); margin-bottom:0.5rem">
                <div>
                    <div style="font-size:0.7rem; color:var(--text-secondary); text-transform:uppercase">Window utilization</div>
                    <div style="font-size:1.5rem; font-weight:600">${(breakdown.utilization_percent || 0).toFixed(1)}%</div>
                </div>
                <div style="text-align:right; color:var(--text-secondary)">
                    <div>${fmt(total)} / ${fmt(budget)} tokens</div>
                    <div style="font-size:0.7rem; margin-top:0.15rem">${_esc(modelLabel)} · reserve ${fmt(breakdown.response_reserve || 0)} · limit ${fmt(breakdown.context_limit || 0)}</div>
                </div>
            </div>
            ${codexThreadBlock}
            ${routeCapBlock}
            ${dynamicSection}
            ${notesBlock}
            ${sessionNote}
        </div>
    `;
}

/**
 * Compact context by sending !compact command.
 * Called from the compact button in the context status indicator.
 */
window.compactContext = async function() {
    if (!messageInput) return;

    // Send the compact command
    const originalValue = messageInput.value;
    messageInput.value = '!compact';
    await sendMessage();

    // Restore original input if user was typing something
    if (originalValue && !originalValue.startsWith('!')) {
        messageInput.value = originalValue;
    }
    autosizeComposer();
}

// ============================================================================
// Message Rendering
// ============================================================================

/**
 * Append a streaming message bubble. Optional paneElement targets a
 * specific agent's detached pane; without it, defaults to the visible
 * (mounted) agent's pane so single-agent and background-pane call sites
 * continue to work without modification. Scroll-syncs only when the
 * write lands on the currently-mounted pane.
 *
 * `role` is not decorative: voice/ui.js `ensureUserTurn` streams the
 * USER's own turn through here (the "Transcribing..." bubble), so the
 * same rule as addMessage applies — a user bubble is the user's own
 * action and forces the tail back into view. Without that, speaking
 * while scrolled up appends the reader's own words off-screen and
 * announces them as unseen content.
 */
export function addMessageStreaming(role, paneElement = null) {
    const target = resolvePaneElement(paneElement);
    const div = document.createElement('div');
    div.className = `message ${role === 'user' ? 'user-message' : 'agent-message'}`;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content streaming';
    contentDiv.textContent = '';

    div.appendChild(contentDiv);
    if (target) {
        target.appendChild(div);
        noteChatAppend(target, { force: role === 'user' });
    }

    return div;
}

function currentModelSelection() {
    const s = deps().state || {};
    const modelSelect = document.getElementById('model-selector');
    const providerSelect = document.getElementById('provider-selector');
    return {
        model: s.selectedModel || modelSelect?.value || '',
        provider: s.selectedVendor || s.selectedProvider || providerSelect?.value || '',
    };
}

function modelFooterShouldRender(model, provider) {
    if (!model && !provider) return false;
    const current = currentModelSelection();
    if (model && current.model && model !== current.model) return true;
    if (provider && current.provider && provider !== current.provider) return true;
    return !current.model && !current.provider;
}

function modelFooterLabel(model, provider) {
    if (model && provider) return `${model} · ${provider}`;
    return model || provider || '';
}

export function renderModelFooterHtml(metadata = {}) {
    const model = String(metadata?.model || '').trim();
    const provider = String(metadata?.provider || '').trim();
    const label = modelFooterLabel(model, provider);
    if (!label || !modelFooterShouldRender(model, provider)) return '';
    return `<div class="message-model-footer">via ${deps().escapeHtml(label)}</div>`;
}

function appendModelFooter(messageDiv, metadata = {}) {
    const html = renderModelFooterHtml(metadata);
    if (html) messageDiv.insertAdjacentHTML('beforeend', html);
}

function renderThinkingBubbles(thinkingItems = []) {
    if (!thinkingItems || thinkingItems.length === 0) return '';
    return thinkingItems.map((item, idx) => {
        const content = typeof item === 'string' ? item : (item.content || '');
        const providerText = typeof item === 'object' && item.provider ? ` · ${item.provider}` : '';
        const provider = escapeThinkingLabel(providerText);
        const rendered = deps().markdown.renderStreamingMarkdown(content);
        return `<details class="thinking-bubble">
            <summary>Thinking ${idx + 1}${provider}</summary>
            <div class="thinking-bubble-content">${rendered}</div>
        </details>`;
    }).join('');
}

function escapeThinkingLabel(text) {
    return String(text || '').replace(/[&<>"']/g, (ch) => ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
    }[ch]));
}

export function updateStreamingMessage(msgDiv, content, paneElement = null, thinkingItems = [], toolEvents = null) {
    msgDiv._streamToolEvents = toolEvents ? toolEvents.map(event => ({ ...event })) : [];
    const contentDiv = msgDiv.querySelector('.message-content');
    if (contentDiv) {
        const thinkingHtml = renderThinkingBubbles(thinkingItems);
        // renderAgentContentHtml handles both cases: tool runs become
        // grouped cards in document order, no tools → a single markdown pass.
        unmountRenderers(contentDiv, { retire: 'children' });
        contentDiv.innerHTML = `${thinkingHtml}${renderAgentContentHtml(content, { streaming: true, toolEvents })}`;
        deps().markdown.highlightCodeBlocks(contentDiv, true);
        // Tool cards may carry feature-renderer wrappers; mount their imperative
        // hooks after the markup is live. Idempotent per element, so re-running on
        // each streaming tick won't double-mount.
        mountToolRenderers(contentDiv);

        // Scroll-sync only when this msgDiv is in the live viewport;
        // detached panes update their `scrollPos` lazily on remount, and
        // their follow state through noteChatAppend.
        const target = paneElement || msgDiv.parentNode;
        noteChatAppend(target);
    }
}

/**
 * Final-render a streaming bubble. `paneOrElement` accepts either a
 * pane element directly or a full pane object — passing the pane lets
 * us defer mermaid rendering when the pane is currently detached. The
 * caller in sendMessage passes the pane; background-pane callers pass
 * nothing and get the visible-pane default (mermaid runs immediately
 * because the pane is already mounted).
 *
 * Note: this no longer calls checkForModelChange(). The shared model
 * selector is a global singleton — letting helpers mutate it from a
 * background-pane finalize would corrupt the visible agent's UI.
 * sendMessage gates that call on isCurrentVisible() instead.
 */
export async function finalizeStreamingMessage(msgDiv, content, paneOrElement = null, opts = {}) {
    // `includePaneArtifacts`: whether to prepend THIS pane's accumulated
    // text-chat stream artifacts (thinking bubbles, tool cards) onto the
    // finalized bubble. Text-chat turns want this; aside turns (a streamed
    // reply rendered into an already-mounted pane out of band) pass the pane
    // for targeting + mermaid deferral but set this false so a prior text
    // turn's thinking/tool cards don't bleed into the aside reply. #1771.
    const includePaneArtifacts = opts.includePaneArtifacts !== false;
    const contentDiv = msgDiv.querySelector('.message-content');
    if (!contentDiv) return;

    contentDiv.classList.remove('streaming');

    // Detect which pane this write lands on so we can choose between
    // running the full markdown finalization (incl. mermaid) now or
    // deferring the mermaid pass until the pane is mounted. mermaid
    // 10+ technically renders on detached nodes, but we've seen
    // flakiness — be conservative and defer.
    let pane = null;
    let paneEl = null;
    if (paneOrElement && typeof paneOrElement === 'object') {
        if (paneOrElement.element) {
            pane = paneOrElement;
            paneEl = paneOrElement.element;
        } else if (paneOrElement.appendChild) {
            paneEl = paneOrElement;
        }
    }
    if (!paneEl) paneEl = msgDiv.parentNode;
    const c = getChatContainer();
    const mounted = !!(c && paneEl && paneEl.parentNode === c);

    // #1659: tool cards come from the pane's accumulated structured events,
    // sliced to the same stream-baseline as ``content`` (#1560) and skipping
    // any already shown in a pre-restart bubble.
    const toolEvents = (pane && includePaneArtifacts) ? paneStreamToolEvents(pane) : null;
    msgDiv._streamToolEvents = toolEvents ? toolEvents.map(event => ({ ...event })) : [];
    const generation = pane?.generation;
    const originalParent = msgDiv.parentNode;
    await finalizeAgentContent(contentDiv, content, toolEvents);
    if ((pane && pane.generation !== generation) || msgDiv.parentNode !== originalParent) return;
    // #1914: thinking bubbles belong to ONE bubble of a multi-bubble (parts)
    // turn, not every sealed segment. ``includeThinking`` (defaults to
    // ``includePaneArtifacts`` so existing callers are unchanged) lets the
    // parts path finalize a pre-part bubble without re-prepending reasoning.
    const includeThinking = opts.includeThinking !== undefined
        ? opts.includeThinking
        : includePaneArtifacts;
    const thinkingItems = (pane && includeThinking && pane.thinkingItems) ? pane.thinkingItems : [];
    if (thinkingItems.length) {
        unmountRenderers(contentDiv, { retire: 'children' });
        contentDiv.innerHTML = `${renderThinkingBubbles(thinkingItems)}${contentDiv.innerHTML}`;
        mountToolRenderers(contentDiv);
        deps().markdown.highlightCodeBlocks(contentDiv, true);
    }
    if (opts.model || opts.provider) {
        appendModelFooter(msgDiv, opts);
    }
    if (!mounted && pane && /```mermaid/.test(content)) {
        // Mark the pane so mountChatPane re-runs the mermaid pass.
        pane.hasUnrenderedMermaid = true;
    }

    noteChatAppend(paneEl);
}

/**
 * Append a non-streaming message bubble. See addMessageStreaming for
 * the paneElement contract; the same default applies. checkForModelChange
 * is intentionally NOT invoked here — see finalizeStreamingMessage.
 */
// Read-only thumbnail strip rendered inside a user bubble (live send + history
// reload). No remove button — that's only on the composer tray. #1662.
export function messageAttachmentsHtml(atts) {
    if (!atts || !atts.length) return '';
    const esc = deps().escapeHtml;
    const items = atts.map((att) => {
        const name = esc(att.name || 'attachment');
        const url = esc(att.url || (att.hash ? `/api/files/${att.hash}` : ''));
        if (att.kind === 'image' && url) {
            return `<a class="msg-attachment" href="${url}" target="_blank"`
                + ` rel="noopener" title="${name}"><img src="${url}" alt="${name}"></a>`;
        }
        return `<a class="msg-attachment msg-attachment-doc" href="${url}"`
            + ` target="_blank" rel="noopener" title="${name}">`
            + `<span aria-hidden="true">&#128196;</span><span>${name}</span></a>`;
    }).join('');
    return `<div class="message-attachments">${items}</div>`;
}

export function appendExternalAssistantLabel(messageDiv, role) {
    if (role !== 'external_assistant') return false;
    messageDiv.dataset.speakerRole = role;
    const label = document.createElement('div');
    label.className = 'message-origin-label';
    label.textContent = 'External assistant · supplied transcript';
    messageDiv.appendChild(label);
    return true;
}

export async function addMessage(role, content, paneElement = null, attachments = null, metadata = null) {
    const target = resolvePaneElement(paneElement);
    const div = document.createElement('div');
    div.className = `message ${role === 'user' ? 'user-message' : 'agent-message'}`;

    const externalAssistant = appendExternalAssistantLabel(div, role);
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    if (role === 'user' || externalAssistant) {
        // User messages: just escape HTML and convert newlines to <br>
        const escaped = content.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        contentDiv.innerHTML = escaped.replace(/\n/g, '<br>');
    } else {
        // Agent messages: use shared markdown utilities
        await finalizeAgentContent(contentDiv, content);
    }

    div.appendChild(contentDiv);
    // #1662: render the turn's attachments as a read-only thumbnail strip in
    // the user bubble.
    if (role === 'user' && attachments && attachments.length) {
        const strip = document.createElement('div');
        strip.innerHTML = messageAttachmentsHtml(attachments);
        if (strip.firstChild) div.appendChild(strip.firstChild);
    }
    if (role !== 'user' && !externalAssistant) {
        appendModelFooter(div, metadata);
    }
    if (target) target.appendChild(div);

    // #2909: a user bubble is the user's own send — snap to it and re-engage
    // following. Correct for history replay too: a freshly loaded pane starts
    // engaged, so replay still ends at the bottom.
    noteChatAppend(target, { force: role === 'user' });
    return div;
}

/** Append plain text without passing transport errors through Markdown/HTML. */
export function addTextMessage(role, content, paneElement = null) {
    const target = resolvePaneElement(paneElement);
    const div = document.createElement('div');
    div.className = `message ${role === 'user' ? 'user-message' : 'agent-message'}`;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.textContent = String(content == null ? '' : content);
    div.appendChild(contentDiv);
    if (target) target.appendChild(div);

    noteChatAppend(target);
    return div;
}

// ============================================================================
// Host extension: custom message-part renderers (#1597 Stage 8)
// ============================================================================

const _partRenderers = {};

/**
 * Register a renderer for a custom message-part content type. The renderer
 * receives the part's `data` and returns either an HTMLElement or an HTML
 * string. The host owns the markup and its sanitization (e.g. Frinz's selfie
 * <img>). Additive: the standalone console registers none.
 */
export function registerPartRenderer(type, fn) {
    if (type && typeof fn === 'function') _partRenderers[type] = fn;
}

/**
 * Append a host-rendered part as an agent message bubble in the active pane
 * (or `paneElement` if given). Mirrors addMessage()'s bubble/pane/scroll
 * machinery, but fills the content from the registered renderer instead of
 * running markdown — so an image (selfie), citation card, A2A artifact, etc.
 * renders verbatim. Falls back to escaped text when no renderer is registered.
 */
export function appendMessagePart(type, data, paneElement = null) {
    const target = resolvePaneElement(paneElement);
    const div = document.createElement('div');
    div.className = 'message agent-message';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    // Owner-agent context (#2081): a part belongs to the agent whose pane it
    // lands in — NOT whatever host agent is selected when the renderer runs.
    // The pane element carries ``dataset.agent`` (see getOrCreateChatPane), so
    // a live stream painting into a detached pane, or a history replay while
    // the selection has since changed, still resolves the RIGHT agent's state
    // (e.g. a ``channel_link`` QR URL). Absent (standalone null-key pane) →
    // ``undefined``, and ``buildAgentUrlFor`` falls back to the selection.
    const paneRoot = target && typeof target.closest === 'function'
        ? target.closest('.chat-container-pane')
        : null;
    const ownerAgent = paneRoot && paneRoot.dataset ? paneRoot.dataset.agent : undefined;
    // Feature matching, rendering and mounting need this same owner context.
    // Mount runs before attachment, so its root cannot discover the pane yet.
    const ownerPane = findPaneForElement(target);
    const sessionId = ownerPane?.sessionId ?? null;
    const partContext = { type, ownerAgent, paneElement: target, sessionId,
        isCurrentChat: () => !!ownerPane && ownerPane.sessionId === sessionId && target.isConnected };

    const renderer = _partRenderers[type];
    // Two distinct trust levels (#2038 ticket 06), kept distinct:
    //   1. HOST/embedder part (registerPartRenderer): host-trusted markup, host
    //      owns sanitization, written via innerHTML / appended as a Node. The
    //      documented, intentional contract for code the embedder ships. First.
    //   2. FEATURE content-type renderer (registerRenderer match.contentType):
    //      renders non-author-trusted payload, MUST go through core
    //      sanitization via the inert-string contract. Consulted only when no
    //      host renderer claims the type, so the host contract is unchanged.
    const featureRenderer = renderer ? null : findContentTypeRenderer(type, partContext);
    if (renderer) {
        try {
            const out = renderer(data, partContext);
            // Duck-type the Node check (nodeType) so it's realm-safe — a part
            // built in another window/iframe still appends — rather than
            // `instanceof Node` (consistent with registerHeaderAction, #1650).
            const outIsNode =
                out && typeof out === 'object' && typeof out.nodeType === 'number';
            if (outIsNode) contentDiv.appendChild(out);
            else contentDiv.innerHTML = String(out == null ? '' : out);
        } catch (err) {
            // A throwing host part-renderer (third-party embedder code) must
            // not abort message rendering for the whole conversation (#1644).
            // Degrade to escaped text and log, so one bad renderer is isolated.
            console.error(`part renderer for "${type}" threw:`, err);
            contentDiv.textContent = String(data == null ? '' : data);
        }
    } else if (featureRenderer) {
        const sanitize = (deps().markdown && deps().markdown.sanitizeHtml) || null;
        const safe = typeof sanitize === 'function'
            ? renderToSafeHtml(featureRenderer, data, partContext, sanitize, _rendererAttrEscape)
            : null;
        if (safe != null) {
            contentDiv.innerHTML = safe;
            mountToolRenderers(contentDiv, partContext);
        } else {
            // Bad renderer output (non-string) or missing sanitizer — fail
            // closed to escaped text rather than risk unsanitized markup.
            contentDiv.textContent = String(data == null ? '' : data);
        }
    } else {
        // No renderer registered — degrade to safe escaped text.
        contentDiv.textContent = String(data == null ? '' : data);
    }

    div.appendChild(contentDiv);
    if (target) target.appendChild(div);

    noteChatAppend(target);
    return div;
}

// ============================================================================
// Model Management (uses SharedModelSelector from /shared/model-selector/)
// ============================================================================

/**
 * Refresh the model-settings header button so it shows the ACTIVE model at a
 * glance (#2419) — e.g. "GPT-5.6 Luna · Plan", or "Auto — currently
 * gpt-5.6-luna" when the preference is auto (making auto-drift observable).
 *
 * Reads the same resolved state the popover drives via ``getSummary()`` so the
 * button never disagrees with the panel. CSS handles truncation on narrow
 * headers; the full label rides in the span's title for hover. Falls back to
 * the static "Model settings" before a model resolves.
 */
export function updateModelSettingsSummary(selector = sharedModelSelector) {
    const summaryEl = el('model-settings-summary');
    if (!summaryEl || !selector || typeof selector.getSummary !== 'function') return;
    const { label } = selector.getSummary();
    const text = label || 'Model settings';
    summaryEl.textContent = text;
    summaryEl.title = text;
}

/**
 * Initialize the shared model selector component
 */
export async function loadModels(expectedAgent = deps().api.getHostAgent()) {
    const isCurrent = () => deps().api.getHostAgent() === expectedAgent;
    // #879: model selector lives in the chat header — skip when chat is off.
    if (!deps().api.hasCapability('chat')) return;
    // Check if SharedModelSelector is available (loaded via script tag)
    const ModelSelector = deps().ModelSelector;
    if (!ModelSelector) {
        console.error('SharedModelSelector not loaded. Include /shared/model-selector/index.js');
        return;
    }

    // Blank the dropdowns IMMEDIATELY before building the new selector. Without
    // this, the previous agent's options remain in the DOM while the async
    // /api/models + /api/model/current round-trips for the new agent complete,
    // and the user briefly sees the previous agent's vendor/model (the "flash"
    // Jason saw when switching agents).
    for (const id of ['provider-selector', 'route-selector', 'model-selector']) {
        const element = el(id);
        if (element) {
            element.innerHTML = '<option value="">Loading…</option>';
            element.value = '';
            if (id === 'route-selector') element.style.display = 'none';
        }
    }

    // Reset the header button label too (#2419). The dropdowns are blanked
    // above, but the summary span still holds the PREVIOUS agent's resolved
    // model until the new selector's init() finishes its async
    // /api/models + /api/model/current round-trips. selectAgent() flips
    // routing before awaiting loadModels(), so without this reset the header
    // briefly shows the old agent's model under the new agent's name.
    const summaryEl = el('model-settings-summary');
    if (summaryEl) {
        summaryEl.textContent = 'Model settings';
        summaryEl.title = 'Model settings';
    }

    // Create the shared model selector instance. The selector's own catalog
    // reads use pinned URLs/auth headers; commits use requestForAgent below so
    // they also share the canonical auth-retry and ApiError path.
    const nextModelSelector = new ModelSelector({
        providerSelectId: 'provider-selector',
        routeSelectId: 'route-selector',
        upstreamSelectId: 'upstream-selector',
        modelSelectId: 'model-selector',
        apiEndpoint: deps().api.buildAgentUrl('/api/models'),
        currentModelEndpoint: deps().api.buildAgentUrl('/api/model/current'),
        storagePrefix: `kestrel_${deps().api.getHostAgent() || 'default'}`,
        getAuthHeader: async () => await deps().api.applyAuth({}),
        isCurrent,
        onModelChange: async (vendor, model, isInitialLoad, route) => {
            if (isInitialLoad) return;

            // Direct REST call to /api/model/set — NOT a chat message. The old
            // flow (write "!model-set ..." to messageInput, sendMessage) went
            // through the chat stream, so switching agents mid-stream left the
            // response's MODEL_CHANGED marker to land on whatever selector was
            // currently visible, corrupting state across agents.
            //
            // We capture the host agent at dispatch time and discard the
            // response if the user has switched agents before it lands.
            const dispatchAgent = deps().api.getHostAgent();

            // Persist vendor/route/model in chat state immediately so the UI
            // reflects the user's intent without waiting for the round-trip.
            deps().state.selectedModel = model;
            deps().state.selectedProvider = vendor;    // legacy name retained
            deps().state.selectedVendor = vendor;
            deps().state.selectedRoute = route || null;

            // Reflect the just-picked model on the header button immediately
            // (#2419) — the selector already flipped off its auto flag.
            updateModelSettingsSummary();

            const body = { vendor, model };
            if (route) body.route = route;
            // On failure the optimistic header/state above is a lie — revert
            // everything to server truth. syncWithServer() also restores the
            // selector's _lastSyncedSelection, re-arming its commit gate so
            // re-picking the same model fires a fresh POST instead of being
            // diffed away as "already matches the server".
            const revertToServerTruth = async () => {
                if (deps().api.getHostAgent() !== dispatchAgent) return;
                // A newer pick may have superseded this request while it was
                // in flight — reverting then would clobber that selection (and
                // its own success/failure handling). Only revert while the
                // selector still shows the pick that failed.
                const cur = sharedModelSelector?.getSelection?.();
                if (!cur || cur.model !== model || cur.vendor !== vendor) return;
                // Route too: a newer pick can differ only by route. A null
                // selection route means "the vendor's only route" (the commit
                // path canonicalized it to this request's route), so null
                // counts as matching.
                if ((cur.route || route) !== route) return;
                await sharedModelSelector?.syncWithServer?.();
                const sel = sharedModelSelector?.getSelection?.();
                if (sel) {
                    deps().state.selectedModel = sel.model;
                    deps().state.selectedProvider = sel.vendor;
                    deps().state.selectedVendor = sel.vendor;
                    deps().state.selectedRoute = sel.route || null;
                }
                updateModelSettingsSummary();
            };

            try {
                await deps().api.requestForAgent('/api/model/set', {
                    method: 'POST',
                    body: JSON.stringify(body),
                }, dispatchAgent);
                if (deps().api.getHostAgent() !== dispatchAgent) {
                    // User switched agents before the server acked. Silently
                    // succeed — the change on dispatchAgent is persisted; don't
                    // overwrite the NEW agent's state.
                    return;
                }
                // No UI update needed here: the selector already reflects the
                // user's click; the server is the source of truth from here on.
            } catch (e) {
                const detail = e && e.message ? e.message : 'Request failed.';
                console.warn(`set model request error (${dispatchAgent}):`, detail);
                deps().toast?.error?.(`Could not set model ${model}: ${detail}`);
                await revertToServerTruth();
            }
        }
    });

    // Initialize - loads models, binds events, syncs with server
    await nextModelSelector.init();
    if (!isCurrent() || !nextModelSelector.allModelsData) {
        nextModelSelector.destroy?.();
        return;
    }
    sharedModelSelector?.destroy?.();
    sharedModelSelector = nextModelSelector;

    // Expose globally so other modules (identity.js) can auto-switch on privacy change
    window._sharedModelSelector = sharedModelSelector;

    // Forward runtime capability changes to the selector's claim registry once
    // (#2047). A feature that has seized the selector declares the capability
    // backing its claim; the registry auto-releases the claim when that
    // capability is disabled at runtime. The closure reads the live
    // `sharedModelSelector` binding, so it always targets the current selector
    // across rebuilds. Generic — no feature is named here.
    if (!_selectorClaimAutoReleaseWired) {
        _selectorClaimAutoReleaseWired = true;
        bus.on('capabilities:changed', (payload) => {
            if (sharedModelSelector && sharedModelSelector.claims) {
                sharedModelSelector.claims.onCapabilitiesChanged(payload);
            }
        });
    }

    // Update state with initial selection (both provider and model)
    const selection = sharedModelSelector.getSelection();
    deps().state.selectedModel = selection.model;
    deps().state.selectedProvider = selection.provider;

    // Seed the header button with the resolved active model (#2419).
    updateModelSettingsSummary();

    // Announce that the shared selector is (re)built so features that decorate
    // or temporarily seize it can (re)attach (#2047). chat.js itself stays
    // feature-agnostic: it publishes the event, it does not know who listens.
    UI.emit('model-selector:ready', { selector: sharedModelSelector });

    // Embeddings section (#2263/#2264) — reads/writes the embedding-settings
    // API and lists only embedding-capable routes surfaced by /api/models.
    const EmbeddingSelectorCtor = deps().EmbeddingSelector;
    if (EmbeddingSelectorCtor && el('embedding-mode-selector')) {
        const nextEmbeddingSelector = new EmbeddingSelectorCtor({
            settingsEndpoint: deps().api.buildAgentUrl('/api/embedding/settings'),
            modelsEndpoint: deps().api.buildAgentUrl('/api/embedding/models'),
            routeModelEndpoint: deps().api.buildAgentUrl('/api/embedding/route-model'),
            verifyEndpoint: deps().api.buildAgentUrl('/api/embedding/space/verify'),
            modeSelectId: 'embedding-mode-selector',
            routeSelectId: 'embedding-route-selector',
            universalId: 'embedding-universal',
            modelSelectId: 'embedding-model-selector',
            setupStatusId: 'embedding-setup-status',
            dimReadoutId: 'embedding-dim-readout',
            warningId: 'embedding-dim-warning',
            sharedSpaceId: 'embedding-shared-space',
            reindexButtonId: 'embedding-reindex-button',
            reindexStatusId: 'embedding-reindex-status',
            reindexEndpoint: deps().api.buildAgentUrl('/api/embedding/reindex'),
            getAuthHeader: async () => await deps().api.applyAuth({}),
            isCurrent,
            invalidateModelCatalog: () => sharedModelSelector?.invalidateCatalog?.(),
            getEmbeddingRoutes: () => {
                const routes = (sharedModelSelector?.allModelsData?.routes) || [];
                return routes
                    .filter(r => r.supports_embeddings)
                    // #2337 — carry locality so the section can label each route's
                    // hidden tradeoff (cloud-only degrades private sessions).
                    .map(r => ({
                        vendor: r.vendor,
                        route: r.route,
                        is_local: r.is_local,
                        is_cloud: r.is_cloud,
                        // #2417 — carry the route's resolved dim so the embeddings
                        // section can mark a dim-incompatible route ("needs
                        // migration") before the operator selects it.
                        embedding_dim: r.embedding_dim,
                    }));
            },
        });
        await nextEmbeddingSelector.init();
        if (!isCurrent()) {
            nextEmbeddingSelector.destroy?.();
            return;
        }
        embeddingSelector?.destroy?.();
        embeddingSelector = nextEmbeddingSelector;
        window._embeddingSelector = embeddingSelector;
    }

    // The single toolbar button that toggles the two-section popover. Built
    // once; it targets the live panel across selector rebuilds. Respects the
    // configured overlay root so scoped embeds aren't clipped (#2233).
    const PopoverCtor = deps().ModelSettingsPopover;
    if (PopoverCtor && !modelSettingsPopover && el('model-settings-button') && el('model-settings-panel')) {
        modelSettingsPopover = new PopoverCtor({
            buttonId: 'model-settings-button',
            panelId: 'model-settings-panel',
            getOverlayRoot: () => getOverlayRoot(),
        });
        window._modelSettingsPopover = modelSettingsPopover;
    }
}

/**
 * Check for model change events from agent responses
 * and update the selector accordingly
 */
function checkForModelChange(content) {
    if (sharedModelSelector) {
        const changed = sharedModelSelector.checkForModelChange(content);
        if (changed) {
            // Update state with both provider and model
            const selection = sharedModelSelector.getSelection();
            deps().state.selectedModel = selection.model;
            deps().state.selectedProvider = selection.provider;

            // Keep the header button in sync with the mid-session change (#2419).
            updateModelSettingsSummary();

            // Visual feedback on model selector
            const modelSelect = el('model-selector');
            if (modelSelect) {
                modelSelect.style.transition = 'background-color 0.3s';
                modelSelect.style.backgroundColor = '#22c55e33';
                setTimeout(() => {
                    modelSelect.style.backgroundColor = '';
                }, 1000);
            }
        }
    }
}

/**
 * Re-sync the model selector from the server when the AGENT changed the model
 * via its ``set_model`` tool (#2068).
 *
 * The user-driven REST path and a streamed assistant message both carry the
 * ``MODEL_CHANGED:`` marker in the assistant text, which ``checkForModelChange``
 * consumes. But when the LLM calls the ``set_model`` tool, that marker lands in
 * the rendered tool-result card — NOT in the streamed assistant text — so the
 * selector goes stale. The server state is already updated, so the most robust
 * fix is to re-fetch ``/api/model/current`` whenever this turn invoked
 * ``set_model``. Keyed on the structured tool events (``pane.toolEvents``),
 * which is reset per turn, rather than scraping marker text out of a card.
 *
 * @param {object} pane - The chat pane whose turn just completed.
 * @param {object} [selector] - Selector to re-sync; defaults to the module
 *   ``sharedModelSelector`` (the default is read at call time). Parameterized
 *   so the detection logic is unit-testable without mounting the selector.
 */
export async function syncSelectorIfModelToolUsed(pane, selector = sharedModelSelector) {
    if (!selector || !pane) return;
    const events = pane.toolEvents || [];
    const usedSetModel = events.some(
        (e) => e && (e.name === 'set_model' || e.tool === 'set_model'),
    );
    if (!usedSetModel) return;
    await selector.syncWithServer();
    deps().state.selectedModel = selector.selectedModel;
    deps().state.selectedProvider = selector.selectedProvider;
    deps().state.selectedVendor = selector.selectedProvider;
    deps().state.selectedRoute = selector.selectedRoute || null;
    // The agent's set_model tool may have pinned OR cleared-to-auto the model;
    // syncWithServer re-read is_auto, so refresh the header button now (#2419).
    updateModelSettingsSummary(selector);
}

// ============================================================================
// Composer auto-grow
// ============================================================================

/**
 * Grow the composer textarea with its content, capped at a configurable
 * fraction of the chat panel height (`--composer-max-height-pct`, a
 * unitless percentage read off the textarea's computed style, default
 * 40). Past the cap the textarea keeps its max height and scrolls
 * internally.
 *
 * Must be called after every programmatic `messageInput.value` write
 * (draft restore, send-clear, command insertion), not just on input
 * events, so the height always tracks the actual content.
 */
function autosizeComposer() {
    if (!messageInput) return;
    // Pure layout enhancement — skip in environments without layout
    // APIs (minimal-DOM embedders, the node:test frontend harness).
    if (typeof getComputedStyle !== 'function'
        || typeof messageInput.closest !== 'function') return;
    const pct = parseFloat(
        getComputedStyle(messageInput).getPropertyValue('--composer-max-height-pct')
    ) || 40;
    // Measure against the whole chat panel, not #chat-container: the
    // message container shrinks as the composer grows, which would feed
    // the cap back into itself.
    const panel = messageInput.closest('.panel') || document.body;
    const panelHeight = panel.clientHeight || window.innerHeight;
    const maxPx = Math.floor(panelHeight * pct / 100);
    // Collapse to content height, then measure. scrollHeight excludes
    // borders, which height: (border-box) includes — compensate or the
    // textarea gains a phantom internal scrollbar.
    messageInput.style.height = 'auto';
    const border = messageInput.offsetHeight - messageInput.clientHeight;
    const contentPx = messageInput.scrollHeight + border;
    messageInput.style.height = Math.min(contentPx, maxPx) + 'px';
    messageInput.style.overflowY = contentPx > maxPx ? 'auto' : 'hidden';
}

// ============================================================================
// Command Autocomplete
// ============================================================================

function handleInput(e) {
    autosizeComposer();
    const value = e.target.value;

    if (value === '!' || value.match(/\s!$/)) {
        showCommandAutocomplete('');
    } else if (value.startsWith('!') && !value.includes(' ')) {
        showCommandAutocomplete(value.substring(1));
    } else {
        hideCommandAutocomplete();
    }
}

function handleKeydown(e) {
    const dropdown = autocompleteEl();

    if (dropdown) {
        if (e.key === 'ArrowDown') {
            e.preventDefault();
            navigateAutocomplete(1);
            return;
        }
        if (e.key === 'ArrowUp') {
            e.preventDefault();
            navigateAutocomplete(-1);
            return;
        }
        if (e.key === 'Tab' || (e.key === 'Enter' && autocompleteSelectedIndex >= 0)) {
            e.preventDefault();
            if (selectHighlightedCommand()) return;
            if (e.key === 'Tab') {
                highlightCommand(0);
                selectHighlightedCommand();
                return;
            }
        }
        if (e.key === 'Escape') {
            e.preventDefault();
            hideCommandAutocomplete();
            return;
        }
    }

    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
}

function showCommandAutocomplete(filter = '') {
    hideCommandAutocomplete();

    if (!messageInput) return;

    const filterLower = filter.toLowerCase();
    const filteredCommands = deps().commands.filter(c =>
        c.cmd.toLowerCase().includes(filterLower) ||
        c.description.toLowerCase().includes(filterLower)
    );

    if (filteredCommands.length === 0) return;

    const rect = messageInput.getBoundingClientRect();

    const dropdown = document.createElement('div');
    dropdown.id = 'command-autocomplete';
    dropdown.style.cssText = `
        position: fixed;
        bottom: ${window.innerHeight - rect.top + 8}px;
        left: ${rect.left}px;
        width: ${rect.width}px;
        max-height: 300px;
        overflow-y: auto;
        background: var(--bg-secondary);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        box-shadow: 0 -4px 20px rgba(0,0,0,0.15);
        z-index: 1000;
    `;

    dropdown.innerHTML = `
        <div style="padding: 0.5rem 0.75rem; border-bottom: 1px solid var(--border-color); font-size: 0.75rem; color: var(--text-tertiary);">
            Commands ${filter ? `matching "${filter}"` : '(type to filter)'}
        </div>
        ${filteredCommands.map((cmd, idx) => `
            <div class="command-option" data-index="${idx}" data-cmd="${cmd.cmd}" style="
                padding: 0.625rem 0.75rem;
                cursor: pointer;
                display: flex;
                align-items: center;
                gap: 0.75rem;
                transition: background 0.1s;
            ">
                <code style="
                    background: var(--bg-tertiary);
                    padding: 0.25rem 0.5rem;
                    border-radius: 4px;
                    font-size: 0.8rem;
                    font-weight: 500;
                    color: var(--accent-color);
                    white-space: nowrap;
                ">${cmd.cmd}${cmd.args ? ' <span style="color: var(--text-tertiary);">' + cmd.args + '</span>' : ''}</code>
                <span style="font-size: 0.8rem; color: var(--text-secondary); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${cmd.description}</span>
            </div>
        `).join('')}
    `;

    dropdown.querySelectorAll('.command-option').forEach(opt => {
        opt.addEventListener('click', () => selectCommand(opt.dataset.cmd));
        opt.addEventListener('mouseover', () => {
            highlightCommand(parseInt(opt.dataset.index));
        });
    });

    document.body.appendChild(dropdown);
    autocompleteSelectedIndex = -1;
}

function hideCommandAutocomplete() {
    const existing = autocompleteEl();
    if (existing) existing.remove();
    autocompleteSelectedIndex = -1;
}

function highlightCommand(index) {
    const dropdown = autocompleteEl();
    if (!dropdown) return;

    const options = dropdown.querySelectorAll('.command-option');
    options.forEach((opt, i) => {
        opt.style.background = i === index ? 'var(--bg-tertiary)' : 'transparent';
    });
    autocompleteSelectedIndex = index;
}

function selectCommand(cmd) {
    if (!messageInput) return;

    const cmdInfo = deps().commands.find(c => c.cmd === cmd);

    messageInput.value = cmd + ' ';
    autosizeComposer();
    messageInput.focus();
    hideCommandAutocomplete();

    if (cmdInfo && cmdInfo.args && cmdInfo.args.startsWith('<')) {
        messageInput.setSelectionRange(messageInput.value.length, messageInput.value.length);
    }
}

function navigateAutocomplete(direction) {
    const dropdown = autocompleteEl();
    if (!dropdown) return false;

    const options = dropdown.querySelectorAll('.command-option');
    if (options.length === 0) return false;

    let newIndex = autocompleteSelectedIndex + direction;
    if (newIndex < 0) newIndex = options.length - 1;
    if (newIndex >= options.length) newIndex = 0;

    highlightCommand(newIndex);
    options[newIndex].scrollIntoView({ block: 'nearest' });

    return true;
}

function selectHighlightedCommand() {
    const dropdown = autocompleteEl();
    if (!dropdown || autocompleteSelectedIndex < 0) return false;

    const options = dropdown.querySelectorAll('.command-option');
    if (options[autocompleteSelectedIndex]) {
        selectCommand(options[autocompleteSelectedIndex].dataset.cmd);
        return true;
    }
    return false;
}

// ============================================================================
// New Chat / Clear Chat
// ============================================================================

/**
 * Clear the chat and start fresh (called via onclick from HTML)
 */
function clearChat() {
    if (!chatContainer) return;

    const host = deps().api.getHostAgent();
    // Claim the pane from this instant, not from when the mint starts: the
    // delegation below crosses a dynamic import, and a conversation-list
    // refresh resolving in that gap would find an empty, session-less pane
    // and auto-load history straight back into the chat the user just
    // cleared. Whoever mints the session owns clearing this.
    setPaneAwaitingNewSession(host, true);

    // Clear ONLY the visible agent's pane and bump that agent's
    // pane-local generation. Other agents' panes (and their in-flight
    // streams) are untouched. The pane is left empty — no placeholder.
    wipeAgentChatPane(host);

    // Clear message input
    if (messageInput) {
        messageInput.value = '';
        autosizeComposer();
        messageInput.focus();
    }

    // Optionally start a new conversation in the backend
    import('./history.js').then(module => {
        if (window.startNewConversation) {
            // Owns the claim from here — it clears it when the session lands
            // or the mint fails.
            window.startNewConversation();
        } else {
            // Nothing will mint a session, so nothing else will clear the
            // claim; releasing it here keeps auto-load from being suppressed
            // on this pane for the rest of the session.
            setPaneAwaitingNewSession(host, false);
        }
    }).catch(() => {
        // history.js not loaded, that's OK — but the claim must not outlive
        // the attempt.
        setPaneAwaitingNewSession(host, false);
    });

    deps().toast.success('Chat cleared');
}

window.clearChat = clearChat;
