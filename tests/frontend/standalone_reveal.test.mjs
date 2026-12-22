// #2229/#2350: the standalone console is chat-first — the static `.nav-tabs`
// strip starts hidden and an app-level "Advanced" toggle (in the top nav bar's
// `.nav-status` area, frinz-placement parity per #2350) reveals the
// capability-gated strip through the SAME reveal implementation the embeddable
// `mountPanels` host uses (`Panels.initReveal`). These tests drive that shared
// helper against the REAL index.html markup (hidden nav strip +
// `#advanced-toggle-btn`), exactly as identity.js wires it at boot, and cover:
//   - boot starts COLLAPSED with the toggle present + aria-pressed=false;
//   - reveal/collapse roundtrip incl. aria + return-to-Chat;
//   - persistence across a "reload" (destroy + re-init reads localStorage);
//   - single-tab console → no visible toggle;
//   - mountPanels reveal persistence (embeds inherit the same behavior).

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { JSDOM } from 'jsdom';

const here = dirname(fileURLToPath(import.meta.url));
const indexHtml = readFileSync(
    resolve(here, '../../kestrel_sovereign/static/index.html'),
    'utf8',
);

// A Map-backed localStorage so a "reload" (a second initReveal against a fresh
// DOM) can read what the first run persisted.
function makeStore(seed = {}) {
    const m = new Map(Object.entries(seed));
    return {
        getItem: (k) => (m.has(k) ? m.get(k) : null),
        setItem: (k, v) => { m.set(k, String(v)); },
        removeItem: (k) => { m.delete(k); },
        _map: m,
    };
}

// Boot the real console markup into a fresh JSDOM and expose the standalone
// reveal wiring inputs (the hidden nav strip + the chat-header Advanced button).
function bootConsole(store) {
    const dom = new JSDOM(indexHtml, { url: 'http://localhost/' });
    globalThis.window = dom.window;
    globalThis.document = dom.window.document;
    globalThis.Node = dom.window.Node;
    globalThis.MutationObserver = dom.window.MutationObserver;
    globalThis.location = dom.window.location;
    globalThis.localStorage = store;
    if (!globalThis.CSS || typeof globalThis.CSS.escape !== 'function') {
        globalThis.CSS = { escape: (s) => String(s).replace(/[^a-zA-Z0-9_-]/g, '\\$&') };
    }
    const navEl = dom.window.document.querySelector('.nav-tabs');
    const toggle = dom.window.document.getElementById('advanced-toggle-btn');
    const navStatus = dom.window.document.querySelector('nav .nav-status');
    return { dom, navEl, toggle, navStatus };
}

// api.js (imported transitively by mount-panels.js) constructs its client from
// these globals AT IMPORT TIME, so seed them from a bootstrap DOM first.
const _bootDom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' });
globalThis.window = _bootDom.window;
globalThis.document = _bootDom.window.document;
globalThis.Node = _bootDom.window.Node;
globalThis.MutationObserver = _bootDom.window.MutationObserver;
globalThis.location = _bootDom.window.location;
if (!globalThis.CSS || typeof globalThis.CSS.escape !== 'function') {
    globalThis.CSS = { escape: (s) => String(s).replace(/[^a-zA-Z0-9_-]/g, '\\$&') };
}
globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
globalThis.localStorage = makeStore();
globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => ({}) });

const Panels = (await import('../../kestrel_sovereign/static/js/ui-ext/panels.js')).default;
const { mountPanels } = await import('../../kestrel_sovereign/static/js/ui-ext/mount-panels.js');

function stubApi(caps = {}) {
    return { hasCapability: (k) => caps[k] !== false };
}

// --- index.html static contract --------------------------------------------

test('index.html ships the nav strip hidden and an Advanced toggle button', () => {
    const { navEl, toggle } = bootConsole(makeStore());
    // The tab strip starts hidden so the console is chat-first before JS runs.
    assert.match(navEl.getAttribute('style') || '', /display:\s*none/,
        'nav-tabs strip starts hidden in markup');
    // The Advanced toggle exists in the app nav bar, starts hidden + collapsed,
    // and carries the i18n label key (no existing key renamed — #2180 lesson).
    assert.ok(toggle, '#advanced-toggle-btn present in the nav bar');
    assert.match(toggle.getAttribute('style') || '', /display:\s*none/,
        'toggle starts hidden until the shared code decides');
    assert.equal(toggle.getAttribute('aria-pressed'), 'false', 'starts un-pressed');
    assert.ok(toggle.querySelector('[data-label-key="btn_advanced"]'),
        'toggle label carries the btn_advanced i18n key');
});

// #2350: the toggle governs the whole workspace (tab strip), so it lives on the
// app-level top nav bar (`.nav-status`), matching frinz placement — NOT in the
// chat pane header.
test('index.html places the Advanced toggle in the app nav bar, not the chat header', () => {
    const { toggle, navStatus } = bootConsole(makeStore());
    assert.ok(navStatus, 'nav .nav-status area present');
    assert.ok(navStatus.contains(toggle),
        '#advanced-toggle-btn lives in the top nav bar .nav-status area');
    // Guard against regression: it must not be back inside the chat header.
    assert.equal(toggle.closest('.chat-header'), null,
        'toggle is no longer in the chat-header left group');
});

// --- standalone reveal wiring (Panels.initReveal, as identity.js calls it) ---

test('standalone boot starts collapsed: nav hidden, toggle shown + aria-pressed=false, chat active', () => {
    const { navEl, toggle } = bootConsole(makeStore());
    const activated = [];
    const handle = Panels.initReveal({
        navEl,
        activate: (id) => activated.push(id),
        anchor: toggle,
        storageKey: 'kestrel:console-advanced',
    });

    assert.ok(handle, 'reveal handle created');
    assert.equal(handle.revealed, false, 'starts collapsed');
    assert.equal(navEl.style.display, 'none', 'tab strip hidden while collapsed');
    // The pre-existing header button is adopted as the toggle and made visible
    // (the console has many tabs, so there IS something to reveal).
    assert.notEqual(toggle.style.display, 'none', 'toggle shown when >1 tab exists');
    assert.equal(toggle.getAttribute('aria-pressed'), 'false', 'aria-pressed=false collapsed');
    // Collapsed activates the leading (Chat) tab.
    assert.equal(activated[0], 'chat', 'chat is the leading tab activated on boot');

    handle.destroy();
});

test('reveal/collapse roundtrip: click shows the strip, aria tracks, collapse returns to Chat', () => {
    const { dom, navEl, toggle } = bootConsole(makeStore());
    const activated = [];
    const handle = Panels.initReveal({
        navEl,
        activate: (id) => activated.push(id),
        anchor: toggle,
        storageKey: 'kestrel:console-advanced',
    });

    toggle.dispatchEvent(new dom.window.Event('click'));
    assert.equal(handle.revealed, true, 'revealed after click');
    assert.notEqual(navEl.style.display, 'none', 'strip shown when revealed');
    assert.equal(toggle.getAttribute('aria-pressed'), 'true', 'aria-pressed=true revealed');
    // The Chat tab still leads the strip.
    const tabIds = [...navEl.querySelectorAll('.nav-tab')].map((t) => t.dataset.panel);
    assert.equal(tabIds[0], 'chat', 'Chat leads the revealed strip');

    activated.length = 0;
    toggle.dispatchEvent(new dom.window.Event('click'));
    assert.equal(handle.revealed, false, 'collapsed after second click');
    assert.equal(navEl.style.display, 'none', 'strip hidden again');
    assert.equal(toggle.getAttribute('aria-pressed'), 'false', 'aria-pressed=false collapsed');
    assert.equal(activated[activated.length - 1], 'chat', 'collapsing returns to the Chat tab');

    handle.destroy();
});

test('revealed state persists across a reload (localStorage)', () => {
    const store = makeStore();

    // First "load": operator reveals the strip.
    let boot = bootConsole(store);
    let handle = Panels.initReveal({
        navEl: boot.navEl,
        activate: () => {},
        anchor: boot.toggle,
        storageKey: 'kestrel:console-advanced',
    });
    handle.toggleReveal(true);
    assert.equal(store.getItem('kestrel:console-advanced'), '1', 'reveal persisted');
    handle.destroy();

    // Second "load" (fresh DOM, same store): the console comes up REVEALED.
    boot = bootConsole(store);
    handle = Panels.initReveal({
        navEl: boot.navEl,
        activate: () => {},
        anchor: boot.toggle,
        storageKey: 'kestrel:console-advanced',
    });
    assert.equal(handle.revealed, true, 'persisted reveal restored on reload');
    assert.notEqual(boot.navEl.style.display, 'none', 'strip shown after restore');
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'true', 'toggle reflects restored state');
    handle.destroy();
});

test('collapsed is the persisted default when nothing was stored', () => {
    const boot = bootConsole(makeStore());
    const handle = Panels.initReveal({
        navEl: boot.navEl,
        activate: () => {},
        anchor: boot.toggle,
        storageKey: 'kestrel:console-advanced',
    });
    assert.equal(handle.revealed, false, 'no stored preference → collapsed');
    handle.destroy();
});

test('single-tab console: the Advanced toggle is hidden (nothing to reveal)', () => {
    const boot = bootConsole(makeStore());
    // Reduce the strip to the single Chat tab (every capability gated off).
    boot.navEl.querySelectorAll('.nav-tab').forEach((t) => {
        if (t.dataset.panel !== 'chat') t.remove();
    });
    const handle = Panels.initReveal({
        navEl: boot.navEl,
        activate: () => {},
        anchor: boot.toggle,
        storageKey: 'kestrel:console-advanced',
    });
    assert.equal(boot.toggle.style.display, 'none', 'toggle hidden with a single tab');
    assert.equal(handle.revealed, false, 'nothing revealed');
    assert.equal(boot.navEl.classList.contains('panels-collapsed'), false,
        'a console without a usable toggle keeps its agent controls');
    handle.destroy();
});

// --- mountPanels persistence (embeds inherit the same reveal) ---------------

test('mountPanels reveal persists to localStorage and restores on remount (#2229)', async () => {
    Panels._reset();
    const store = makeStore();
    const boot = bootConsole(store); // sets globalThis.localStorage = store
    const container = boot.dom.window.document.createElement('div');
    boot.dom.window.document.body.appendChild(container);

    const chatEl = boot.dom.window.document.createElement('div');
    chatEl.id = 'host-chat';

    let handle = await mountPanels(container, {
        api: stubApi(),
        loadFeatures: false,
        wireRuntime: false,
        hostTabs: [{ panelId: 'chat', label: 'Chat', element: chatEl }],
        reveal: { toggleLabel: 'Advanced', storageKey: 'kestrel:embed-advanced' },
    });
    handle.toggleReveal(true);
    assert.equal(store.getItem('kestrel:embed-advanced'), '1', 'embed reveal persisted');
    handle.destroy();

    // Remount with the SAME storage key: reveal state restored from localStorage
    // (no explicit toggleReveal call needed).
    Panels._reset();
    const chatEl2 = boot.dom.window.document.createElement('div');
    chatEl2.id = 'host-chat';
    handle = await mountPanels(container, {
        api: stubApi(),
        loadFeatures: false,
        wireRuntime: false,
        hostTabs: [{ panelId: 'chat', label: 'Chat', element: chatEl2 }],
        reveal: { toggleLabel: 'Advanced', storageKey: 'kestrel:embed-advanced' },
    });
    assert.equal(handle.revealed, true, 'persisted embed reveal restored on remount');
    const nav = container.querySelector('.nav-tabs');
    assert.notEqual(nav.style.display, 'none', 'strip shown after restore');
    handle.destroy();
    container.remove();
});

test('mountPanels reveal persistence can be disabled with storageKey:false', async () => {
    Panels._reset();
    const store = makeStore();
    const boot = bootConsole(store);
    const container = boot.dom.window.document.createElement('div');
    boot.dom.window.document.body.appendChild(container);
    const chatEl = boot.dom.window.document.createElement('div');
    chatEl.id = 'host-chat';

    const handle = await mountPanels(container, {
        api: stubApi(),
        loadFeatures: false,
        wireRuntime: false,
        hostTabs: [{ panelId: 'chat', label: 'Chat', element: chatEl }],
        reveal: { storageKey: false },
    });
    handle.toggleReveal(true);
    assert.equal(store._map.size, 0, 'nothing written when persistence is disabled');
    handle.destroy();
    container.remove();
});

test('persisted "revealed" is reapplied when tabs ARRIVE after a single-tab boot (codex P3 on #2231)', async () => {
    // Operator lives in Advanced (persisted true), but their advanced tabs
    // load late (feature manifests). Boot with only the chat tab: collapsed is
    // correct (nothing to reveal). When a second tab registers, the stored
    // preference must be REAPPLIED — not just the toggle shown.
    const store = makeStore({ 'kestrel:console-advanced': 'true' });
    const { dom, navEl, toggle } = bootConsole(store);
    // Single tab at boot.
    navEl.innerHTML = '<button class="nav-tab" data-panel="chat">Chat</button>';
    const handle = Panels.initReveal({
        navEl, anchor: toggle, activate: () => {},
        storageKey: 'kestrel:console-advanced',
    });
    assert.equal(handle.revealed, false, 'single-tab boot stays collapsed despite persisted true');
    assert.equal(toggle.style.display, 'none', 'toggle hidden with nothing to reveal');

    // A second tab arrives (feature manifest loaded / regated back on).
    const tab = dom.window.document.createElement('button');
    tab.className = 'nav-tab';
    tab.dataset.panel = 'identity';
    tab.textContent = 'Identity';
    navEl.appendChild(tab);
    await new Promise((r) => setTimeout(r, 0)); // MutationObserver tick

    assert.notEqual(toggle.style.display, 'none', 'toggle appears with the second tab');
    assert.equal(handle.revealed, true, 'persisted revealed state reapplied on the single→multi transition');
    assert.notEqual(navEl.style.display, 'none', 'strip visible again');
    handle.destroy();
});

// #4481: `revealed` is the state a reveal STARTS in. A host restoring its
// pre-destroy() state through it gets that state from the first application,
// so a revealed remount never passes through a collapse.
test('a requested starting state is the first application and overrides the persisted one (#4481)', () => {
    for (const [requested, persisted] of [[true, null], [true, '0'], [false, '1']]) {
        const seed = persisted === null ? {} : { 'kestrel:console-advanced': persisted };
        const store = makeStore(seed);
        const { navEl, toggle } = bootConsole(store);
        const applied = [];
        const handle = Panels.initReveal({
            navEl, anchor: toggle, activate: () => {},
            storageKey: 'kestrel:console-advanced',
            revealed: requested,
            onReveal: (r) => applied.push(r),
        });
        const label = `requested ${requested}, persisted ${persisted}`;
        assert.equal(handle.revealed, requested, `${label}: starts in the requested state`);
        assert.equal(applied[0], requested, `${label}: the first application is the requested state`);
        assert.ok(applied.every((r) => r === requested), `${label}: no other state was applied`);
        assert.equal(navEl.style.display === 'none', !requested, `${label}: strip follows`);
        assert.equal(store.getItem('kestrel:console-advanced'), persisted,
            `${label}: the starting state is not persisted`);
        handle.destroy();
    }
});

test('a requested starting state waits for tabs, and an explicit change supersedes it (#4481)', async () => {
    const tick = () => new Promise((r) => setTimeout(r, 0)); // MutationObserver tick
    const addTab = (dom, navEl, panelId) => {
        const tab = dom.window.document.createElement('button');
        tab.className = 'nav-tab';
        tab.dataset.panel = panelId;
        navEl.appendChild(tab);
    };
    const { dom, navEl, toggle } = bootConsole(makeStore());
    navEl.innerHTML = '<button class="nav-tab" data-panel="chat">Chat</button>';
    const handle = Panels.initReveal({
        navEl, anchor: toggle, activate: () => {}, storageKey: false, revealed: true,
    });
    assert.equal(handle.revealed, false, 'nothing to reveal with one tab');

    addTab(dom, navEl, 'identity');
    await tick();
    assert.equal(handle.revealed, true, 'the requested state applies once a second tab arrives');

    toggle.click();
    assert.equal(handle.revealed, false, 'the user collapses');
    navEl.querySelector('[data-panel="identity"]').remove();
    await tick();
    addTab(dom, navEl, 'identity');
    await tick();
    assert.equal(handle.revealed, false, 'returning tabs honor the user\'s collapse, not the old request');
    assert.ok(navEl.classList.contains('panels-collapsed'));
    navEl.querySelector('[data-panel="identity"]').remove();
    await tick();
    assert.ok(!navEl.classList.contains('panels-collapsed'), 'no toggle means no hidden controls');
    addTab(dom, navEl, 'identity');
    await tick();
    assert.ok(navEl.classList.contains('panels-collapsed'), 'toggle returns in the chosen state');
    handle.destroy();
});

test('SOURCE CONTRACT: a chat-disabled console falls back to a visible strip (codex P2 on #2231)', () => {
    // When the `chat` capability is off, initNavigation prunes #panel-chat and
    // the Advanced toggle goes with it. identity.js must then UNHIDE the nav
    // strip (all-panels console) rather than leave every remaining panel
    // unreachable behind a hidden nav with no reveal control.
    const identity = readFileSync(
        resolve(here, '../../kestrel_sovereign/static/js/identity.js'), 'utf8');
    const guard = identity.match(/const advancedToggle = document\.getElementById\('advanced-toggle-btn'\);[\s\S]{0,1600}/);
    assert.ok(guard, 'reveal wiring guard present');
    assert.match(guard[0], /else if \(navEl\)/, 'fallback branch exists for a missing toggle');
    assert.match(guard[0], /navEl\.style\.display = ''/,
        'fallback unhides the strip so remaining panels stay reachable');
});

test('chat-disabled console: reveal is BYPASSED — nav strip permanent, Advanced toggle hidden (codex P2 on #2355)', async () => {
    // Since #2350 the toggle lives in the app nav bar and SURVIVES the
    // pruning of #panel-chat — reveal must be explicitly capability-gated or
    // a chat-less console boots with every panel hidden behind a collapsed
    // strip (the #2231 lockout, resurfaced by placement).
    const identitySrc = readFileSync(
        new URL('../../kestrel_sovereign/static/js/identity.js', import.meta.url), 'utf8');
    const start = identitySrc.indexOf('const advancedToggle');
    const block = identitySrc.slice(start, start + 1200);
    assert.match(block, /hasCapability\(\s*['"]chat['"]\s*\)/,
        'reveal init is gated on the chat capability');
    assert.match(block, /advancedToggle\.style\.display\s*=\s*'none'/,
        'the surviving toggle is hidden on the all-panels path');
    assert.match(block, /navEl\.style\.display\s*=\s*''/,
        'the nav strip shows permanently on the all-panels path');
});
