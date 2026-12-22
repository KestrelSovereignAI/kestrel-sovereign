// #4481: outside Advanced, an agent row shows its name and status only. The
// mixer (`.agent-voice-controls`, voice's agent-card-actions contribution) and
// the byline (`.agent-description`, the console renderer) sit behind the
// SAME reveal state the Advanced toggle owns (`Panels.initReveal`): its scope
// carries `panels-collapsed` while collapsed, and the console's scope is the
// body, which holds #agents-pane. Collapsing announces `panels:collapsing` before
// the class changes, so voice can retire background sessions first.
//
// These tests boot the real index.html + index.css, call the real
// `initNavigation()` the console boots with, mount the shared agent list into
// #agents-list, and read visibility from the computed style.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { JSDOM } from 'jsdom';

const indexHtml = readFileSync(
    new URL('../../kestrel_sovereign/static/index.html', import.meta.url), 'utf8');
const indexCss = readFileSync(
    new URL('../../kestrel_sovereign/static/index.css', import.meta.url), 'utf8');
const ADVANCED_KEY = 'kestrel:console-advanced';

function makeStore(seed = {}) {
    const m = new Map(Object.entries(seed));
    return {
        getItem: (k) => (m.has(k) ? m.get(k) : null),
        setItem: (k, v) => { m.set(k, String(v)); },
        removeItem: (k) => { m.delete(k); },
    };
}

// --- the browser surface the pipeline voice path needs ---------------------
// Mic, audio graph and socket are the only fakes; the voice UI, the pipeline
// client and the capture/playback owners all run for real on top of them.
const sockets = [];
const captureNodes = [];
const micTracks = [];
const playbackGains = [];

class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url) {
        this.url = String(url);
        this.readyState = FakeWebSocket.OPEN;
        this.sent = [];
        sockets.push(this);
    }
    send(data) { this.sent.push(data); }
    close() { this.readyState = FakeWebSocket.CLOSED; }
}

class FakeAudioWorkletNode {
    constructor(ctx, name) {
        this.name = name;
        this.port = { postMessage() {}, onmessage: null };
        if (name === 'kestrel-capture') captureNodes.push(this);
    }
    connect() {}
    disconnect() {}
}

class FakeAudioContext {
    constructor() {
        this.state = 'running';
        this.destination = {};
        this.audioWorklet = { addModule: async () => {} };
    }
    async resume() {}
    async close() { this.state = 'closed'; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createGain() {
        const gain = { value: 1 };
        playbackGains.push(gain);
        return { gain, connect() {} };
    }
}

function fakeMicStream() {
    const track = { enabled: true, stopped: false, stop() { this.stopped = true; } };
    micTracks.push(track);
    return { getTracks: () => [track], getAudioTracks: () => [track] };
}

// --- one console boot = one fresh DOM -------------------------------------
function installDom(dom, store) {
    globalThis.window = dom.window;
    globalThis.document = dom.window.document;
    globalThis.Node = dom.window.Node;
    globalThis.HTMLElement = dom.window.HTMLElement;
    globalThis.MutationObserver = dom.window.MutationObserver;
    globalThis.location = dom.window.location;
    globalThis.localStorage = store;
    globalThis.sessionStorage = dom.window.sessionStorage;
    dom.window.kicon = globalThis.kicon;
    dom.window.AudioContext = FakeAudioContext;
}

// jsdom does not fetch <link rel="stylesheet">: inline the console's own.
function styledDom(html) {
    const dom = new JSDOM(html, { url: 'http://localhost/' });
    const style = dom.window.document.createElement('style');
    style.textContent = indexCss;
    dom.window.document.head.appendChild(style);
    return dom;
}

const bootDom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' });
globalThis.kicon = () => '';
installDom(bootDom, makeStore());
globalThis.CSS = { escape: (s) => String(s).replace(/[^a-zA-Z0-9_-]/g, '\\$&') };
globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({}) });
globalThis.WebSocket = FakeWebSocket;
globalThis.AudioWorkletNode = FakeAudioWorkletNode;
// Node exposes `navigator` as a read-only getter; redefine it.
Object.defineProperty(globalThis, 'navigator', {
    value: {
        language: 'en-US',
        mediaDevices: { getUserMedia: async () => fakeMicStream() },
    },
    configurable: true,
    writable: true,
});

const { initNavigation } = await import('../../kestrel_sovereign/static/js/identity.js');
const { mountAgentList } = await import('../../kestrel_sovereign/static/js/agent_list.js');
const { UI } = await import('../../kestrel_sovereign/static/js/ui-ext/registry.js');
const { default: bus } = await import('../../kestrel_sovereign/static/js/ui-ext/bus.js');
const { mountPanels } = await import('../../kestrel_sovereign/static/js/ui-ext/mount-panels.js');
const { getOrCreateChatPane } = await import('../../kestrel_sovereign/static/js/ui.js');
const API = (await import('../../kestrel_sovereign/static/js/api.js')).default;
// Importing voice registers its agent-card-actions mixer and the panels:reveal
// subscriber.
await import('../../kestrel_sovereign/static/js/voice/ui.js');

function tick() { return new Promise((r) => setTimeout(r, 0)); }

async function settle(rounds = 10) {
    for (let i = 0; i < rounds; i++) await tick();
}

// The list's api: voice on (its gate reads ctx.api), no Hold door, and host
// selection routed through the real API singleton voice reads.
const listApi = {
    hasCapability: () => true,
    setHostAgent: (name) => API.setHostAgent(name),
};

function adapter(names) {
    return {
        mode: 'multi_agent',
        listAgents: async () => names.map((name) => ({
            name, description: `${name} byline`, status: 'online',
        })),
    };
}

async function bootConsole(store, agentNames = ['Alpha', 'Beta']) {
    const dom = styledDom(indexHtml);
    installDom(dom, store);

    initNavigation();
    const names = [...agentNames];
    const list = mountAgentList(document.getElementById('agents-list'), {
        api: listApi,
        adapter: adapter(names),
        hold: false,
    });
    await settle();
    return {
        list,
        names,
        toggle: document.getElementById('advanced-toggle-btn'),
        rows: () => [...document.querySelectorAll('#agents-list .agent-card')],
    };
}

// Hidden = this element, or anything between it and its card, computes to
// display:none. Pane-level visibility is not what these tests are about.
function hiddenInRow(el) {
    const row = el.closest('.agent-card');
    for (let node = el; node && node !== row.parentNode; node = node.parentNode) {
        if (document.defaultView.getComputedStyle(node).display === 'none') return true;
    }
    return false;
}

function assertRows(boot, { advanced, label }) {
    const rows = boot.rows();
    assert.ok(rows.length > 0, `${label}: rows rendered`);
    for (const row of rows) {
        const name = row.dataset.agentName;
        const byline = row.querySelector('.agent-description');
        const mixer = row.querySelector('.agent-voice-controls');
        assert.ok(byline, `${label}: ${name} has a byline`);
        assert.ok(mixer, `${label}: ${name} has mixer controls`);
        assert.equal(hiddenInRow(byline), !advanced,
            `${label}: ${name} byline ${advanced ? 'visible' : 'hidden'}`);
        assert.equal(hiddenInRow(mixer), !advanced,
            `${label}: ${name} mixer ${advanced ? 'visible' : 'hidden'}`);
        assert.equal(hiddenInRow(row.querySelector('.agent-name')), false,
            `${label}: ${name} name stays visible`);
        assert.equal(hiddenInRow(row.querySelector('.agent-status-dot')), false,
            `${label}: ${name} status dot stays visible`);
    }
}

test('Advanced off hides every row\'s mixer and byline; Advanced on shows both', async () => {
    const boot = await bootConsole(makeStore());
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'false', 'console boots collapsed');
    assertRows(boot, { advanced: false, label: 'collapsed' });

    boot.toggle.click();
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'true');
    assertRows(boot, { advanced: true, label: 'revealed' });
    boot.list.destroy();
});

test('toggling updates every row live, and rebuilt rows follow the current state', async () => {
    const boot = await bootConsole(makeStore());
    for (const advanced of [true, false, true, false]) {
        boot.toggle.click();
        assertRows(boot, { advanced, label: `live toggle → ${advanced}` });

        // A rebuild after the toggle — a refresh that also adds an agent.
        boot.names.push(`Agent${boot.names.length}`);
        await boot.list.refresh();
        await settle();
        assert.equal(boot.rows().length, boot.names.length, 'the added agent has a row');
        assertRows(boot, { advanced, label: `rebuilt rows → ${advanced}` });
    }
    boot.list.destroy();
});

test('a reload restores the persisted Advanced state and the rows match it', async () => {
    const store = makeStore();
    let boot = await bootConsole(store);
    boot.toggle.click();
    assert.equal(store.getItem(ADVANCED_KEY), '1', 'reveal persisted');
    boot.list.destroy();

    boot = await bootConsole(store);
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'true', 'reload restores Advanced on');
    assertRows(boot, { advanced: true, label: 'reloaded revealed' });

    boot.toggle.click();
    assert.equal(store.getItem(ADVANCED_KEY), '0', 'collapse persisted');
    boot.list.destroy();

    boot = await bootConsole(store);
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'false', 'reload restores Advanced off');
    assertRows(boot, { advanced: false, label: 'reloaded collapsed' });
    boot.list.destroy();
});

// Start a pipeline voice session from the chat mic, which arms the active
// agent. Returns the session's socket, capture node and mic tracks, plus a
// `frame()` that feeds one captured chunk through the real capture owner.
async function startFromChatMic(agent, chatMic) {
    API.setHostAgent(agent);
    if (!chatMic) {
        const mic = document.createElement('div');
        document.body.appendChild(mic);
        UI.renderSlot('chat-input-actions', { element: mic, api: listApi });
        chatMic = mic.querySelector('.kestrel-voice-btn');
    }
    sockets.length = 0;
    captureNodes.length = 0;
    const firstTrack = micTracks.length;
    chatMic.click();
    await settle(30);
    assert.equal(sockets.length, 1, `${agent}: the pipeline session opened its socket`);
    assert.equal(captureNodes.length, 1, `${agent}: the session is capturing the mic`);
    const [socket] = sockets;
    const [captureNode] = captureNodes;
    const tracks = micTracks.slice(firstTrack);
    assert.ok(tracks.length > 0 && tracks.every((t) => !t.stopped), `${agent}: the mic is open`);
    return {
        chatMic,
        gain: playbackGains.at(-1),
        socket,
        tracks,
        frame: () => captureNode.port.onmessage({
            data: { type: 'chunk', generation: 0, level: 0.5, pcm: new Uint8Array([1, 2, 3, 4]).buffer },
        }),
        captureStopped: () => tracks.every((t) => t.stopped)
            && socket.readyState === FakeWebSocket.CLOSED,
    };
}

// What the console's selectAgent does on a row click: pin routing, then
// announce the switch on the bus.
function switchAgent(prev, next) {
    API.setHostAgent(next);
    UI.emit('agent:switch', { prev, next });
}

const PIPELINE = (agent) => ({ [`kestrel.voice.settings.${agent}`]: JSON.stringify({ mode: 'pipeline' }) });
const armButtonOf = (agent) => document.querySelector(`#agents-list [data-agent-name="${agent}"] .agent-voice-arm`);
const armed = (agent) => getOrCreateChatPane(agent).micArmed;

test('collapsing Advanced stops an armed background agent before the mixer hides', async () => {
    // Pipeline routing: the only path whose socket the test can stand up, and
    // the one whose input mute alone would only drop frames.
    const boot = await bootConsole(makeStore({ [ADVANCED_KEY]: '1', ...PIPELINE('Alpha') }));
    assertRows(boot, { advanced: true, label: 'before arming' });

    // Arm Alpha from its row, then start the session from the chat mic.
    API.setHostAgent('Alpha');
    armButtonOf('Alpha').click();
    assert.equal(armButtonOf('Alpha').getAttribute('aria-pressed'), 'true', 'Alpha armed');
    const voice = await startFromChatMic('Alpha');
    voice.frame();
    assert.equal(voice.socket.sent.length, 1, 'armed: a mic frame reaches the agent');
    assert.equal(armed('Alpha'), true);
    assert.notEqual(voice.chatMic.dataset.state, 'idle', 'the chat mic shows the live session');
    switchAgent('Alpha', 'Beta');

    // The release must land while the mixer is still on screen. Bus handlers
    // run in subscription order and voice subscribed at import, so this one
    // sees the state voice left, at the last moment before the scope class
    // changes.
    const atAnnouncement = [];
    const unsubscribe = bus.on('panels:collapsing', () => {
        atAnnouncement.push({
            armed: armed('Alpha'),
            captureStopped: voice.captureStopped(),
            chatMic: voice.chatMic.dataset.state,
            mixerHidden: hiddenInRow(armButtonOf('Alpha')),
        });
    });
    boot.toggle.click();
    unsubscribe();
    assert.deepEqual(atAnnouncement, [{
        armed: false, captureStopped: true, chatMic: 'idle', mixerHidden: false,
    }], 'the mic was disarmed and its capture stopped while the mixer was still visible');
    await settle();

    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'false', 'Advanced collapsed');
    assert.equal(armButtonOf('Alpha').getAttribute('aria-pressed'), 'false', 'the arm button reads disarmed');
    assert.equal(armed('Alpha'), false, 'Alpha is no longer armed');
    assert.ok(voice.captureStopped(), 'the microphone is released and the socket closed');
    assert.equal(voice.chatMic.dataset.state, 'idle', 'the chat mic no longer shows a live session');
    voice.frame();
    assert.equal(voice.socket.sent.length, 1, 'disarmed: capture no longer reaches the agent');
    assertRows(boot, { advanced: false, label: 'after collapse' });
    boot.list.destroy();
});

test('collapse keeps the focused session, stops even unarmed background sessions and bypasses solo', async () => {
    const boot = await bootConsole(makeStore({
        [ADVANCED_KEY]: '1', ...PIPELINE('Alpha'), ...PIPELINE('Beta'),
    }));
    const alpha = await startFromChatMic('Alpha');
    switchAgent('Alpha', 'Beta');
    armButtonOf('Beta').click();
    const beta = await startFromChatMic('Beta', alpha.chatMic);
    const solo = () => document.querySelector('[data-agent-name="Alpha"] .agent-voice-solo');
    solo().dispatchEvent(new window.MouseEvent('click', { shiftKey: true }));
    assert.equal(alpha.gain.value, 1, 'background agent soloed');
    assert.equal(beta.gain.value, 0, 'focused agent muted by the mix');
    assert.equal(armed('Alpha'), false);
    boot.toggle.click();
    assert.ok(alpha.captureStopped(), 'the unarmed session stopped too');
    assert.equal(alpha.gain.value, 0, 'no background playback during teardown');
    assert.equal(beta.captureStopped(), false);
    assert.equal(armed('Beta'), true);
    assert.equal(beta.gain.value, 1, 'focused agent audible in normal mode');
    beta.frame();
    alpha.frame();
    assert.equal(beta.socket.sent.length, 1, 'focused agent hears the mic');
    assert.equal(alpha.socket.sent.length, 0, 'other agent receives nothing');
    assertRows(boot, { advanced: false, label: 'focused voice only' });
    boot.toggle.click();
    assert.equal(beta.gain.value, 0, 'Advanced restores the solo choice');
    assert.ok(alpha.captureStopped(), 'reopening never restarts a session');
    solo().dispatchEvent(new window.MouseEvent('click', { shiftKey: true }));
    beta.chatMic.click();
    await settle();
    boot.list.destroy();
});

test('a live focused agent takes back the mic from an idle armed agent on collapse (#4488)', async () => {
    const boot = await bootConsole(makeStore({ [ADVANCED_KEY]: '1', ...PIPELINE('Alpha') }));
    const alpha = await startFromChatMic('Alpha');
    armButtonOf('Beta').click();
    alpha.frame();
    assert.equal(alpha.socket.sent.length, 0, 'Advanced routes input away from Alpha');
    boot.toggle.click();
    assert.equal(armed('Beta'), false);
    assert.equal(armed('Alpha'), true);
    assert.equal(alpha.captureStopped(), false);
    assert.notEqual(alpha.chatMic.dataset.state, 'idle');
    alpha.frame();
    assert.equal(alpha.socket.sent.length, 1, 'the live indicator matches actual delivery');
    alpha.chatMic.click();
    await settle();
    boot.list.destroy();
});

test('closing Advanced never turns a deliberately disarmed mic back on', async () => {
    const boot = await bootConsole(makeStore({ [ADVANCED_KEY]: '1', ...PIPELINE('Alpha') }));
    const voice = await startFromChatMic('Alpha');
    armButtonOf('Alpha').click();
    assert.equal(armed('Alpha'), false);
    boot.toggle.click();
    assert.equal(armed('Alpha'), false);
    assert.ok(voice.captureStopped());
    assert.equal(voice.chatMic.dataset.state, 'idle');
    boot.list.destroy();
});

test('collapsed: switching away from the armed agent releases its mic', async () => {
    const boot = await bootConsole(makeStore(PIPELINE('Alpha')));
    assert.equal(boot.toggle.getAttribute('aria-pressed'), 'false', 'console boots collapsed');
    assert.equal(armed('Alpha'), false, 'nothing armed yet');

    // The chat mic arms the active agent while its arm button is hidden.
    const voice = await startFromChatMic('Alpha');
    assert.equal(armed('Alpha'), true, 'the chat mic armed Alpha');
    assert.equal(hiddenInRow(armButtonOf('Alpha')), true, 'Alpha\'s arm button is hidden');
    voice.frame();
    assert.equal(voice.socket.sent.length, 1, 'armed: a mic frame reaches Alpha');

    // Re-selecting the armed agent keeps it in sight (the chat mic is its).
    switchAgent('Alpha', 'Alpha');
    assert.equal(armed('Alpha'), true, 're-selecting Alpha keeps it armed');
    voice.frame();
    assert.equal(voice.socket.sent.length, 2, 'Alpha still hears the user');

    // A real switch awaits capabilities and the feature manifest between
    // changing the route and emitting agent:switch. No audio may leak then.
    API.setHostAgent('Beta');
    assert.ok(voice.captureStopped(), 'capture stopped at the routing change');
    UI.emit('agent:switch', { prev: 'Alpha', next: 'Beta' });
    await settle();
    assert.equal(armed('Alpha'), false, 'Alpha is no longer armed out of sight');
    assert.ok(voice.captureStopped(), 'Alpha\'s microphone is released and its socket closed');
    assert.equal(voice.chatMic.dataset.state, 'idle', 'the chat mic shows Beta idle, not Alpha live');
    voice.frame();
    assert.equal(voice.socket.sent.length, 2, 'no mic frame reaches the hidden agent');
    boot.list.destroy();
});

test('revealed: switching away keeps the armed mic, whose arm button stays visible', async () => {
    const boot = await bootConsole(makeStore({ [ADVANCED_KEY]: '1', ...PIPELINE('Alpha') }));
    const voice = await startFromChatMic('Alpha');

    switchAgent('Alpha', 'Beta');
    await settle();
    assert.equal(armed('Alpha'), true, 'focus changes never move a visible arm');
    assert.equal(hiddenInRow(armButtonOf('Alpha')), false, 'Alpha\'s arm button is visible');
    assert.equal(armButtonOf('Alpha').getAttribute('aria-pressed'), 'true', 'and reads armed');
    assert.equal(voice.captureStopped(), false, 'Alpha keeps capturing');
    voice.frame();
    assert.equal(voice.socket.sent.length, 1, 'a mic frame still reaches Alpha');

    // The chat mic controls the armed session: stopping it ends the capture.
    voice.chatMic.click();
    await settle();
    assert.ok(voice.captureStopped(), 'session retired its microphone');
    boot.list.destroy();
});

// `inConsole` mounts the embed into the document already booted (the console's)
// instead of a fresh blank one. `reveal` adds to the embed's reveal config.
async function bootEmbed(store, agentNames, { inConsole = false, reveal = {} } = {}) {
    if (!inConsole) installDom(new JSDOM('', { url: 'http://localhost/' }), store);

    // The embed puts its agent list inside the reveal scope it hands mountPanels.
    const shell = document.createElement('div');
    const panelsHost = document.createElement('div');
    const listHost = document.createElement('div');
    shell.append(panelsHost, listHost);
    document.body.appendChild(shell);
    // What a host does on agent switch: mount (or remount) the panels only.
    const mount = (extra = {}) => mountPanels(panelsHost, {
        api: { hasCapability: () => true },
        loadFeatures: false,
        wireRuntime: false,
        hostTabs: [{ panelId: 'chat', label: 'Chat', element: document.createElement('div') }],
        reveal: { scopeEl: shell, storageKey: 'embed:advanced', ...reveal, ...extra },
    });
    const panels = await mount();
    const list = mountAgentList(listHost, { api: listApi, adapter: adapter(agentNames), hold: false });
    await settle();
    return { panels, list, listHost, mount };
}

test('an embed follows its own mountPanels reveal state, not the console\'s', async () => {
    const store = makeStore({ [ADVANCED_KEY]: '1' });
    const { panels, list, listHost } = await bootEmbed(store, ['Gamma']);
    const check = (advanced, label) => {
        const rows = [...listHost.querySelectorAll('.agent-card')];
        assert.equal(rows.length, 1, `${label}: one row`);
        for (const row of rows) {
            assert.equal(hiddenInRow(row.querySelector('.agent-description')), !advanced, `${label}: byline`);
            assert.equal(hiddenInRow(row.querySelector('.agent-voice-controls')), !advanced, `${label}: mixer`);
        }
    };

    assert.equal(panels.revealed, false,
        'the embed boots collapsed under its own key, although the console key says Advanced');
    check(false, 'embed collapsed');
    panels.toggleReveal(true);
    check(true, 'embed revealed');
    assert.equal(store.getItem('embed:advanced'), '1', 'the embed persists its own state');
    panels.toggleReveal(false);
    check(false, 'embed collapsed again');

    panels.destroy();
    check(true, 'with the reveal torn down the rows count as Advanced');
    list.destroy();
});

test('an embed never arms a hidden target and clears an idle arm when its controls hide', async () => {
    const { panels, list, listHost } = await bootEmbed(makeStore(), ['Delta']);
    const arm = () => listHost.querySelector('.agent-voice-arm');
    const deltaArmed = () => armed('Delta');

    arm().click();
    assert.equal(deltaArmed(), false, 'a hidden button cannot steal the mic');
    panels.toggleReveal(false);
    panels.toggleReveal(true);
    arm().click();
    assert.equal(deltaArmed(), true, 'the visible button arms the mic');
    panels.toggleReveal(false);
    assert.equal(deltaArmed(), false, 'collapsing over a visible mixer disarms');
    assert.equal(arm().getAttribute('aria-pressed'), 'false');

    panels.destroy();
    list.destroy();
});

test('an embed collapse leaves alone a mic armed to an agent whose arm stays visible', async () => {
    const boot = await bootConsole(makeStore({ [ADVANCED_KEY]: '1' }));
    const embed = await bootEmbed(localStorage, ['Delta'], { inConsole: true });
    armButtonOf('Alpha').click();
    assert.equal(armed('Alpha'), true, 'Alpha armed from its console row');

    // The embed's scope holds Delta's visible mixer, not Alpha's.
    embed.panels.toggleReveal(true);
    embed.panels.toggleReveal(false);
    assert.equal(hiddenInRow(embed.listHost.querySelector('.agent-voice-controls')), true,
        'the embed collapse hid Delta\'s mixer');
    assert.equal(hiddenInRow(armButtonOf('Alpha')), false, 'Alpha\'s arm is still on screen');
    assert.equal(armed('Alpha'), true, 'so Alpha stays armed');

    boot.toggle.click();
    assert.equal(armed('Alpha'), false, 'the console collapse hides Alpha\'s arm and disarms it');

    embed.panels.destroy();
    embed.list.destroy();
    boot.list.destroy();
});

test('a revealed embed remounted in its captured state keeps the armed mic live (storageKey:false)', async () => {
    const store = makeStore(PIPELINE('Delta'));
    const embed = await bootEmbed(store, ['Delta'], { reveal: { storageKey: false } });
    const arm = () => embed.listHost.querySelector('.agent-voice-arm');
    const mixerHidden = () => hiddenInRow(embed.listHost.querySelector('.agent-voice-controls'));

    embed.panels.toggleReveal(true);
    assert.equal(mixerHidden(), false, 'revealed: Delta\'s mixer is visible');
    const voice = await startFromChatMic('Delta');
    assert.equal(armed('Delta'), true, 'the chat mic armed Delta');

    // The documented agent-switch restore: capture, destroy, remount in the
    // captured state. Nothing persists it (storageKey:false), so only
    // `reveal.revealed` carries it across.
    const wasRevealed = embed.panels.revealed;
    const applied = [];
    const unsubscribe = bus.on('panels:reveal', ({ revealed }) => applied.push(revealed));
    embed.panels.destroy();
    embed.panels = await embed.mount({ revealed: wasRevealed });
    unsubscribe();
    await settle();

    assert.equal(armed('Delta'), true, 'the remount left Delta armed');
    assert.equal(voice.captureStopped(), false, 'and its session capturing');
    assert.notEqual(voice.chatMic.dataset.state, 'idle', 'the chat mic still shows it live');
    voice.frame();
    assert.equal(voice.socket.sent.length, 1, 'a mic frame still reaches Delta');
    assert.deepEqual([...new Set(applied)], [true], 'the remount never announced a collapse');
    assert.equal(embed.panels.revealed, true, 'the reveal state survived the remount');
    assert.equal(mixerHidden(), false, 'Delta\'s mixer is still visible');
    assert.equal(arm().getAttribute('aria-pressed'), 'true', 'and reads armed');
    assert.equal(store.getItem('embed:advanced'), null, 'nothing was persisted');

    voice.chatMic.click();
    await settle();
    assert.ok(voice.captureStopped(), 'session retired its microphone');
    embed.panels.destroy();
    embed.list.destroy();
});
