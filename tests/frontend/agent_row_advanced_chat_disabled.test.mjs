// #4481: a console with the `chat` capability off has no Advanced toggle and
// shows its tab strip permanently. With no reveal there is nothing collapsed,
// so it counts as Advanced: every agent row keeps its mixer and byline.
//
// A separate file from agent_row_advanced.test.mjs because the API singleton
// reads KESTREL_UI_CONFIG.capabilities once, when api.js is imported.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { JSDOM } from 'jsdom';

const indexHtml = readFileSync(
    new URL('../../kestrel_sovereign/static/index.html', import.meta.url), 'utf8');
const indexCss = readFileSync(
    new URL('../../kestrel_sovereign/static/index.css', import.meta.url), 'utf8');

const dom = new JSDOM(indexHtml, { url: 'http://localhost/' });
const style = dom.window.document.createElement('style');
style.textContent = indexCss;
dom.window.document.head.appendChild(style);
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.Node = dom.window.Node;
globalThis.HTMLElement = dom.window.HTMLElement;
globalThis.MutationObserver = dom.window.MutationObserver;
globalThis.location = dom.window.location;
globalThis.sessionStorage = dom.window.sessionStorage;
// A stored "Advanced off" must not matter: there is no reveal to apply it.
const store = new Map([['kestrel:console-advanced', '0']]);
globalThis.localStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => { store.set(k, String(v)); },
    removeItem: (k) => { store.delete(k); },
};
globalThis.CSS = { escape: (s) => String(s).replace(/[^a-zA-Z0-9_-]/g, '\\$&') };
globalThis.kicon = () => '';
dom.window.kicon = globalThis.kicon;
globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({}) });
globalThis.KESTREL_UI_CONFIG = { capabilities: { chat: false } };

const { initNavigation } = await import('../../kestrel_sovereign/static/js/identity.js');
const { mountAgentList } = await import('../../kestrel_sovereign/static/js/agent_list.js');
await import('../../kestrel_sovereign/static/js/voice/ui.js');

function tick() { return new Promise((r) => setTimeout(r, 0)); }

function hiddenInRow(el) {
    const row = el.closest('.agent-card');
    for (let node = el; node && node !== row.parentNode; node = node.parentNode) {
        if (dom.window.getComputedStyle(node).display === 'none') return true;
    }
    return false;
}

test('chat-disabled console: no Advanced toggle, and every row shows its mixer and byline', async () => {
    initNavigation();
    const list = mountAgentList(document.getElementById('agents-list'), {
        api: { hasCapability: () => true, setHostAgent() {} },
        adapter: {
            mode: 'multi_agent',
            listAgents: async () => [
                { name: 'Alpha', description: 'first', status: 'online' },
                { name: 'Beta', description: 'second', status: 'online' },
            ],
        },
        hold: false,
    });
    for (let i = 0; i < 10; i++) await tick();

    const toggle = document.getElementById('advanced-toggle-btn');
    assert.equal(toggle.style.display, 'none', 'no Advanced toggle');
    assert.notEqual(document.querySelector('.nav-tabs').style.display, 'none',
        'the tab strip shows permanently');
    assert.equal(document.querySelector('.panels-collapsed'), null, 'nothing is collapsed');

    const rows = [...document.querySelectorAll('#agents-list .agent-card')];
    assert.equal(rows.length, 2);
    for (const row of rows) {
        const name = row.dataset.agentName;
        const byline = row.querySelector('.agent-description');
        const mixer = row.querySelector('.agent-voice-controls');
        assert.ok(byline && mixer, `${name}: byline and mixer rendered`);
        assert.equal(hiddenInRow(byline), false, `${name}: byline visible`);
        assert.equal(hiddenInRow(mixer), false, `${name}: mixer visible`);
    }
    list.destroy();
});
