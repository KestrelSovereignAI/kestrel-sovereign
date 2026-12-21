const { test, expect } = require('@playwright/test');
const { resolve } = require('node:path');

const origin = 'http://conversation-senders.test';
const assets = resolve(__dirname, '../../kestrel_sovereign/static');

test('conversation cards filter by sender and chat history labels each opener', async ({ page }) => {
    const senders = {
        sovereign: { principal: 'sovereign', standing: 'sovereign', scheme: 'api_key' },
        claude: { principal: 'claude-code', standing: 'principal', scheme: 'api_key' },
        codex: { principal: 'codex', standing: 'principal', scheme: 'api_key' },
    };
    const openedAt = '2026-12-20T12:00:00Z';
    const conversations = Object.entries(senders).map(([session_id, sender]) => ({
        session_id, sender, started_at: openedAt, preview: session_id, message_count: 1,
    }));
    await page.route(`${origin}/**`, async (route) => {
        const { pathname } = new URL(route.request().url());
        if (pathname === '/') {
            return route.fulfill({
                contentType: 'text/html',
                body: '<script src="/js/icons.js"></script>'
                    + '<div id="conversations"></div><div id="chat-container"></div>',
            });
        }
        if (pathname.startsWith('/js/') || pathname.startsWith('/shared/')) {
            return route.fulfill({ path: resolve(assets, pathname.slice(1)) });
        }
        if (pathname === '/api/conversations') return route.fulfill({ json: { conversations } });
        if (pathname === '/api/conversations/claude') {
            // An explicitly shared conversation keeps each turn's own sender.
            const messages = Object.values(senders).map((sender, id) => ({
                id: id + 1, sender, role: 'user', content: 'A prompt', created_at: openedAt,
            }));
            return route.fulfill({ json: { messages } });
        }
        return route.fulfill({ json: {} });
    });
    await page.goto(origin);
    await page.evaluate(async () => {
        window.KESTREL_UI_CONFIG = { bearerToken: { getToken: () => 'fixture' } };
        const { mountChatPane } = await import('/js/chat.js');
        const { mountConversationsPane } = await import('/js/conversations.js');
        await import('/js/identity.js');
        mountChatPane(null);
        const pane = mountConversationsPane(document.querySelector('#conversations'));
        pane.open();
        pane.setFiltersOpen(true);
    });

    const cards = page.locator('.conversation-item');
    await expect(cards.locator('.conversation-sender')).toHaveText([
        'The Sovereign', 'Claude Code, acting for the Sovereign', 'Codex, acting for the Sovereign',
    ]);
    await page.getByRole('checkbox', { name: 'From scaffolding agents' }).check();
    await expect(cards.locator('.conversation-sender')).toHaveText([
        'Claude Code, acting for the Sovereign', 'Codex, acting for the Sovereign',
    ]);
    await cards.filter({ hasText: 'Claude Code' }).click();
    await expect(page.locator('#chat-container .message .conversation-sender')).toHaveText([
        'The Sovereign', 'Claude Code, acting for the Sovereign', 'Codex, acting for the Sovereign',
    ]);
});
