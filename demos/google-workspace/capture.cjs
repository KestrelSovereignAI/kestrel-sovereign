// @ts-check
/** Record a Google Workspace tutorial on a configured, loopback-only demo Console. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const { assertIsolatedDemoEnv } = require('../shared/demo_safety.cjs');

const TITLE = 'Connect Google Workspace to Kestrel';
const DRIVE_URL = 'https://drivemcp.googleapis.com/mcp/v1';

function captureOptions() {
  const target = new URL(process.env.KESTREL_URL || '');
  if (target.protocol !== 'http:' || !target.port
      || !['localhost', '127.0.0.1', '[::1]'].includes(target.hostname)
      || target.username || target.password || target.pathname !== '/' || target.search || target.hash) {
    throw new Error('Set KESTREL_URL to the isolated Console loopback origin with its explicit port.');
  }
  assertIsolatedDemoEnv(target.origin);
  const apiKey = process.env.KESTREL_API_KEY;
  if (!apiKey) {
    throw new Error('Set KESTREL_API_KEY to the isolated demo Console key.');
  }
  return {
    origin: target.origin,
    apiKey,
    output: path.resolve(process.argv[2] || path.join(__dirname, 'demo-output')),
  };
}

async function card(page, title, content) {
  await page.setContent(`<!doctype html><html><meta charset="utf-8"><style>
    *{box-sizing:border-box}
    body{margin:0;background:#10243b;color:#f4f7fc;font:30px/1.5 system-ui}
    main{padding:100px 116px;max-width:1410px;margin:auto}
    h1{font-size:64px;line-height:1.08;letter-spacing:-.035em;color:#fff;margin:25px 0 50px}
    p,li{margin:0 0 24px}
    small{color:#a3e4d1;font-weight:620;font-size:24px}
    code{background:#223a52;color:#ddf3f2;padding:4px 10px;font-size:23px}
    strong{color:#a3e4d1}
    ol{padding-left:41px}
    li{padding-left:9px}
    blockquote{border-left:5px solid #a3e4d1;padding:20px 30px;margin:30px 0;background:#203a52}
  </style><main><small>Kestrel Sovereign</small><h1>${title}</h1>${content}</main></html>`);
}

async function captureDemo({ origin, apiKey, output }) {
  const { chromium, request } = require('@playwright/test');
  const {
    NarrationEngine, demoScreenshot, highlightElement, clearHighlights, assertIsolatedDemoTarget,
  } = require('../shared/demo_helpers.cjs');

  const api = await request.newContext({ maxRedirects: 0, timeout: 10000 });
  try {
    await assertIsolatedDemoTarget(api, origin, apiKey);
  } finally {
    await api.dispose();
  }

  await fs.mkdir(output, { mode: 0o700 });
  const narrator = new NarrationEngine({ title: TITLE });
  async function capture(page, name, speech) {
    narrator.narrate(speech);
    await demoScreenshot(narrator, page, output, name);
  }

  try {
    const browser = await chromium.launch();
    try {
      const slides = await browser.newPage({ viewport: { width: 1440, height: 810 } });
      const consolePage = await browser.newPage({
        viewport: { width: 1440, height: 1000 },
        serviceWorkers: 'block',
      });
      // The only browser traffic is read-only and addressed to the verified
      // demo origin. In particular a redirect never carries the demo key.
      await consolePage.route('**/*', async (route) => {
        const incoming = route.request();
        if (new URL(incoming.url()).origin !== origin || incoming.method() !== 'GET'
            || incoming.headers().accept?.includes('text/event-stream')) {
          await route.abort();
          return;
        }
        const response = await route.fetch({
          headers: { ...incoming.headers(), 'X-API-Key': apiKey },
          maxRedirects: 0,
          timeout: 10000,
        });
        try {
          if (response.headers().location) {
            await route.abort();
          } else {
            await route.fulfill({ response });
          }
        } finally {
          await response.dispose();
        }
      });
      await consolePage.routeWebSocket('**/*', (socket) => socket.close());
      await consolePage.goto(origin);

      narrator.act(1, 'Set up your Google client');
      await card(slides, TITLE,
        '<p>Start with Google Drive. Find a file from your Kestrel agent.</p><p>Use the same setup for Gmail, Docs, Slides and Sheets.</p>');
      await capture(slides, 'start', 'Let’s connect Google Drive to Kestrel so your agent can find your files. The same process works for Gmail, Docs, Slides, and Sheets.');

      await card(slides, '1. Set up a Google OAuth client', '<ol><li>Open Google Workspace’s <strong>Personal mode</strong> setup.</li><li>Choose <strong>Web application</strong> and enable AI-powered agent use.</li><li>Add your Kestrel Console callback as the authorized redirect URI.</li></ol><p>Example <code>https://console.example.com/oauth/mcp/callback</code></p>');
      await capture(slides, 'google-setup',
        'If the Google client is already configured for your Console, skip to step two. Otherwise, in Google’s Personal mode setup, choose a web application, enable AI agent use, and add your Console’s exact callback URL.');

      await card(slides, 'Register the client with your host',
        '<p>In your Kestrel host configuration, register the Google Client ID in <code>KESTREL_MCP_OAUTH_POLICY</code>.</p><p>Store the Client Secret in a private file and point <code>KESTREL_MCP_GOOGLE_CLIENT_SECRET_FILE</code> to it.</p><p>Set your Console origin and restart Kestrel after changing these host settings.</p>');
      await capture(slides, 'host-config',
        'Register the Google Client ID on your Kestrel host, point the Google secret setting at a private file, and restart Kestrel once to apply those host settings. After setup, you can add other connectors from the Console while Kestrel is running.');

      narrator.act(2, 'Connect Drive');
      const tab = consolePage.locator('button[data-panel=mcp-connectors]');
      await tab.waitFor({ state: 'attached', timeout: 15000 });
      if (!(await tab.isVisible())) {
        await consolePage.getByRole('button', { name: 'Toggle advanced panels' }).click();
      }
      await tab.click();
      const panel = consolePage.locator('.mcp-connectors-panel');
      const drive = panel.locator('.mcp-connector-card').filter({
        has: consolePage.getByRole('heading', { name: 'Google Drive', exact: true }),
      });
      await drive.evaluate(element => element.setAttribute('data-tutorial-focus', 'drive'));
      await highlightElement(consolePage, '[data-tutorial-focus="drive"]', 'Choose Google Drive');
      await capture(consolePage, 'drive-preset',
        'In Kestrel, open Advanced and select MCP connectors. Under Quick setup, find Google Drive and click Use connector.');
      await clearHighlights(consolePage);

      await drive.getByRole('button', { name: 'Use connector' }).click();
      const authorize = panel.getByRole('button', { name: 'Authorize connector', exact: true });
      assert.equal(await panel.getByRole('textbox', { name: 'Scopes', exact: true }).inputValue(),
        'https://www.googleapis.com/auth/drive.readonly');
      await authorize.scrollIntoViewIfNeeded();
      await authorize.evaluate(element => element.setAttribute('data-tutorial-focus', 'authorize'));
      await highlightElement(consolePage, '[data-tutorial-focus="authorize"]', 'Authorize connector');
      await capture(consolePage, 'authorize-drive',
        'Check that Drive asks for read-only access. Choose Authorize connector, then continue with the Google account you used to set up the client.');
      await clearHighlights(consolePage);

      narrator.act(3, 'Confirm and try a read');
      const installed = panel.locator('section.mcp-connector-card').filter({
        has: consolePage.getByRole('heading', { name: DRIVE_URL, exact: true }),
      });
      const status = installed.getByText('Connected', { exact: true });
      await status.waitFor({ timeout: 15000 });
      await consolePage.setViewportSize({ width: 1440, height: 810 });
      await panel.evaluate(element => { element.style.paddingBottom = '400px'; });
      await installed.evaluate(element => element.scrollIntoView({ block: 'center' }));
      await installed.evaluate(element => element.setAttribute('data-tutorial-focus', 'connected'));
      await highlightElement(consolePage, '[data-tutorial-focus="connected"]',
        'Google Drive connected', { color: '#18794e', fontSize: '22px' });
      await consolePage.locator('.demo-highlight-badge').evaluate(element => {
        element.style.left = 'auto';
        element.style.right = '12px';
        element.style.top = '8px';
      });
      await capture(consolePage, 'connected',
        'Back in Kestrel, choose Connect if prompted. Once Drive shows Connected, your agent can use it within the permissions you approved.');
      await clearHighlights(consolePage);

      await card(slides, '3. Find a file from Chat',
        '<p>Open <strong>Chat</strong> with the same agent and try:</p><blockquote>Use Google Drive to find my file named “Project Brief.”</blockquote><p>Repeat Quick setup for Gmail, Docs, Slides or Sheets when you need them.</p>');
      await capture(slides, 'try-a-read',
        'Open Chat with that same agent. Ask it to use Google Drive to find a file you know by name. To add another Google service, return to Quick setup and authorize its preset.');

      const scenes = narrator.toCutScenes('.');
      await fs.writeFile(path.join(output, 'spec.json'), JSON.stringify({
        scenes, audio: 'narration.mp3', alignment: 'narration.alignment.json',
      }, null, 2) + '\n');
      await fs.writeFile(path.join(output, 'narration.md'), narrator.toMarkdown());
    } finally {
      await browser.close();
    }
  } catch (error) {
    await fs.rm(output, { recursive: true, force: true });
    throw error;
  }
  console.log(path.join(output, 'spec.json'));
}

async function main() {
  try {
    await captureDemo(captureOptions());
  } catch (error) {
    const key = process.env.KESTREL_API_KEY;
    const message = error.message.split('\n')[0];
    console.error(key ? message.replaceAll(key, '[redacted]') : message);
    process.exitCode = 1;
  }
}

main();
