// Independent browser/harness, not the standalone mobile app.
const { createRequire } = require("node:module");
const assert = require("node:assert/strict");
const requirePlaywright = createRequire(process.env.MOBILE_PROOF_PLAYWRIGHT);
const { chromium } = requirePlaywright("playwright");

async function main() {
  let request = "";
  for await (const bytes of process.stdin) request += bytes;
  const cfg = JSON.parse(request);
  // Trust only the exact fixture SPKI; never set ignoreHTTPSErrors.
  const browser = await chromium.launch({
    args: ["--no-proxy-server", "--ignore-certificate-errors-spki-list=" + cfg.pins.join(",")],
  });
  let stage = "start";
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    await page.goto(cfg.start);
    await page.getByRole("heading", { name: "Synthetic sign-in" }).waitFor();
    await page.getByRole("button", { name: cfg.account, exact: true }).click();
    if (cfg.mode === "device") {
      stage = "await-request";
      await page.getByRole("button", { name: "Connect device" }).click({ noWaitAfter: true });
      stage = "callback";
      await page.waitForURL((url) => url.origin + url.pathname === cfg.redirect);
      assert.equal(await page.title(), "Kestrel Mobile");
      process.stdout.write(JSON.stringify({ callback: page.url() }));
    } else {
      const landing = new URL(cfg.account === "Owner" ? "/" : "/api/mobile/web/conversations", cfg.origin).href;
      await page.waitForURL(landing);
      const cookies = await context.cookies(cfg.origin);
      const session = cookies.find((cookie) => cookie.name === "kestrel_session");
      assert(session?.httpOnly && session.secure);
      process.stdout.write(JSON.stringify({ cookie: session.name + "=" + session.value }));
    }
  } catch (error) {
    const safe = error.name === "TimeoutError" ? "timeout" : error.code === "ERR_ASSERTION" ? "assertion" : error.name;
    process.stderr.write("Browser stage: " + stage + " (" + safe + ")\n");
    throw error;
  } finally {
    await browser.close();
  }
}
main().catch(() => { process.stderr.write("Browser flow failed\n"); process.exitCode = 1; });
