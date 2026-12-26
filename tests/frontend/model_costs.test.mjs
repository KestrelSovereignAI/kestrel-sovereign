// #4614: the Model Cost view renders the server's canonical per-call cost
// and never invents one. A subscription (plan) row reads "plan
// (subscription)", an unpriced row reads "unpriced" with its reason, and
// neither is ever shown as $0.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
    SUBSCRIPTION_LABEL,
    UNPRICED_LABEL,
    describeModelCost,
    formatUsd,
    renderModelCostTable,
} from '../../kestrel_sovereign/static/js/model_costs.mjs';

const escapeHtml = (value) => String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

function row(overrides) {
    return {
        agent_did: 'did:test:a',
        route: 'anthropic:api',
        model: 'sonnet',
        calls: 1,
        input_tokens: 10,
        output_tokens: 5,
        spend_usd: null,
        priced_calls: 0,
        by_basis: {},
        ...overrides,
    };
}

test('a subscription row is labelled, never $0, and its estimate is not spend', () => {
    const plan = row({
        route: 'openai:plan',
        by_basis: { subscription: { calls: 3, estimate_calls: 3, estimate_usd: 0.42 } },
    });
    const { cost, notes } = describeModelCost(plan);
    assert.equal(cost, SUBSCRIPTION_LABEL);
    assert.ok(notes.some((note) => note === 'API-equivalent estimate $0.4200 (not spend)'));
    const html = renderModelCostTable({ rows: [plan], totals: { subscription_calls: 3 } }, escapeHtml);
    assert.ok(html.includes(`<td style="text-align: right; font-weight: 600;">${SUBSCRIPTION_LABEL}</td>`));
    assert.match(html, /Spend unpriced from 0 priced calls;\s+3 calls on plan \(subscription\)/);
});

test('an unpriced row names its reason and is never $0', () => {
    const unpriced = row({
        by_basis: { unpriced: { calls: 2, reasons: { "no price is known for model 'sonnet'": 2 } } },
    });
    const { cost, notes } = describeModelCost(unpriced);
    assert.equal(cost, UNPRICED_LABEL);
    assert.deepEqual(notes, ["2 calls unpriced: no price is known for model 'sonnet'"]);
});

test('spend is shown only when the server reported a number', () => {
    assert.equal(describeModelCost(row({ spend_usd: 0.033 })).cost, '$0.0330');
    assert.equal(describeModelCost(row({ spend_usd: 12.5 })).cost, '$12.50');
    assert.equal(describeModelCost(row({ spend_usd: 0.00001 })).cost, '<$0.0001');
    // A missing or null figure is not zero spend.
    assert.equal(describeModelCost(row({ spend_usd: null })).cost, UNPRICED_LABEL);
    assert.equal(describeModelCost(row({ spend_usd: undefined })).cost, UNPRICED_LABEL);
    assert.equal(formatUsd(0), '$0.0000');
});

test('a provider charge that differs from the computed price is called out', () => {
    const reported = row({
        spend_usd: 0.05,
        by_basis: {
            provider_reported: {
                calls: 2, amount_usd: 0.05, computed_calls: 2, computed_usd: 0.04, disagreeing_calls: 1,
            },
        },
    });
    const { cost, notes } = describeModelCost(reported);
    assert.equal(cost, '$0.0500');
    assert.deepEqual(notes, [
        "1 provider-reported charge differs from the computed price (computed $0.0400); the provider's charge is shown",
    ]);
});

test('the table escapes server strings and reports unpriced totals as unpriced', () => {
    const html = renderModelCostTable({
        period: 'week',
        rows: [row({ model: '<img src=x>', by_basis: { unpriced: { calls: 1, reasons: { '<b>': 1 } } } })],
        totals: { calls: 1, spend_usd: null, priced_calls: 0, subscription_calls: 0, unpriced_calls: 1 },
    }, escapeHtml);
    assert.ok(html.includes('&lt;img src=x&gt;'));
    assert.ok(!html.includes('<img'));
    assert.ok(html.includes('&lt;b&gt;'));
    assert.match(html, /Spend unpriced from 0 priced calls/);
});

test('an empty period says so', () => {
    const html = renderModelCostTable({ period: 'week', rows: [], totals: {} }, escapeHtml);
    assert.match(html, /No LLM calls recorded this week/);
});
