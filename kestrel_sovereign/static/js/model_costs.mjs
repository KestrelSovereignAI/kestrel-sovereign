/**
 * Kestrel Sovereign Console - Model Cost view (#4614)
 *
 * Renders /api/observability/costs: what each model cost this agent, per
 * route, over a calendar period. It computes no cost and holds no prices:
 * every figure is the canonical per-call cost the server stored
 * (kestrel_sovereign.llm.call_cost). Subscription (plan) calls show
 * "plan (subscription)" and unpriced calls show "unpriced" with the reason;
 * neither is ever shown as $0.
 */

export const SUBSCRIPTION_LABEL = 'plan (subscription)';
export const UNPRICED_LABEL = 'unpriced';

/** A USD amount the server reported. Only called with a real number. */
export function formatUsd(amount) {
    if (amount > 0 && amount < 0.0001) return '<$0.0001';
    return `$${amount.toFixed(amount >= 1 ? 2 : 4)}`;
}

function plural(count, word) {
    return `${count} ${word}${count === 1 ? '' : 's'}`;
}

/**
 * The cost cell and notes for one agent x route x model row.
 *
 * Spend is shown only when the server reported spend (``spend_usd`` is a
 * number). Otherwise the cell names why there is none.
 */
export function describeModelCost(row) {
    const byBasis = row.by_basis || {};
    const subscription = byBasis.subscription;
    const unpriced = byBasis.unpriced;
    const reported = byBasis.provider_reported;
    const notes = [];

    let cost;
    if (typeof row.spend_usd === 'number') {
        cost = formatUsd(row.spend_usd);
        if (subscription) notes.push(`${plural(subscription.calls, 'call')} on ${SUBSCRIPTION_LABEL}`);
    } else if (subscription) {
        cost = SUBSCRIPTION_LABEL;
    } else {
        cost = UNPRICED_LABEL;
    }

    if (subscription && typeof subscription.estimate_usd === 'number') {
        notes.push(`API-equivalent estimate ${formatUsd(subscription.estimate_usd)} (not spend)`);
    }
    if (reported && reported.disagreeing_calls > 0) {
        const computed = typeof reported.computed_usd === 'number'
            ? ` (computed ${formatUsd(reported.computed_usd)})`
            : '';
        notes.push(
            `${plural(reported.disagreeing_calls, 'provider-reported charge')} `
            + `${reported.disagreeing_calls === 1 ? 'differs' : 'differ'} `
            + `from the computed price${computed}; the provider's charge is shown`
        );
    }
    if (unpriced) {
        const reasons = Object.keys(unpriced.reasons || {});
        notes.push(`${plural(unpriced.calls, 'call')} ${UNPRICED_LABEL}: ${reasons.join('; ')}`);
    }
    return { cost, notes };
}

/** The whole cost card as HTML. ``escapeHtml`` escapes every server string. */
export function renderModelCostTable(data, escapeHtml) {
    const rows = data?.rows || [];
    if (rows.length === 0) {
        return `<p class="text-muted text-sm">No LLM calls recorded this ${escapeHtml(data?.period || 'period')}</p>`;
    }
    const body = rows.map((row) => {
        const { cost, notes } = describeModelCost(row);
        return `
            <tr>
                <td>${escapeHtml(row.model)}</td>
                <td>${escapeHtml(row.route)}</td>
                <td style="text-align: right;">${row.calls.toLocaleString()}</td>
                <td style="text-align: right;">${row.input_tokens.toLocaleString()} / ${row.output_tokens.toLocaleString()}</td>
                <td style="text-align: right; font-weight: 600;">${escapeHtml(cost)}</td>
                <td class="text-muted text-sm">${notes.map(escapeHtml).join('<br>')}</td>
            </tr>`;
    }).join('');

    const totals = data.totals || {};
    const totalSpend = typeof totals.spend_usd === 'number' ? formatUsd(totals.spend_usd) : UNPRICED_LABEL;
    return `
        <table style="width: 100%; border-collapse: collapse; font-size: 0.8125rem;">
            <thead>
                <tr style="text-align: left; color: var(--text-tertiary);">
                    <th>Model</th><th>Route</th>
                    <th style="text-align: right;">Calls</th>
                    <th style="text-align: right;">Tokens in / out</th>
                    <th style="text-align: right;">Cost</th>
                    <th>Notes</th>
                </tr>
            </thead>
            <tbody>${body}</tbody>
        </table>
        <p class="text-muted text-sm">
            Spend ${escapeHtml(totalSpend)} from ${plural(totals.priced_calls || 0, 'priced call')};
            ${plural(totals.subscription_calls || 0, 'call')} on ${SUBSCRIPTION_LABEL};
            ${plural(totals.unpriced_calls || 0, 'call')} ${UNPRICED_LABEL}.
        </p>`;
}
