import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Marked } from 'marked';
import { JSDOM } from 'jsdom';
import createDOMPurify from 'dompurify';
import { constitutionDocument, renderConstitution } from '../../kestrel_sovereign/static/js/constitution-document.mjs';

function edition(directory) {
    return readFileSync(new URL('../../kestrel_sovereign/data/' + directory + 'KESTREL_CONSTITUTION.md', import.meta.url), 'utf8');
}

test('the second edition opens on the title and retains the entire signed body', () => {
    const source = edition('constitutions/v2/').replaceAll('\r\n', '\n');
    for (const text of [source, source.replaceAll('\n', '\r\n')]) {
        const { body, metadata } = constitutionDocument(text);
        assert.equal(metadata, text.split('---')[1].trim());
        assert.equal(body, text.slice(text.indexOf('# The Kestrel Constitution')));
        assert.match(body, /Second constitutional release/);
        assert.match(body, /### Choice and exit/);
    }
});

test('plain editions, internal rules and ambiguous delimiters stay visible', () => {
    for (const text of [
        edition(''), '# Rules\n---\nstatus: active\n---\n# Next',
        '---\nstatus: open\n# Unclosed', '---\nA right\n---\n# After',
        '---\nNote: a right\n---\n# Next', '---\nconstitution_version: 2\n---\nA paragraph without a title'
    ]) {
        assert.deepEqual(constitutionDocument(text), { body: text, metadata: null });
    }
});

test('the reader keeps every release field in a collapsed, text-only disclosure and replaces it on reload', t => {
    const { window } = new JSDOM('<article></article>', { runScripts: 'outside-only' });
    t.after(() => window.close());
    const content = window.document.querySelector('article');
    const source = edition('constitutions/v2/');
    assert.throws(() => renderConstitution(content, source, undefined), /SharedMarkdown/);
    window.marked = new Marked();
    window.DOMPurify = createDOMPurify(window);
    window.eval(readFileSync(new URL('../../kestrel_sovereign/static/shared/markdown/parse.js', import.meta.url), 'utf8'));
    renderConstitution(content, source, window);
    assert.equal(content.firstElementChild.tagName, 'H1');
    assert.equal(content.firstElementChild.textContent, 'The Kestrel Constitution');
    assert.ok([...content.querySelectorAll('h3')].some(h => h.textContent === 'Choice and exit'));
    const disclosure = content.querySelector('details');
    assert.equal(disclosure.open, false);
    assert.equal(disclosure.querySelector('pre').textContent, source.split('---')[1].trim());
    disclosure.remove();
    assert.doesNotMatch(content.textContent, /constitution_version/);
    renderConstitution(content, source.replace('constitution_version: 2', 'constitution_version: 2\nnote: <b>literal</b>'), window);
    assert.match(content.querySelector('pre').textContent, /<b>literal<\/b>/);
    assert.equal(content.querySelector('pre b'), null);
    renderConstitution(content, edition(''), window);
    assert.equal(content.querySelector('details'), null);
});
