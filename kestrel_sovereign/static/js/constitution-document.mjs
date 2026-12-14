// Split the released document for presentation only. Keep the signed source
// intact in state and keep every metadata field available to the reader.
export function constitutionDocument(text) {
    const header = /^---\r?\n((?:[\w-]+:[^\r\n]*\r?\n)+)---\r?\n(?:\r?\n)*(?=# )/.exec(text);
    if (!header || !/^constitution_version:[ \t]*\d+[ \t]*$/m.test(header[1])) return { body: text, metadata: null };
    return { body: text.slice(header[0].length), metadata: header[1].trimEnd() };
}

export function renderConstitution(content, text, markdown) {
    if (typeof markdown?.renderMarkdown !== 'function') {
        throw new Error('Load SharedMarkdown before mounting the Constitution panel.');
    }
    const document = content.ownerDocument;
    const { body, metadata } = constitutionDocument(text);
    content.innerHTML = markdown.renderMarkdown(body);
    if (metadata) {
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'Document metadata';
        const fields = document.createElement('pre');
        fields.textContent = metadata;
        fields.style.whiteSpace = 'pre-wrap';
        details.append(summary, fields);
        content.append(details);
    }
}
