const maxSize = 1600;
const overlap = 200;
const maxHeadingSize = 160;

function characterBoundary(text: string, index: number) {
  return (text.codePointAt(index - 1) ?? 0) > 0xffff ? index - 1 : index;
}

function splitSection(text: string): string[] {
  const result = [];
  let start = 0;
  while (text.length - start > maxSize) {
    const window = text.slice(start, start + maxSize);
    const boundary = ['\n\n', '\n', '. ', ' ']
      .map((separator) => window.lastIndexOf(separator) + separator.length)
      .find((offset) => offset >= maxSize * 0.8);
    const end = characterBoundary(text, start + (boundary ?? maxSize));
    result.push(text.slice(start, end).trim());
    start = characterBoundary(text, end - overlap);
  }
  result.push(text.slice(start).trim());
  return result.filter(Boolean);
}

export function chunkMarkdown(docId: string, service: string, markdown: string): string[] {
  const sections: string[] = [];
  const headings: string[] = [];
  const lines: string[] = [];
  function flush() {
    const body = lines.join('\n').trim();
    lines.length = 0;
    if (!body) {
      return;
    }
    const section = headings.filter(Boolean).join(' > ') || 'Overview';
    const header = `[Doc: ${docId} | Section: ${section} | Service: ${service}]`;
    for (const part of splitSection(body)) {
      sections.push(`${header}\n${part}`);
    }
  }

  for (const line of markdown.replace(/\r\n?/g, '\n').split('\n')) {
    const heading = /^(#{1,3})\s+(.+)$/.exec(line);
    if (heading) {
      flush();
      headings.length = heading[1].length - 1;
      const title = heading[2].trim();
      headings.push(title.slice(0, characterBoundary(title, maxHeadingSize)));
    } else {
      lines.push(line);
    }
  }
  flush();
  return sections;
}
