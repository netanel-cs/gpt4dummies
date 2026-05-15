#!/usr/bin/env node
/**
 * Mirror every markdown chapter at the repo root into website/docs/.
 *
 * For each copy we extract the first heading and inject Docusaurus
 * frontmatter so the sidebar/page show a clean title:
 *   - `title`: the full heading, with any leading "Chapter N:" stripped
 *   - `sidebar_label`: the title without trailing parentheticals, kept short
 *
 * The original markdown files at the repo root are never modified, so
 * GitHub keeps rendering them exactly as the author wrote them.
 *
 * Re-running this script is safe: docs/ is wiped first.
 */
import {readdirSync, statSync, mkdirSync, rmSync, readFileSync, writeFileSync} from 'node:fs';
import {dirname, join, relative, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const websiteRoot = resolve(__dirname, '..');
const repoRoot = resolve(websiteRoot, '..');
const docsDir = join(websiteRoot, 'docs');

const CHAPTER_PREFIX = /^chapter\s+\d+\s*[:.\-]\s*/i;
const HEADING_RE = /^\s*#{1,6}\s+(.+?)\s*$/m;

/** Best-effort sidebar label: drop trailing "(...)" and tidy whitespace. */
function toSidebarLabel(title) {
  return title.replace(/\s*\([^)]*\)\s*$/, '').trim();
}

/** Escape backslashes and double quotes for YAML double-quoted strings. */
function yamlString(value) {
  return `"${value.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

/** Per-file overrides for files where the H1 isn't ideal. */
const overrides = {
  'README.md': {title: 'Building a Transformer', sidebar_label: 'Course Home'},
  'appendix-math-symbols-quick-reference.md': {
    title: 'Math Symbols Quick Reference',
    sidebar_label: 'Math Symbols',
  },
};

function deriveFrontmatter(filename, body) {
  if (overrides[filename]) return overrides[filename];

  const match = body.match(HEADING_RE);
  if (!match) return null;

  const raw = match[1].replace(CHAPTER_PREFIX, '').trim();
  return {
    title: raw,
    sidebar_label: toSidebarLabel(raw),
  };
}

function renderFrontmatter(fm) {
  const lines = ['---'];
  for (const [key, value] of Object.entries(fm)) {
    lines.push(`${key}: ${yamlString(value)}`);
  }
  lines.push('---', '');
  return lines.join('\n');
}

mkdirSync(docsDir, {recursive: true});
for (const entry of readdirSync(docsDir)) {
  rmSync(join(docsDir, entry), {force: true, recursive: true});
}

const chapters = readdirSync(repoRoot).filter((name) => {
  if (!name.endsWith('.md')) return false;
  return statSync(join(repoRoot, name)).isFile();
});

if (chapters.length === 0) {
  console.error(`[sync-docs] No markdown files found at ${repoRoot}`);
  process.exit(1);
}

let withFrontmatter = 0;
for (const file of chapters) {
  const body = readFileSync(join(repoRoot, file), 'utf8');
  const fm = deriveFrontmatter(file, body);
  const out = fm ? renderFrontmatter(fm) + body : body;
  if (fm) withFrontmatter += 1;
  writeFileSync(join(docsDir, file), out);
}

console.log(
  `[sync-docs] Copied ${chapters.length} markdown files into ${relative(websiteRoot, docsDir)}/ ` +
    `(injected frontmatter for ${withFrontmatter}).`,
);
