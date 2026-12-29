import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const POSTS_DIR = "posts";
const OUTPUT_FILE = "assets/data/content-index.json";

const scalarKeys = new Set(["title", "description", "date", "draft"]);

async function walk(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  const files = [];

  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);

    if (entry.isDirectory()) {
      files.push(...await walk(fullPath));
    } else if (entry.isFile() && entry.name.endsWith(".qmd")) {
      files.push(fullPath);
    }
  }

  return files;
}

function extractFrontMatter(source) {
  const normalized = source.replace(/^\uFEFF/, "");
  if (!normalized.startsWith("---\n") && !normalized.startsWith("---\r\n")) {
    return "";
  }

  const end = normalized.search(/\r?\n---(?:\r?\n|$)/);
  if (end === -1) {
    return "";
  }

  const start = normalized.indexOf("\n") + 1;
  return normalized.slice(start, end);
}

function unquote(value) {
  const trimmed = value.trim();

  if (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) {
    return trimmed.slice(1, -1).replace(/\\(["\\])/g, "$1");
  }

  if (trimmed.startsWith("'") && trimmed.endsWith("'") && trimmed.length >= 2) {
    return trimmed.slice(1, -1).replace(/''/g, "'");
  }

  return trimmed;
}

function parseFrontMatter(frontMatter) {
  const metadata = {};
  const lines = frontMatter.split(/\r?\n/);

  for (let i = 0; i < lines.length; i += 1) {
    const match = lines[i].match(/^([A-Za-z0-9_-]+):\s*(.*)$/);
    if (!match) {
      continue;
    }

    const [, key, rawValue] = match;
    if (key === "categories") {
      const trimmedCats = rawValue.trim();
      if (trimmedCats.startsWith("[") && trimmedCats.endsWith("]")) {
        metadata.categories = trimmedCats
          .slice(1, -1)
          .split(",")
          .map((c) => unquote(c))
          .filter(Boolean);
      } else {
        const list = [];
        while (i + 1 < lines.length && /^\s*-\s+/.test(lines[i + 1])) {
          i += 1;
          const item = unquote(lines[i].replace(/^\s*-\s+/, ""));
          if (item) list.push(item);
        }
        metadata.categories = list;
      }
      continue;
    }

    if (!scalarKeys.has(key)) {
      continue;
    }

    const trimmed = rawValue.trim();

    if (/^[|>][+-]?$/.test(trimmed)) {
      const isFolded = trimmed.startsWith(">");
      const blockLines = [];

      while (i + 1 < lines.length && (/^\s+/.test(lines[i + 1]) || lines[i + 1].trim() === "")) {
        i += 1;
        blockLines.push(lines[i].trim());
      }

      while (blockLines.length && blockLines[blockLines.length - 1] === "") {
        blockLines.pop();
      }

      metadata[key] = isFolded
        ? blockLines.filter(Boolean).join(" ")
        : blockLines.join("\n");
      continue;
    }

    let combined = rawValue;
    while (i + 1 < lines.length && /^\s+\S/.test(lines[i + 1])) {
      i += 1;
      combined = `${combined.trim()} ${lines[i].trim()}`;
    }

    metadata[key] = unquote(combined);
  }

  return metadata;
}

function toOutputUrl(sourcePath) {
  const withoutExt = sourcePath.replace(/\.qmd$/, "").replaceAll(path.sep, "/");
  return `/${withoutExt}.html`;
}

function aliasesFor(url) {
  const aliases = new Set([url]);

  if (url.endsWith("/index.html")) {
    aliases.add(url.replace(/\/index\.html$/, "/"));
    aliases.add(url.replace(/\/index\.html$/, ""));
  } else if (url.endsWith(".html")) {
    aliases.add(url.replace(/\.html$/, ""));
  }

  return [...aliases];
}

const files = await walk(POSTS_DIR);
const items = [];

for (const file of files) {
  const source = await readFile(file, "utf8");
  const metadata = parseFrontMatter(extractFrontMatter(source));

  if (metadata.draft === "true") {
    continue;
  }

  const url = toOutputUrl(file);
  items.push({
    title: metadata.title || path.basename(file, ".qmd"),
    description: metadata.description || "",
    date: metadata.date || "",
    categories: Array.isArray(metadata.categories) ? metadata.categories : [],
    url,
    aliases: aliasesFor(url),
    sourcePath: file.replaceAll(path.sep, "/"),
  });
}

items.sort((a, b) => String(b.date).localeCompare(String(a.date)));

const tagOrigins = {};
for (const item of [...items].reverse()) {
  for (const cat of item.categories) {
    if (!tagOrigins[cat]) {
      tagOrigins[cat] = {
        url: item.url,
        title: item.title,
        date: item.date,
        count: 0,
      };
    }
    tagOrigins[cat].count += 1;
  }
}

await mkdir(path.dirname(OUTPUT_FILE), { recursive: true });
await writeFile(
  OUTPUT_FILE,
  `${JSON.stringify({
    generatedAt: new Date().toISOString(),
    tagOrigins,
    items,
  }, null, 2)}\n`,
);

console.log(`Wrote ${OUTPUT_FILE} with ${items.length} posts.`);
