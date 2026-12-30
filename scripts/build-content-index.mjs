import { mkdir, readdir, readFile, unlink, writeFile } from "node:fs/promises";
import path from "node:path";

const POSTS_DIR = "posts";
const TAGS_DIR = "tags";
const TAGS_YAML_FILE = process.env.TAGS_YAML_FILE || "tags/tags.yaml";
const PAGES_CMS_FILE = ".pages.yml";
const OUTPUT_FILE = "assets/data/content-index.json";
const HOME_TAGS_OUTPUT_FILE = "assets/data/home-tags.yaml";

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
    return trimmed
      .slice(1, -1)
      .replace(/\\(["\\nt])/g, (_, ch) => (ch === "n" ? "\n" : ch === "t" ? "\t" : ch));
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
      if (trimmedCats === "[]") {
        metadata.categories = [];
      } else if (trimmedCats.startsWith("[") && trimmedCats.endsWith("]")) {
        metadata.categories = trimmedCats
          .slice(1, -1)
          .split(",")
          .map((c) => unquote(c))
          .filter(Boolean);
      } else if (trimmedCats) {
        metadata.categories = [unquote(trimmedCats)].filter(Boolean);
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

function leadingSpaces(line) {
  const m = line.match(/^( *)/);
  return m ? m[1].length : 0;
}

function parseTagsYaml(source) {
  const lines = source.replace(/^\uFEFF/, "").split(/\r?\n/);
  const tags = [];
  let current = null;
  let propIndent = 2;

  const parseScalarOrBlock = (rawVal, startIdx, baseIndent) => {
    const trimmed = rawVal.trim();

    if (/^[|>][+-]?$/.test(trimmed)) {
      const isFolded = trimmed.startsWith(">");
      const collected = [];
      let idx = startIdx;

      while (idx + 1 < lines.length) {
        const nextLine = lines[idx + 1];
        if (nextLine.trim() === "" || leadingSpaces(nextLine) > baseIndent) {
          idx += 1;
          collected.push(nextLine);
        } else {
          break;
        }
      }

      while (collected.length && collected[collected.length - 1].trim() === "") {
        collected.pop();
      }

      const nonEmptyIndents = collected
        .filter((l) => l.trim() !== "")
        .map((l) => leadingSpaces(l));
      const minIndent = nonEmptyIndents.length ? Math.min(...nonEmptyIndents) : baseIndent + 2;
      const stripped = collected.map((l) => (l.trim() === "" ? "" : l.slice(minIndent)));

      let value;
      if (isFolded) {
        const paragraphs = [];
        let buf = [];
        for (const l of stripped) {
          if (l === "") {
            if (buf.length) {
              paragraphs.push(buf.join(" "));
              buf = [];
            }
          } else {
            buf.push(l.trim());
          }
        }
        if (buf.length) paragraphs.push(buf.join(" "));
        value = paragraphs.join("\n\n");
      } else {
        value = stripped.join("\n");
      }

      return { value, nextIdx: idx };
    }

    if (trimmed === "true") return { value: true, nextIdx: startIdx };
    if (trimmed === "false") return { value: false, nextIdx: startIdx };

    if (
      (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'"))
    ) {
      return { value: unquote(trimmed), nextIdx: startIdx };
    }

    let combined = trimmed;
    let idx = startIdx;
    while (idx + 1 < lines.length) {
      const nextLine = lines[idx + 1];
      if (
        nextLine.trim() !== "" &&
        !nextLine.trim().startsWith("#") &&
        leadingSpaces(nextLine) > baseIndent
      ) {
        idx += 1;
        combined = `${combined} ${nextLine.trim()}`.trim();
      } else {
        break;
      }
    }

    return { value: unquote(combined), nextIdx: idx };
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }

    const itemMatch = line.match(/^-\s*(.*)$/);
    if (itemMatch) {
      current = {};
      tags.push(current);
      propIndent = 2;

      const rest = itemMatch[1].trim();
      if (rest) {
        const kv = rest.match(/^([A-Za-z0-9_-]+):\s*(.*)$/);
        if (kv) {
          const [, key, rawVal] = kv;
          const parsed = parseScalarOrBlock(rawVal, i, propIndent);
          current[key] = parsed.value;
          i = parsed.nextIdx;
        }
      }
      continue;
    }

    if (current) {
      const indent = leadingSpaces(line);
      const kv = line.match(/^\s+([A-Za-z0-9_-]+):\s*(.*)$/);
      if (kv && indent >= propIndent) {
        const [, key, rawVal] = kv;
        const parsed = parseScalarOrBlock(rawVal, i, indent);
        current[key] = parsed.value;
        i = parsed.nextIdx;
      }
    }
  }

  return tags;
}

function buildCategoryPageQmd(tag) {
  const summaryText = String(tag.summary || tag.description || "")
    .replace(/\s+/g, " ")
    .trim();
  return `---
title: ${tag.id}
description: ${JSON.stringify(summaryText)}
aliases:
  - /categories/${tag.id}.html
page-layout: full
toc: false
author: ""
listing:
  id: category-posts
  contents: ../posts/**/*.qmd
  include:
    categories: ${tag.id}
  sort: date desc
  feed: true
  fields:
    - date
    - title
    - categories
  template: ./archive.ejs.md
  categories: false
  sort-ui: false
  filter-ui: false
---

:::{#category-posts}
:::
`;
}

async function syncCategoryPages(registeredTags) {
  await mkdir(TAGS_DIR, { recursive: true });
  const validFiles = new Set();

  for (const tag of registeredTags) {
    if (!tag.id) continue;
    const filename = `${tag.id}.qmd`;
    validFiles.add(filename);
    const targetPath = path.join(TAGS_DIR, filename);
    const expected = buildCategoryPageQmd(tag);
    let existing = null;
    try {
      existing = await readFile(targetPath, "utf8");
    } catch {
      existing = null;
    }
    if (existing !== expected) {
      await writeFile(targetPath, expected, "utf8");
      console.log(`[tags] Synced category listing page: ${targetPath}`);
    }
  }

  if (validFiles.size > 0) {
    const entries = await readdir(TAGS_DIR, { withFileTypes: true });
    for (const entry of entries) {
      if (!entry.isFile() || !entry.name.endsWith(".qmd") || validFiles.has(entry.name)) {
        continue;
      }
      const obsoletePath = path.join(TAGS_DIR, entry.name);
      const content = await readFile(obsoletePath, "utf8");
      if (content.includes("id: category-posts")) {
        await unlink(obsoletePath);
        console.log(`[tags] Removed obsolete tag listing page: ${obsoletePath}`);
      }
    }
  }
}

async function syncPagesCmsTagOptions(registeredTags) {
  const sorted = [...registeredTags]
    .filter((t) => t.id && t.label)
    .sort((a, b) => a.id.localeCompare(b.id));
  if (sorted.length === 0) return;

  let existing;
  try {
    existing = await readFile(PAGES_CMS_FILE, "utf8");
  } catch {
    return;
  }

  const pattern =
    /(^\s*- name: (?:categories|related)\r?\n\s*label: (?:分类标签|关联站内标签)\r?\n\s*type: select\r?\n\s*options:\r?\n\s*multiple: true\r?\n(\s*)values:\r?\n)((?:\2  - \{ value: [^\r\n]+\r?\n?)*)/gm;

  const updated = existing.replace(pattern, (_full, header, valuesIndent) => {
    const lines = sorted
      .map((t) => `${valuesIndent}  - { value: ${t.id}, label: ${JSON.stringify(`${t.id} — ${t.label}`)} }\n`)
      .join("");
    return `${header}${lines}`;
  });

  if (updated !== existing) {
    await writeFile(PAGES_CMS_FILE, updated, "utf8");
    console.log(`[tags] Synced tag dropdown options in ${PAGES_CMS_FILE}`);
  }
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

async function collectContentItems(dir) {
  const files = await walk(dir);
  const collected = [];

  for (const file of files) {
    const source = await readFile(file, "utf8");
    const metadata = parseFrontMatter(extractFrontMatter(source));

    if (String(metadata.draft || "").toLowerCase() === "true") {
      continue;
    }

    const url = toOutputUrl(file);
    collected.push({
      title: metadata.title || path.basename(file, ".qmd"),
      description: metadata.description || "",
      date: metadata.date || "",
      categories: Array.isArray(metadata.categories) ? metadata.categories : [],
      url,
      aliases: aliasesFor(url),
      sourcePath: file.replaceAll(path.sep, "/"),
    });
  }

  collected.sort((a, b) => String(b.date).localeCompare(String(a.date)));
  return collected;
}

const tagsYamlRaw = await readFile(TAGS_YAML_FILE, "utf8");
const rawTags = parseTagsYaml(tagsYamlRaw);

const registryErrors = [];
const registeredMap = new Map();

for (const entry of rawTags) {
  const id = String(entry.id || "").trim();
  const label = String(entry.label || "").trim();
  const summary = String(entry.summary || "").trim();
  const description = String(entry.description || "").trim();

  if (!id) {
    registryErrors.push("tags/tags.yaml 中存在缺少 id 的条目。");
    continue;
  }
  if (registeredMap.has(id)) {
    registryErrors.push(`tags/tags.yaml 中存在重复的标签 id: "${id}"。`);
    continue;
  }
  if (!label || !description) {
    registryErrors.push(
      `标签 "${id}" 在 tags/tags.yaml 中缺少 ${!label ? "label（中文短名）" : "description（详细含义说明）"}。`,
    );
  }

  registeredMap.set(id, {
    id,
    label,
    summary: summary || description.replace(/\s+/g, " ").trim(),
    description,
    show_on_home: entry.show_on_home === true,
  });
}

const items = await collectContentItems(POSTS_DIR);

// tagOrigins tracks earliest post per tag (used by post right-margin "🫘 种子篇" & dialog)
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

// Only posts/ count as articles. `items` is sorted newest first, so the first hit per tag
// is its latest post.
const tagStats = {};
const tagUsageFiles = new Map();

for (const item of items) {
  for (const cat of item.categories) {
    if (!tagStats[cat]) {
      tagStats[cat] = { count: 0, latest: { url: item.url, title: item.title, date: item.date } };
      tagUsageFiles.set(cat, []);
    }
    tagStats[cat].count += 1;
    tagUsageFiles.get(cat).push(item.sourcePath);
  }
}

// Identify any tags used in posts that are missing from tags/tags.yaml or lack description
const unregisteredTags = [];
for (const [cat, files] of tagUsageFiles.entries()) {
  const reg = registeredMap.get(cat);
  if (!reg || !reg.description) {
    unregisteredTags.push({
      id: cat,
      reason: !reg ? "未在 tags/tags.yaml 中登记" : "缺少 description 含义说明",
      count: files.length,
      files,
    });
  }
}

const isStrict =
  process.env.STRICT_TAGS !== "0" &&
  (process.env.STRICT_TAGS === "1" ||
    process.env.GITHUB_REF_NAME === "main" ||
    process.env.GITHUB_REF === "refs/heads/main");

if (registryErrors.length > 0 || unregisteredTags.length > 0) {
  console.warn("\n⚠️  [tags] 标签说明校验发现待完善项：");
  for (const err of registryErrors) {
    console.warn(`  - ${err}`);
  }
  for (const u of unregisteredTags) {
    console.warn(`  - 标签 "${u.id}" (${u.reason})，使用于: ${u.files.join(", ")}`);
  }
  console.warn(`  -> 请在 ${TAGS_YAML_FILE} 中补充对应标签的说明。\n`);

  if (isStrict) {
    console.error("❌ [tags] 正式环境构建要求所有使用的标签均已在 tags/tags.yaml 填写完整说明，构建已中止。");
    process.exit(1);
  }
}

// Sync tags/<id>.qmd, .pages.yml dropdowns, and static homepage tags YAML
if (!process.env.TAGS_YAML_FILE) {
  const registeredList = [...registeredMap.values()];
  await syncCategoryPages(registeredList);
  await syncPagesCmsTagOptions(registeredList);

  const homeTagsYaml =
    registeredList
      .filter((t) => t.show_on_home)
      .map((t) => {
        const latest = tagStats[t.id]?.latest;
        return [
          `- id: ${JSON.stringify(t.id)}`,
          `  label: ${JSON.stringify(t.label)}`,
          `  summary: ${JSON.stringify(t.summary)}`,
          `  latest_title: ${JSON.stringify(latest?.title || "")}`,
          `  latest_url: ${JSON.stringify(latest?.url || "")}`,
        ].join("\n");
      })
      .join("\n") + "\n";

  await mkdir(path.dirname(HOME_TAGS_OUTPUT_FILE), { recursive: true });
  let existingHomeTags = null;
  try {
    existingHomeTags = await readFile(HOME_TAGS_OUTPUT_FILE, "utf8");
  } catch {
    existingHomeTags = null;
  }
  if (existingHomeTags !== homeTagsYaml) {
    await writeFile(HOME_TAGS_OUTPUT_FILE, homeTagsYaml, "utf8");
  }
}

await mkdir(path.dirname(OUTPUT_FILE), { recursive: true });
await writeFile(
  OUTPUT_FILE,
  `${JSON.stringify(
    {
      generatedAt: new Date().toISOString(),
      tagOrigins,
      tagStats,
      unregisteredTags,
      items,
    },
    null,
    2,
  )}\n`,
);

console.log(`Wrote ${OUTPUT_FILE} with ${items.length} posts and ${registeredMap.size} registered tags.`);
