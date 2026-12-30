import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const SITE_DIR = "_site";

const DEFER_SCRIPT_SUFFIXES = [
  "site_libs/quarto-nav/quarto-nav.js",
  "site_libs/quarto-nav/headroom.min.js",
  "site_libs/clipboard/clipboard.min.js",
  "site_libs/quarto-search/autocomplete.umd.js",
  "site_libs/quarto-search/fuse.min.js",
  "site_libs/quarto-search/quarto-search.js",
  "site_libs/quarto-listing/list.min.js",
  "site_libs/quarto-listing/quarto-listing.js",
  "site_libs/quarto-html/popper.min.js",
  "site_libs/quarto-html/tippy.umd.min.js",
  "site_libs/quarto-html/anchor.min.js",
  "site_libs/bootstrap/bootstrap.min.js",
];

const HASHED_ASSETS = [
  "assets/css/page-chrome.css",
  "assets/css/post-layout.css",
  "assets/js/popular-content.js",
];

async function walkHtml(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  const files = [];

  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "site_libs") continue;
      files.push(...await walkHtml(fullPath));
    } else if (entry.isFile() && entry.name.endsWith(".html")) {
      files.push(fullPath);
    }
  }

  return files;
}

async function resolveTargetHtmlFiles() {
  const envList = process.env.QUARTO_PROJECT_OUTPUT_FILES;
  if (envList) {
    const resolved = [];
    for (const raw of envList.split(/\r?\n/)) {
      const trimmed = raw.trim();
      if (!trimmed || !trimmed.endsWith(".html")) continue;
      if (existsSync(trimmed)) {
        resolved.push(trimmed);
      } else {
        const underSite = path.join(SITE_DIR, trimmed);
        if (existsSync(underSite)) {
          resolved.push(underSite);
        }
      }
    }
    if (resolved.length > 0) {
      return [...new Set(resolved)];
    }
  }

  if (!existsSync(SITE_DIR)) return [];
  return walkHtml(SITE_DIR);
}

async function computeAssetHashes() {
  const hashes = new Map();
  for (const rel of HASHED_ASSETS) {
    const fullPath = path.join(SITE_DIR, rel);
    if (!existsSync(fullPath)) continue;
    try {
      const buf = await readFile(fullPath);
      const hash = createHash("sha256").update(buf).digest("hex").slice(0, 8);
      hashes.set(rel, hash);
    } catch {
      // ignore missing/unreadable asset
    }
  }
  return hashes;
}

const dimensionCache = new Map();

async function readImageDimensions(filePath) {
  const normalized = path.resolve(filePath);
  if (dimensionCache.has(normalized)) {
    return dimensionCache.get(normalized);
  }

  let result = null;
  try {
    if (existsSync(normalized)) {
      const buf = await readFile(normalized);
      let width = 0;
      let height = 0;

      // PNG: 89 50 4E 47 0D 0A 1A 0A + IHDR
      if (
        buf.length >= 24 &&
        buf[0] === 0x89 &&
        buf[1] === 0x50 &&
        buf[2] === 0x4e &&
        buf[3] === 0x47 &&
        buf[4] === 0x0d &&
        buf[5] === 0x0a &&
        buf[6] === 0x1a &&
        buf[7] === 0x0a
      ) {
        width = buf.readUInt32BE(16);
        height = buf.readUInt32BE(20);
      } else if (
        // WebP: RIFF....WEBP
        buf.length >= 30 &&
        buf.toString("ascii", 0, 4) === "RIFF" &&
        buf.toString("ascii", 8, 12) === "WEBP"
      ) {
        const chunk = buf.toString("ascii", 12, 16);
        if (chunk === "VP8 " && buf[23] === 0x9d && buf[24] === 0x01 && buf[25] === 0x2a) {
          width = buf.readUInt16LE(26) & 0x3fff;
          height = buf.readUInt16LE(28) & 0x3fff;
        } else if (chunk === "VP8L" && buf[20] === 0x2f) {
          const bits = buf.readUInt32LE(21);
          width = (bits & 0x3fff) + 1;
          height = ((bits >> 14) & 0x3fff) + 1;
        } else if (chunk === "VP8X") {
          width = 1 + buf.readUIntLE(24, 3);
          height = 1 + buf.readUIntLE(27, 3);
        }
      } else if (buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8) {
        // JPEG: scan SOF markers
        let offset = 2;
        while (offset + 9 < buf.length) {
          if (buf[offset] !== 0xff) break;
          while (offset < buf.length && buf[offset] === 0xff) offset += 1;
          if (offset >= buf.length) break;
          const marker = buf[offset];
          offset += 1;
          if (marker === 0xd8 || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
            continue;
          }
          if (offset + 2 > buf.length) break;
          const segmentLen = buf.readUInt16BE(offset);
          if (
            (marker >= 0xc0 && marker <= 0xc3) ||
            (marker >= 0xc5 && marker <= 0xc7) ||
            (marker >= 0xc9 && marker <= 0xcb) ||
            (marker >= 0xcd && marker <= 0xcf)
          ) {
            if (offset + 7 <= buf.length) {
              height = buf.readUInt16BE(offset + 3);
              width = buf.readUInt16BE(offset + 5);
            }
            break;
          }
          if (segmentLen < 2) break;
          offset += segmentLen;
        }
      }

      if (
        Number.isInteger(width) &&
        Number.isInteger(height) &&
        width >= 1 &&
        width <= 20000 &&
        height >= 1 &&
        height <= 20000
      ) {
        result = { width, height };
      }
    }
  } catch {
    result = null;
  }

  dimensionCache.set(normalized, result);
  return result;
}

function shouldDeferScript(src) {
  const clean = src.split("?")[0].split("#")[0];
  return DEFER_SCRIPT_SUFFIXES.some((suffix) => clean.endsWith(suffix));
}

function optimizeHead(head, fullHtml, assetHashes) {
  let out = head;

  // 1. Disable alternate & extra theme stylesheets in static <head> so preload scanner
  // skips downloading the inactive 526KB dark stylesheet on light-mode first paint.
  out = out.replace(/<link\b[^>]*>/gi, (tag) => {
    if (/\bclass="[^"]*\b(?:quarto-color-alternate|quarto-color-scheme-extra)\b[^"]*"/i.test(tag)) {
      return tag.replace(/\brel="stylesheet"/i, 'rel="disabled-stylesheet"');
    }
    return tag;
  });

  // 2. Defer whitelisted parser-blocking Quarto <head> scripts.
  out = out.replace(/<script\b[^>]*\bsrc="([^"]+)"[^>]*>/gi, (tag, src) => {
    if (/\b(?:defer|async)\b/i.test(tag) || /\btype="module"/i.test(tag)) {
      return tag;
    }
    if (shouldDeferScript(src)) {
      return tag.replace(/^<script\b/i, "<script defer");
    }
    return tag;
  });

  // 3. Inject preconnect hints for image CDN and AdSense when used on this page.
  const preconnects = [];
  if (fullHtml.includes("https://image.luozx.org/") && !out.includes('href="https://image.luozx.org"')) {
    preconnects.push('<link rel="preconnect" href="https://image.luozx.org" crossorigin>');
  }
  if (
    fullHtml.includes("pagead2.googlesyndication.com/pagead/js/adsbygoogle.js") &&
    !out.includes('href="https://pagead2.googlesyndication.com"')
  ) {
    preconnects.push('<link rel="preconnect" href="https://pagead2.googlesyndication.com" crossorigin>');
  }
  if (preconnects.length > 0) {
    const snippet = `\n${preconnects.join("\n")}`;
    if (/<meta\s+charset="utf-8"\s*\/?>/i.test(out)) {
      out = out.replace(/(<meta\s+charset="utf-8"\s*\/?>)/i, `$1${snippet}`);
    } else {
      out = out.replace(/<\/head>/i, `${snippet}\n</head>`);
    }
  }

  // 4. Fingerprint custom CSS/JS references in <head>.
  for (const [rel, hash] of assetHashes.entries()) {
    const escaped = rel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`(\\b(?:href|src)="[^"]*${escaped})(?:\\?[^"]*)?(")`, "gi");
    out = out.replace(re, `$1?v=${hash}$2`);
  }

  return out;
}

async function optimizeMainImages(mainHtml, htmlFilePath) {
  const htmlDir = path.dirname(htmlFilePath);
  const matches = [...mainHtml.matchAll(/<img\b[^>]*>/gi)];
  if (matches.length === 0) return mainHtml;

  let result = "";
  let lastIndex = 0;

  for (let imgIndex = 0; imgIndex < matches.length; imgIndex += 1) {
    const match = matches[imgIndex];
    const tag = match[0];
    const start = match.index;
    result += mainHtml.slice(lastIndex, start);
    lastIndex = start + tag.length;

    const extraAttrs = [];
    if (!/\bdecoding=/i.test(tag)) {
      extraAttrs.push('decoding="async"');
    }
    if (imgIndex >= 1 && !/\bloading=/i.test(tag)) {
      extraAttrs.push('loading="lazy"');
    }
    if (!/\bwidth=/i.test(tag) && !/\bheight=/i.test(tag)) {
      const srcMatch = tag.match(/\bsrc="([^"]+)"/i);
      if (srcMatch) {
        const rawSrc = srcMatch[1].split("?")[0].split("#")[0];
        if (rawSrc && !/^(?:https?:|\/\/|data:)/i.test(rawSrc)) {
          let decodedSrc = rawSrc;
          try {
            decodedSrc = decodeURIComponent(rawSrc);
          } catch {
            decodedSrc = rawSrc;
          }
          const imgPath = decodedSrc.startsWith("/")
            ? path.join(SITE_DIR, decodedSrc.slice(1))
            : path.resolve(htmlDir, decodedSrc);
          const dims = await readImageDimensions(imgPath);
          if (dims) {
            extraAttrs.push(`width="${dims.width}"`, `height="${dims.height}"`);
          }
        }
      }
    }

    if (extraAttrs.length > 0) {
      result += tag.replace(/\s*\/?>$/, (end) => ` ${extraAttrs.join(" ")}${end}`);
    } else {
      result += tag;
    }
  }

  result += mainHtml.slice(lastIndex);
  return result;
}

function fingerprintBodyAssets(bodyHtml, assetHashes) {
  let out = bodyHtml;
  for (const [rel, hash] of assetHashes.entries()) {
    const escaped = rel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`(\\b(?:href|src)="[^"]*${escaped})(?:\\?[^"]*)?(")`, "gi");
    out = out.replace(re, `$1?v=${hash}$2`);
  }
  return out;
}

const [htmlFiles, assetHashes] = await Promise.all([
  resolveTargetHtmlFiles(),
  computeAssetHashes(),
]);

let modifiedCount = 0;

for (const htmlFile of htmlFiles) {
  let original;
  try {
    original = await readFile(htmlFile, "utf8");
  } catch {
    continue;
  }

  const headCloseIdx = original.indexOf("</head>");
  if (headCloseIdx === -1) continue;

  const headEnd = headCloseIdx + "</head>".length;
  const headPart = original.slice(0, headEnd);
  let bodyPart = original.slice(headEnd);

  const newHead = optimizeHead(headPart, original, assetHashes);
  bodyPart = fingerprintBodyAssets(bodyPart, assetHashes);

  const mainMatch = bodyPart.match(/<main\b[^>]*>[\s\S]*?<\/main>/i);
  if (mainMatch) {
    const optimizedMain = await optimizeMainImages(mainMatch[0], htmlFile);
    if (optimizedMain !== mainMatch[0]) {
      bodyPart =
        bodyPart.slice(0, mainMatch.index) +
        optimizedMain +
        bodyPart.slice(mainMatch.index + mainMatch[0].length);
    }
  }

  const updated = newHead + bodyPart;
  if (updated !== original) {
    await writeFile(htmlFile, updated, "utf8");
    modifiedCount += 1;
  }
}

console.log(`[optimize-site] Optimized ${modifiedCount}/${htmlFiles.length} HTML files.`);
