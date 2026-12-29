import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";

const EXPERIMENTS_YAML = "experiments/experiments.yaml";
const OUTPUT_FILE = "assets/data/experiments-prices.json";

function extractSymbols(yamlText) {
  const symbols = [];
  const regex = /^\s*symbol:\s*["']?([A-Za-z0-9._-]+)["']?\s*$/gm;
  let match;
  while ((match = regex.exec(yamlText)) !== null) {
    const sym = match[1].toUpperCase();
    if (!symbols.includes(sym)) {
      symbols.push(sym);
    }
  }
  return symbols;
}

async function fetchJson(url) {
  const res = await fetch(url, {
    headers: {
      "User-Agent": "GardenExperimentsBot/1.0",
      Accept: "application/json",
    },
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} for ${url}`);
  }
  return res.json();
}

async function fetchText(url) {
  const res = await fetch(url, {
    headers: { "User-Agent": "GardenExperimentsBot/1.0" },
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} for ${url}`);
  }
  return res.text();
}

async function fetchStockPrice(symbol) {
  // Primary: Yahoo Finance public chart API (no key required)
  try {
    const data = await fetchJson(
      `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&range=5d`,
    );
    const meta = data?.chart?.result?.[0]?.meta;
    const price = Number(meta?.regularMarketPrice ?? meta?.previousClose);
    if (Number.isFinite(price) && price > 0) {
      return { price: Number(price.toFixed(4)), currency: meta?.currency || "USD", source: "yahoo" };
    }
  } catch (err) {
    console.warn(`Yahoo lookup failed for ${symbol}: ${err.message}`);
  }

  // Fallback: Stooq daily CSV
  const csv = await fetchText(`https://stooq.com/q/l/?s=${encodeURIComponent(symbol.toLowerCase())}.us&f=sd2t2ohlcv&h&e=csv`);
  const lines = csv.trim().split(/\r?\n/);
  if (lines.length >= 2) {
    const cols = lines[1].split(",");
    const close = Number(cols[6]);
    if (Number.isFinite(close) && close > 0) {
      return { price: Number(close.toFixed(4)), currency: "USD", source: "stooq" };
    }
  }

  throw new Error(`Unable to fetch stock price for ${symbol}`);
}

async function fetchCryptoPrice(symbol) {
  // OKX public ticker works cleanly for BTC, HYPE, etc.
  try {
    const data = await fetchJson(`https://www.okx.com/api/v5/market/ticker?instId=${encodeURIComponent(symbol)}-USDT`);
    const last = Number(data?.data?.[0]?.last);
    if (Number.isFinite(last) && last > 0) {
      return { price: Number(last.toFixed(4)), currency: "USD", source: "okx" };
    }
  } catch (err) {
    console.warn(`OKX lookup failed for ${symbol}: ${err.message}`);
  }

  // Fallback: Binance public ticker
  const data = await fetchJson(`https://api.binance.com/api/v3/ticker/price?symbol=${encodeURIComponent(symbol)}USDT`);
  const price = Number(data?.price);
  if (Number.isFinite(price) && price > 0) {
    return { price: Number(price.toFixed(4)), currency: "USD", source: "binance" };
  }

  throw new Error(`Unable to fetch crypto price for ${symbol}`);
}

const CRYPTO_SYMBOLS = new Set(["BTC", "ETH", "SOL", "HYPE", "BNB", "OKB"]);

async function main() {
  if (!existsSync(EXPERIMENTS_YAML)) {
    console.log("No experiments.yaml found, skipping.");
    return;
  }

  const yamlText = await readFile(EXPERIMENTS_YAML, "utf8");
  const symbols = extractSymbols(yamlText);

  let existing = { updatedAt: null, prices: {} };
  if (existsSync(OUTPUT_FILE)) {
    try {
      existing = JSON.parse(await readFile(OUTPUT_FILE, "utf8"));
    } catch {
      existing = { updatedAt: null, prices: {} };
    }
  }

  const prices = { ...(existing.prices || {}) };
  let updatedAny = false;

  for (const symbol of symbols) {
    try {
      const result = CRYPTO_SYMBOLS.has(symbol)
        ? await fetchCryptoPrice(symbol)
        : await fetchStockPrice(symbol);
      prices[symbol] = result;
      updatedAny = true;
      console.log(`Updated ${symbol}: $${result.price} (${result.source})`);
    } catch (err) {
      console.warn(`Keeping previous price for ${symbol}: ${err.message}`);
    }
  }

  if (!updatedAny && existsSync(OUTPUT_FILE)) {
    console.log("No prices updated; preserving existing snapshot.");
    return;
  }

  await mkdir(path.dirname(OUTPUT_FILE), { recursive: true });
  await writeFile(
    OUTPUT_FILE,
    `${JSON.stringify(
      {
        updatedAt: new Date().toISOString(),
        prices,
      },
      null,
      2,
    )}\n`,
  );
  console.log(`Wrote ${OUTPUT_FILE}.`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
