# Garden Popular Content Worker

This Worker refreshes `/popular.json` once per day from Google Analytics 4 (GA4) Data API v1 path metrics and stores the public JSON payload in Workers KV.

## Setup

1. Create a KV namespace (already configured in `wrangler.jsonc`):

   ```sh
   npx wrangler@latest kv namespace create POPULAR_CONTENT
   ```

2. Set your numeric GA4 Property ID in `wrangler.jsonc` (`GA4_PROPERTY_ID`).

3. Store the Google Cloud service account JSON as a Worker secret:

   ```sh
   npx wrangler@latest secret put GA4_SERVICE_ACCOUNT_JSON
   ```

   Grant that service account's `client_email` **Viewer** access to your GA4 property.

4. Optional: store a manual refresh token so you can populate KV immediately after deploy:

   ```sh
   npx wrangler@latest secret put REFRESH_TOKEN
   ```

5. Deploy:

   ```sh
   npx wrangler@latest deploy
   ```

The route in `wrangler.jsonc` serves `https://luozx.org/popular.json`. The scheduled trigger runs at `18:20 UTC`, which is `03:20` in Asia/Tokyo.

## Local Checks

Run the Worker locally and trigger the scheduled handler:

```sh
npx wrangler@latest dev --test-scheduled
```

Then open:

```text
http://localhost:8787/__scheduled
```

The Worker reads the public content index from `https://luozx.org/assets/data/content-index.json`, calls GA4 Data API `runReport` with `pagePath` and `screenPageViews`, keeps only paths that match indexed posts, and writes the top items to KV under `popular.json`.

If `REFRESH_TOKEN` is configured, you can refresh production manually:

```sh
curl -X POST https://luozx.org/popular.json \
  -H "Authorization: Bearer $REFRESH_TOKEN"
```
