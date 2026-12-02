# Deploy to Render

This deployment uses the backend Docker image and a separate Render Static Site for the React frontend. It does not run Ollama. Provider credentials are runtime environment variables and are never copied into the image.

## 1. Create the backend service

1. Push this repository to a private or public Git provider.
2. In Render, create **New → Web Service**, connect the repository, and choose **Docker**. Keep the repository root as the Docker build context.
3. Set the health check path to `/health`. Render builds the included `Dockerfile`; its command runs `python -m app.startup`.
4. Add the environment variables listed below. Set `ALLOWED_ORIGINS` temporarily to an empty value or local origin until the static site URL exists.

Required environment variables:

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | Gemini API key for `gemini-embedding-001` |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account identifier |
| `CLOUDFLARE_API_TOKEN` | Scoped Workers AI token |
| `ALLOWED_ORIGINS` | Exact frontend origin, e.g. `https://your-site.onrender.com`; comma-separated if needed, never `*` |
| `TRUST_CLOUDFLARE_CLIENT_IP` | Set `true` on Render so limits use its edge-provided `CF-Connecting-IP`; Render routes public web traffic through Cloudflare. Keep it `false` for direct/local deployments. [Render client IP note](https://render.com/articles/how-render-handles-ddos-attacks) |

Optional configuration: `LLM_MODEL` (defaults to `@cf/google/gemma-4-26b-a4b-it`), `CHAT_RATE_LIMIT_REQUESTS` (default `30`), `CHAT_RATE_LIMIT_WINDOW_SECONDS` (default `60`), `MAX_MESSAGE_LENGTH`, `MAX_HISTORY_MESSAGES`, `RELEVANCE_THRESHOLD`, and provider timeout/retry settings. Keep `RELEVANCE_THRESHOLD=0.35` unless separately evaluated.

## 2. Start and build the vector index

On container start, `app.startup` checks `/app/data/kb_index.json`. If it is missing, it runs `python -m app.rag.ingest` before starting Uvicorn. The index is created with the configured Gemini embedding model. Startup validates the model, dimension, and nonempty index before serving.

Render container disks may be ephemeral. The app rebuilds the small KB index on each start when it is absent. The first start therefore needs a valid Gemini key and enough time for embedding the KB. A persistent disk can preserve the index, but is not required.

Check the service health at `https://<backend>.onrender.com/health`; expected JSON is `{"status":"ok"}`. A successful health check confirms startup and index validation completed. Make one test chat request from the static site after configuration.

## 3. Deploy the frontend separately

Create **New → Static Site** in Render with the same repository and `frontend` as the root directory. Use:

- Build command: `npm ci && npm run build`
- Publish directory: `dist`
- Build-time environment variable: `VITE_API_URL=https://<backend>.onrender.com`

After Render assigns the static site URL, update the backend `ALLOWED_ORIGINS` to that exact origin and redeploy the backend. `/traces/{id}` and `/metrics` have no authentication and are publicly reachable on the Render web service. Do not deploy them to an untrusted public endpoint; place an external authenticated gateway in front if public access is required.

## 4. Rotate keys

If a provider key may have been exposed, revoke it in the provider dashboard, create a replacement, update the corresponding Render environment variable, and redeploy. Remove the old key from local `.env` files and rotate it anywhere else it was reused. Never paste credentials into source, build arguments, Docker layers, or issue reports.

## Local container alternative

Copy `.env.example` to `.env`, fill provider credentials, then run:

```sh
docker compose up --build
```

Compose runs only the app. The container ingests the KB if its index is missing. `curl http://localhost:8000/health` checks health. For a demo video, running locally and screen-recording is a valid alternative to cloud deployment.
