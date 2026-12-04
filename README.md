# opencode-bridge

![The old way vs the bridge way](meme.png)

I've basically handed my whole life to Muse. Food, workouts, my 3D printer, the morning news. It runs all of it.

Coding was the last thing left, and I wasn't even doing the coding. I was copying prompts from Muse, pasting them into OpenCode on my PC, then copying the results back. A human USB cable.

So I quit that job too.

opencode-bridge lets Muse drive OpenCode directly. Start a session, send a prompt, read the result, stop it when it goes sideways. No middleman. I built it because I'm a lazy fuck, and this was the last job I was still doing by hand.

Thin MCP bridge to an OpenCode instance. Follows a standard FastMCP layout
(bearer-token middleware with constant-time compare, refuses HTTP without a
token, stdio supported).

## Tools

- `list_sessions(limit)` → `GET /api/session`
- `read_messages(session_id, limit)` → `GET /api/session/{id}/message`
- `read_message(session_id, message_id, max_chars=50000)` → same fetch, one message in full
- `send_prompt(session_id, text, agent="plan")` → `POST /api/session/{id}/prompt`,
  waits up to 600s via `POST /experimental/session/{id}/wait`, returns the
  final assistant message text
- `create_session(title)` → `POST /api/session`
- `interrupt(session_id)` → `POST /api/session/{id}/interrupt`
- `pending_results(since_token="", last_seen=null)` → watcher cache only, never blocks
- `ping` → connector probe

A background watcher (polls every `WATCH_POLL_SECONDS`, default 12s) tracks
sessions this bridge has touched and caches the latest message summary per
session. `pending_results` answers from that cache in well under a second:
pass back `next_token` (or per-session `last_seen` message ids) and poll
cheaply — `(nothing new)` is the tiny steady-state reply. `read_messages`
serves a fresh snapshot from the cache and falls back to a live fetch (or a
stale snapshot with a note when the live fetch times out mid-run).

OpenCode auth is HTTP Basic (`opencode` + `OPENCODE_SERVICE_PASSWORD`) against
`OPENCODE_BASE_URL`. Missing env vars fail loudly at startup. That is intended.

## Quick start (dev, this machine)

```sh
pip install -e .
cp .env.example .env  # fill in values yourself; never commit
python -m opencode_bridge --transport stdio
BRIDGE_AUTH_TOKEN=test-token OPENCODE_BASE_URL=https://... OPENCODE_SERVICE_PASSWORD=... \
  python -m opencode_bridge --transport http --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

Raw OpenCode check (uses env creds only):

```powershell
$pair = "opencode:$env:OPENCODE_SERVICE_PASSWORD"
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($pair))
Invoke-RestMethod -Uri "$env:OPENCODE_BASE_URL/api/session?limit=5&order=desc" `
  -Headers @{Authorization="Basic $b64"}
```

## Deployment

Run the bridge on any always-on host with network access to the OpenCode
instance it fronts:

- Start it under your process supervisor with the working directory set to
  the checkout.
- Keep secrets out of the repo: store the OpenCode service password in an OS
  keychain or secret store and inject it as `OPENCODE_SERVICE_PASSWORD` at
  launch; keep `BRIDGE_AUTH_TOKEN` in a chmod-600 env file read at startup.
- Expose the bridge over HTTPS through any tunnel or reverse proxy. The HTTP
  transport binds to loopback only and requires the bearer token on every
  `/mcp` request. Set `BRIDGE_PUBLIC_HOST` / `BRIDGE_PUBLIC_ORIGIN` when the
  public hostname differs from loopback.
- The code reads plain env vars only and assumes nothing about the env file
  path or the working directory.
