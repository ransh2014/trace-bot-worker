// TRACE download proxy.
//
// GitHub release downloads are not readable by a web page (no CORS headers), so the site cannot show the
// real progress of a download started from a plain link. This Worker streams the same release files with
// the headers the page needs. It only serves the files of one repo's latest release, and only to the
// TRACE site (or localhost, for testing). Nothing is stored; the bytes are passed straight through.

const REPO = "ransh2014/gt7telemtrace";
const ASSETS = new Set([
  "gt7telem-windows.zip",
  "gt7telem-linux.zip",
  "gt7telem-macos.zip",
  "gt7telem-source.zip",
  "gt7telem-android.apk",
  "gt7telem-android-ai.apk",
]);
const SITE_ORIGINS = ["https://gt7trace.netlify.app"];
const DEV_ORIGIN = /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/;

function corsHeaders(origin) {
  const h = new Headers();
  if (origin && (SITE_ORIGINS.includes(origin) || DEV_ORIGIN.test(origin))) {
    h.set("Access-Control-Allow-Origin", origin);
    h.set("Access-Control-Expose-Headers", "Content-Length, X-File-Size");
  }
  h.set("Vary", "Origin");
  return h;
}

export default {
  async fetch(request) {
    const origin = request.headers.get("Origin");
    const cors = corsHeaders(origin);

    if (request.method === "OPTIONS") {
      cors.set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
      cors.set("Access-Control-Max-Age", "86400");
      return new Response(null, { status: 204, headers: cors });
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: cors });
    }

    const m = new URL(request.url).pathname.match(/^\/dl\/([A-Za-z0-9._-]+)$/);
    if (!m || !ASSETS.has(m[1])) {
      return new Response("Not found", { status: 404, headers: cors });
    }

    let upstream;
    try {
      upstream = await fetch(`https://github.com/${REPO}/releases/latest/download/${m[1]}`, {
        method: request.method,
        redirect: "follow",
        headers: { "User-Agent": "trace-dl-proxy" },
      });
    } catch (e) {
      return new Response("Upstream unreachable", { status: 502, headers: cors });
    }
    if (!upstream.ok) {
      return new Response("Upstream error", { status: 502, headers: cors });
    }

    const headers = new Headers(cors);
    headers.set("Content-Type", "application/octet-stream");
    headers.set("Cache-Control", "public, max-age=60");
    const len = upstream.headers.get("Content-Length");
    if (len) {
      headers.set("Content-Length", len);
      headers.set("X-File-Size", len);
    }
    return new Response(request.method === "HEAD" ? null : upstream.body, { status: 200, headers });
  },
};
