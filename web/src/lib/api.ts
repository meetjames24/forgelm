export const API_BASE =
  typeof window === "undefined"
    ? `http://127.0.0.1:${process.env.LAB_API_PORT || "8333"}`
    : "";

export const WS_BASE =
  typeof window === "undefined"
    ? `ws://127.0.0.1:${process.env.LAB_API_PORT || "8333"}`
    : `ws://${window.location.hostname}:8333`;

export async function apiFetch<T = any>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      // ignore
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}
