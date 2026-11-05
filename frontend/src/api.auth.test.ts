import { afterEach, expect, it, vi } from "vitest";

import { askQuestion, getAuthSession, signOut } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("sends the in-memory CSRF token on a mutating request with same-origin cookies", async () => {
  const fetcher = vi.fn()
    .mockResolvedValueOnce(new Response(JSON.stringify({ enabled: true, authenticated: true, csrf_token: "csrf-test" }),
      { status: 200, headers: { "Content-Type": "application/json" } }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ answer: "Grounded", sources: [] }),
      { status: 200, headers: { "Content-Type": "application/json" } }))
    .mockResolvedValueOnce(new Response(null, { status: 204 }));
  vi.stubGlobal("fetch", fetcher);
  await getAuthSession();
  await askQuestion("What was revenue?");
  const options = fetcher.mock.calls[1][1] as RequestInit;
  expect(options.credentials).toBe("same-origin");
  expect(new Headers(options.headers).get("X-CSRF-Token")).toBe("csrf-test");
  expect(window.localStorage.getItem("csrf-test")).toBeNull();
  await signOut();
});
