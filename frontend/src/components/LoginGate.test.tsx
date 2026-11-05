import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { ApiError, signIn } from "../api";
import { LoginGate } from "./LoginGate";

vi.mock("../api", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api")>()).ApiError,
  signIn: vi.fn(),
}));

beforeEach(() => vi.mocked(signIn).mockReset());
afterEach(cleanup);

it("shows safe login failures and only opens the workspace after success", async () => {
  vi.mocked(signIn).mockRejectedValueOnce(new ApiError("Invalid password", 401))
    .mockResolvedValueOnce({ enabled: true, authenticated: true, csrf_token: "token" });
  const onSignedIn = vi.fn();
  render(<LoginGate onSignedIn={onSignedIn} />);
  const input = screen.getByLabelText("Password") as HTMLInputElement;
  fireEvent.change(input, { target: { value: "private password" } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in securely" }));
  expect(await screen.findByText("Invalid password")).toBeTruthy();
  expect(onSignedIn).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Sign in securely" }));
  await waitFor(() => expect(onSignedIn).toHaveBeenCalledTimes(1));
  expect(input.value).toBe("");
});

it("keeps connection failures distinct from password failures", () => {
  const retry = vi.fn();
  render(<LoginGate onSignedIn={vi.fn()} connectionError="API unavailable" onRetry={retry} />);
  expect(screen.getByRole("alert").textContent).toContain("API unavailable");
  fireEvent.click(screen.getByRole("button", { name: "Retry connection" }));
  expect(retry).toHaveBeenCalledOnce();
});
