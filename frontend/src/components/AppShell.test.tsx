import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { AppShell } from "./AppShell";

afterEach(cleanup);
describe("Signal Ledger navigation", () => {
  it("keeps all six destinations and the real connection state", () => {
    render(<MemoryRouter initialEntries={["/reports"]}><AppShell backendStatus="offline"><p>Report content</p></AppShell></MemoryRouter>);
    expect(screen.getAllByRole("link")).toHaveLength(6);
    expect(screen.getByRole("link", { name: "Financial Reports" }).getAttribute("aria-current")).toBe("page");
    expect(screen.getAllByText("API offline").length).toBeGreaterThan(0);
    expect(screen.getByText("Report content")).toBeTruthy();
  });
  it("opens and closes mobile navigation without replacing page content", () => {
    render(<MemoryRouter><AppShell backendStatus="online"><p>Coverage content</p></AppShell></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(screen.getByRole("button", { name: "Close navigation overlay" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close navigation overlay" }));
    expect(screen.queryByRole("button", { name: "Close navigation overlay" })).toBeNull();
    expect(screen.getByText("Coverage content")).toBeTruthy();
  });
});
