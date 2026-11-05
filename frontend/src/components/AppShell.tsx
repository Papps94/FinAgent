import {
  Bot,
  Building2,
  FileText,
  ChartNoAxesCombined,
  LayoutDashboard,
  LogOut,
  Menu,
  PanelLeftClose,
  Sparkles,
  X,
} from "lucide-react";
import { useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";

interface AppShellProps {
  children: ReactNode;
  backendStatus: "checking" | "online" | "offline";
  onSignOut?: () => void;
}

const navigation = [
  { label: "Overview", path: "/", icon: LayoutDashboard },
  { label: "AI Assistant", path: "/assistant", icon: Bot },
  { label: "Financial Analysis", path: "/analysis", icon: ChartNoAxesCombined },
  { label: "Financial Reports", path: "/reports", icon: FileText },
  { label: "Companies", path: "/companies", icon: Building2 },
  { label: "Documents", path: "/documents", icon: FileText },
];

function Logo({ onLight = false }: { onLight?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="grid size-10 place-items-center rounded-xl bg-mint-400 text-ink-950 shadow-[0_0_0_4px_rgba(136,216,203,0.08)]">
        <Sparkles size={20} strokeWidth={2.4} />
      </div>
      <div>
        <p className={`text-[17px] font-semibold tracking-[-0.02em] ${onLight ? "text-ink-950" : "text-white"}`}>FinAgent</p>
        <p className={`text-[10px] font-medium tracking-wide ${onLight ? "text-slate-500" : "text-slate-400"}`}>
          Intelligence
        </p>
      </div>
    </div>
  );
}

function StatusIndicator({ status }: { status: AppShellProps["backendStatus"] }) {
  const labels = {
    checking: "Connecting",
    online: "API connected",
    offline: "API offline",
  };
  const dotColors = {
    checking: "bg-amber-400",
    online: "bg-mint-400",
    offline: "bg-rose-400",
  };

  return (
    <div className="flex items-center gap-2 text-xs text-slate-400">
      <span className={`size-2 rounded-full ${dotColors[status]}`} />
      {labels[status]}
    </div>
  );
}

export function AppShell({ children, backendStatus, onSignOut }: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const currentPage = navigation.find((item) => item.path === location.pathname)?.label ?? "Research workspace";

  const sidebar = (
    <>
      <div className="flex h-20 items-center justify-between border-b border-white/7 px-5">
        <Logo />
        <button
          className="rounded-lg p-2 text-slate-400 transition hover:bg-white/8 hover:text-white lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-label="Close navigation"
        >
          <X size={20} />
        </button>
      </div>

      <nav className="flex-1 space-y-1 px-3 py-6" aria-label="Primary navigation">
        <p className="mb-3 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-600">
          Workspace
        </p>
        {navigation.map(({ label, path, icon: Icon }) => (
          <NavLink
            key={path}
            to={path}
            end={path === "/"}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
                isActive
                  ? "bg-mint-400/20 text-white shadow-[inset_3px_0_0_#88d8cb]"
                  : "text-slate-400 hover:bg-white/6 hover:text-slate-100"
              }`
            }
          >
            <Icon size={18} className="shrink-0" strokeWidth={1.8} />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="m-3 rounded-2xl border border-white/8 bg-white/[0.035] p-4">
        <div className="mb-3 flex items-center gap-2 text-xs font-medium text-slate-300">
          <PanelLeftClose size={14} />
          Research workspace
        </div>
        <p className="mb-4 text-xs leading-5 text-slate-500">
          Grounded answers from indexed financial reports.
        </p>
        <StatusIndicator status={backendStatus} />
        {onSignOut && <button type="button" onClick={onSignOut}
          className="mt-4 flex w-full items-center gap-2 rounded-lg border border-white/10 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-white/20 hover:bg-white/8 hover:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-mint-400">
          <LogOut size={14} /> Sign out
        </button>}
      </div>
    </>
  );

  return (
    <div className="signal-ledger min-h-screen bg-fog-50">
      <aside className="workspace-rail fixed inset-y-0 left-0 z-40 hidden w-64 flex-col bg-ink-950 lg:flex">
        {sidebar}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <button
            className="absolute inset-0 bg-ink-950/55 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation overlay"
          />
          <aside className="relative flex h-full w-[min(82vw,304px)] flex-col bg-ink-950 shadow-2xl">
            {sidebar}
          </aside>
        </div>
      )}

      <div className="lg:pl-64">
        <div className="workspace-bar hidden lg:flex">
          <span>Research workspace <span aria-hidden="true">/</span> <strong>{currentPage}</strong></span>
          <StatusIndicator status={backendStatus} />
        </div>
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-slate-200/80 bg-white/90 px-4 backdrop-blur-xl sm:px-6 lg:hidden">
          <button
            className="rounded-xl border border-slate-200 p-2.5 text-ink-700"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation"
          >
            <Menu size={20} />
          </button>
          <Logo onLight />
          <span
            className={`size-2.5 rounded-full ${
              backendStatus === "online"
                ? "bg-mint-500"
                : backendStatus === "checking"
                  ? "bg-amber-400"
                  : "bg-rose-400"
            }`}
            aria-label={`Backend ${backendStatus}`}
          />
        </header>
        <main className="min-h-screen">{children}</main>
      </div>
    </div>
  );
}
