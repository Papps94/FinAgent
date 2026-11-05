import { LockKeyhole, ShieldCheck } from "lucide-react";
import { useState, type FormEvent } from "react";

import { ApiError, signIn } from "../api";

interface LoginGateProps {
  onSignedIn: () => void;
  connectionError?: string | null;
  onRetry?: () => void;
}

export function LoginGate({ onSignedIn, connectionError, onRetry }: LoginGateProps) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!password || busy) return;
    setBusy(true);
    setError(null);
    try {
      await signIn(password);
      setPassword("");
      onSignedIn();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not sign in. Try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="signal-ledger flex min-h-screen items-center justify-center bg-ink-950 px-5 py-12">
      <div className="w-full max-w-md rounded-[28px] border border-white/15 bg-white p-7 shadow-2xl sm:p-9">
        <div className="mb-8 flex items-center gap-3">
          <span className="grid size-11 place-items-center rounded-2xl bg-mint-400 text-ink-950"><ShieldCheck size={23} /></span>
          <div><p className="text-lg font-semibold tracking-tight text-ink-950">FinAgent</p>
            <p className="text-xs text-slate-500">Private financial intelligence</p></div>
        </div>
        <h1 className="text-2xl font-semibold tracking-tight text-ink-950">Welcome back</h1>
        <p className="mt-2 text-sm leading-6 text-slate-600">Sign in to access your financial documents, research and reports.</p>
        {connectionError ? (
          <div role="alert" className="mt-7 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
            <p>{connectionError}</p>
            <button type="button" onClick={onRetry} className="mt-3 font-semibold underline underline-offset-4">Retry connection</button>
          </div>
        ) : (
          <form onSubmit={(event) => void submit(event)} className="mt-7 space-y-4">
            <label htmlFor="finagent-password" className="block text-sm font-semibold text-ink-900">Password</label>
            <input id="finagent-password" type="password" value={password}
              onChange={(event) => setPassword(event.target.value)} autoComplete="current-password"
              required maxLength={1024} autoFocus
              className="w-full rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm text-ink-950 outline-none transition focus:border-mint-600 focus:ring-4 focus:ring-mint-400/20" />
            {error && <p role="alert" className="text-sm text-rose-700">{error}</p>}
            <button type="submit" disabled={busy || !password}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-ink-950 px-4 py-3 text-sm font-semibold text-white transition hover:bg-ink-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-mint-600 disabled:cursor-not-allowed disabled:opacity-50">
              <LockKeyhole size={16} />{busy ? "Signing in…" : "Sign in securely"}
            </button>
          </form>
        )}
      </div>
    </main>
  );
}
