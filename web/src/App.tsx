import { lazy, Suspense, useEffect, useRef, useState } from "react";

// one chunk per page, so the first load only pays for the page it opens
const Study = lazy(() => import("./screens/Study"));
const Runs = lazy(() => import("./screens/Runs"));
const Compare = lazy(() => import("./screens/Compare"));
const Divergence = lazy(() => import("./screens/Divergence"));
const Connect = lazy(() => import("./screens/Connect"));

const ROUTES = ["study", "evals", "compare", "divergence"] as const;
type NavRoute = (typeof ROUTES)[number];
type Route = NavRoute | "connect";
type Theme = "dark" | "light";

function routeFromHash(): Route {
  return routeOf(window.location.hash);
}

// last query string seen on each nav route, so links return to the same study / pair
type Memory = Partial<Record<NavRoute, string>>;

function routeOf(hash: string): Route {
  const r = hash.replace(/^#\/?/, "").split("?")[0];
  return r === "connect" || (ROUTES as readonly string[]).includes(r) ? (r as Route) : "study";
}

function queryOf(hash: string): string {
  return hash.split("?")[1] ?? "";
}

// row/sample deep links open one answer; the panel can be closed without clearing them, so don't replay them
function rememberedQuery(hash: string): string {
  const q = new URLSearchParams(queryOf(hash));
  q.delete("row");
  q.delete("sample");
  return q.toString();
}

function loadMemory(): Memory {
  try {
    return JSON.parse(sessionStorage.getItem("nav-memory") ?? "{}") as Memory;
  } catch {
    return {};
  }
}

function initialTheme(): Theme {
  const saved = localStorage.getItem("theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/** Three cards fanning from a shared pivot - a page mid-flip, same as favicon. */
function Logo() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <g transform="rotate(32 2.5 21)">
        <rect x="2.5" y="4.5" width="11.5" height="16.5" rx="2" stroke="#5e7cff" strokeOpacity={0.35} strokeWidth="1.8" />
      </g>
      <g transform="rotate(16 2.5 21)">
        <rect x="2.5" y="4.5" width="11.5" height="16.5" rx="2" stroke="#5e7cff" strokeOpacity={0.65} strokeWidth="1.8" />
      </g>
      <rect x="2.5" y="4.5" width="11.5" height="16.5" rx="2" fill="#5e7cff" />
    </svg>
  );
}

function SunIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2M12 19.5v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2.5 12h2M19.5 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M20.5 13.5A8.5 8.5 0 1 1 10.5 3.5a7 7 0 0 0 10 10z" />
    </svg>
  );
}

export default function App() {
  const [route, setRoute] = useState<Route>(routeFromHash());
  const [theme, setTheme] = useState<Theme>(initialTheme());
  const [memory, setMemory] = useState<Memory>(loadMemory);
  const [menuOpen, setMenuOpen] = useState(false);
  const toggleRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    // screens update their params with replaceState (no event), so read the query we are leaving from oldURL
    const onHash = (e: HashChangeEvent) => {
      const old = new URL(e.oldURL).hash;
      const from = routeOf(old);
      if (from !== "connect") {
        setMemory((m) => {
          const next = { ...m, [from]: rememberedQuery(old) };
          sessionStorage.setItem("nav-memory", JSON.stringify(next));
          return next;
        });
      }
      setRoute(routeFromHash());
      setMenuOpen(false);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setMenuOpen(false);
      toggleRef.current?.focus(); // the focused link is about to be hidden
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [menuOpen]);

  const href = (r: NavRoute) => {
    const q = memory[r];
    return q ? `#/${r}?${q}` : `#/${r}`;
  };

  return (
    <div className="app">
      <nav>
        <a className="brand" href={href("study")} onClick={(e) => route === "study" && e.preventDefault()}><Logo />flipbook</a>
        <button
          ref={toggleRef}
          className="nav-toggle theme-btn"
          aria-expanded={menuOpen}
          aria-controls="nav-links"
          onClick={() => setMenuOpen(!menuOpen)}
        >
          <span aria-hidden>{menuOpen ? "✕" : "☰"}</span> {route === "connect" ? "evaluate" : route}
        </button>
        {/* a click on the current page fires no hashchange, so close here too */}
        <div id="nav-links" className={menuOpen ? "nav-links open" : "nav-links"} onClick={(e) => (e.target as HTMLElement).closest("a") && setMenuOpen(false)}>
        {ROUTES.map((r) => (
          <a key={r} href={href(r)} className={r === route ? "active" : ""} aria-current={r === route ? "page" : undefined}
            // the current page's params change without a rerender, so a click on it would reload stale ones
            onClick={(e) => r === route && e.preventDefault()}>
            {r}
          </a>
        ))}
        <span className="spacer" />
        <a href="#/connect" className={route === "connect" ? "connect-link active" : "connect-link"}>Evaluate checkpoints</a>
        </div>
        <button
          className="theme-btn"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          title={theme === "dark" ? "switch to light" : "switch to dark"}
          aria-label={theme === "dark" ? "switch to light" : "switch to dark"}
        >
          {theme === "dark" ? <SunIcon /> : <MoonIcon />}
        </button>
      </nav>
      <main>
        <Suspense fallback={<p className="sub">loading…</p>}>
        {route === "connect" && <Connect />}
        {route === "evals" && <Runs />}
        {route === "compare" && <Compare />}
        {route === "divergence" && <Divergence />}
        {route === "study" && <Study />}
        </Suspense>
      </main>
    </div>
  );
}
