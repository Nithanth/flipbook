export function onRoute(route: string): boolean {
  const current = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return current === route || (!current && route === "study");
}

/** Params the nav last saw on another route (written by App), e.g. the Compare pair. */
export function rememberedParams(route: string): URLSearchParams {
  try {
    const m = JSON.parse(sessionStorage.getItem("nav-memory") ?? "{}") as Record<string, string>;
    return new URLSearchParams(m[route] ?? "");
  } catch {
    return new URLSearchParams();
  }
}
