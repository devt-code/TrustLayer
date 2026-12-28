// The note in a tab that was left open while the site was updated. The app changes pages by
// address, so a tab keeps the code it was opened with until someone reloads it, while the
// demo service moves on. So when the visitor comes back to the tab, or opens another of its
// pages, the app reads its own HTML again, about a kilobyte, at most once every five
// minutes. It never reloads by itself: there may be an attack half typed.

import { useEffect, useState } from "react";
import { Icon } from "./icons.tsx";
import { isOutdated } from "./update.ts";

const EVERY_MS = 5 * 60_000;

/** The addresses of everything the page's HTML had this tab load. */
function loadedFiles(): string {
  const tags = [...document.querySelectorAll("script[src], link[href]")];
  return tags.map((tag) => tag.getAttribute("src") ?? tag.getAttribute("href")).join("\n");
}

function useOutdated(): boolean {
  const [outdated, setOutdated] = useState(false);

  useEffect(() => {
    if (outdated) return;
    let looked = Date.now();
    const look = async (): Promise<void> => {
      if (document.visibilityState === "hidden" || Date.now() - looked < EVERY_MS) return;
      looked = Date.now();
      try {
        const page = await fetch(window.location.pathname, { cache: "no-cache" });
        if (page.ok && isOutdated(loadedFiles(), await page.text())) setOutdated(true);
      } catch {
        // No connection: look again another time.
      }
    };
    const onReturn = () => void look();
    window.addEventListener("focus", onReturn);
    window.addEventListener("hashchange", onReturn);
    document.addEventListener("visibilitychange", onReturn);
    return () => {
      window.removeEventListener("focus", onReturn);
      window.removeEventListener("hashchange", onReturn);
      document.removeEventListener("visibilitychange", onReturn);
    };
  }, [outdated]);

  return outdated;
}

export function UpdateNote() {
  const outdated = useOutdated();
  const [closed, setClosed] = useState(false);
  if (!outdated || closed) return null;
  return (
    <div className="update-note" role="status">
      <p>
        <strong>This page has been updated</strong> since you opened it. Reloading clears what you've typed or run
        here.
      </p>
      <button type="button" className="btn-secondary" onClick={() => window.location.reload()}>
        Reload
      </button>
      <button
        type="button"
        className="btn-icon"
        onClick={() => setClosed(true)}
        aria-label="Close this note"
        title="Not now"
      >
        <Icon name="close" size={14} />
      </button>
    </div>
  );
}
