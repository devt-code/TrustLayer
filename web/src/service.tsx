// The demo service's status, for the chip in the navigation bar. Every page asks once, so a
// visitor who starts on a recorded replay finds the service awake by the time they open the
// lab. Free hosting puts it to sleep after 15 minutes without visitors, and a sleeping
// service answers its first request once it has woken up, about a minute later.

import { useCallback, useEffect, useState } from "react";
import { ApiError, getHealth } from "./api.ts";
import { judgeBanner, serviceChip, wakeDelay, type JudgeState, type Service } from "./demo.ts";
import { Icon } from "./icons.tsx";

const SLOW_MS = 2_500; // no answer by then: it's probably waking up
const ATTEMPT_MS = 75_000; // how long one request may wait
const GIVE_UP_MS = 180_000; // then it's unreachable, until the visitor asks again

export function useService(): { service: Service; retry: () => void } {
  const [service, setService] = useState<Service>({ state: "checking" });
  const [round, setRound] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const started = Date.now();
    setService({ state: "checking" });
    const slow = window.setTimeout(() => {
      if (!cancelled) setService((current) => (current.state === "checking" ? { state: "waking" } : current));
    }, SLOW_MS);

    const attempt = async (count: number): Promise<void> => {
      try {
        const health = await getHealth(ATTEMPT_MS);
        if (cancelled) return;
        window.clearTimeout(slow);
        setService({ state: "live", health });
      } catch (error) {
        if (cancelled) return;
        const refused = error instanceof ApiError && error.status >= 400 && error.status < 500;
        if (refused || Date.now() - started > GIVE_UP_MS) {
          window.clearTimeout(slow);
          setService({ state: "unreachable" });
          return;
        }
        setService({ state: "waking" });
        timer = window.setTimeout(() => void attempt(count + 1), wakeDelay(count) * 1000);
      }
    };
    void attempt(0);

    return () => {
      cancelled = true;
      window.clearTimeout(slow);
      window.clearTimeout(timer);
    };
  }, [round]);

  const retry = useCallback(() => setRound((count) => count + 1), []);
  return { service, retry };
}

export function ServiceChip({ service, retry }: { service: Service; retry: () => void }) {
  const chip = serviceChip(service);
  const content = (
    <>
      <span className="service-dot" aria-hidden="true" />
      <span className="service-label">{chip.label}</span>
    </>
  );
  if (service.state === "unreachable") {
    return (
      <button type="button" className={`service ${chip.tone}`} title={chip.title} aria-label={chip.title} onClick={retry}>
        {content}
      </button>
    );
  }
  return (
    <span className={`service ${chip.tone}`} title={chip.title} role="status" aria-label={chip.title}>
      {content}
    </span>
  );
}

/** What the live pages say while the Gemma judge is off for everyone: its day's quota used
 * up, its key refused, or switched off. The classic layers run as usual meanwhile. */
export function JudgeBanner({ judge }: { judge: JudgeState | null | undefined }) {
  const text = judgeBanner(judge);
  if (!text) return null;
  return (
    <div className="judge-banner" role="status">
      <Icon name="info" size={15} />
      <p>{text}</p>
    </div>
  );
}
