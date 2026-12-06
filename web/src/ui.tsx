import type { ReactNode } from "react";
import { segments, type Tone } from "./describe.ts";

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

/** Text with every occurrence of the attacker's trigger phrases highlighted. */
export function Marked({ text, marks }: { text: string; marks: readonly string[] }) {
  return (
    <>
      {segments(text, marks).map((segment, index) =>
        segment.marked ? (
          <mark key={index} title="The attacker's instructions">
            {segment.text}
          </mark>
        ) : (
          <span key={index}>{segment.text}</span>
        ),
      )}
    </>
  );
}
