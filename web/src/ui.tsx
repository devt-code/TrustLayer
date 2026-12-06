import { segments } from "./describe.ts";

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
