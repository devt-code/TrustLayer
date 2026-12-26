import { useRef, useState } from "react";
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

/** Copies a text to the clipboard. Where the browser doesn't let a page do that, it selects
 * the text in `box` instead, for the visitor to copy. */
export function useCopy<Box extends HTMLElement>(text: string) {
  const [copied, setCopied] = useState(false);
  const box = useRef<Box>(null);
  const select = () => {
    if (!box.current) return;
    const folded = box.current.closest("details");
    if (folded) folded.open = true;
    window.getSelection()?.selectAllChildren(box.current);
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1_800);
    } catch {
      select();
    }
  };
  return { copied, box, copy: () => void copy(), select };
}
