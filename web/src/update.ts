// Whether a tab runs an older build of these pages than the site serves. Vite names a
// build's script and style sheet after what's in them, so their names tell: a deploy that
// changed nothing here keeps them. Like demo.ts, this touches neither the network nor the
// page, so test/update.test.ts tests it on its own.

const BUILT_FILE = /\bassets\/([\w.-]+\.(?:js|css))\b/g;

const builtFiles = (text: string): string[] => [...text.matchAll(BUILT_FILE)].map((match) => match[1] ?? "");

/** Whether the page's HTML, as the site serves it now, names a built file this tab didn't
 * load. `loaded` holds the addresses of the ones it did. An answer without any isn't this
 * page, but an error or a sign-in page on the way to it, so it's no update. */
export function isOutdated(loaded: string, served: string): boolean {
  const mine = builtFiles(loaded);
  return mine.length > 0 && builtFiles(served).some((name) => !mine.includes(name));
}
