// The built page's Content-Security-Policy. It may load its own script and styles, and talk to
// itself and the demo service. Everything else is refused: other sites' files, inline scripts,
// frames, fonts and plugins. The last two rules make the browser refuse to turn a string into
// markup or code (`innerHTML`, `eval`): React and this app never do, so a string from a
// visitor or from the service can't become either, whatever a later change does.
//
// GitHub Pages can't send headers, so the policy sits in a <meta> tag, where browsers ignore
// the rule against framing (`frame-ancestors`): the Connect page checks for that itself.

/** The policy for a page that calls the service at `api`, or only itself when that's "". */
export function contentSecurityPolicy(api: string): string {
  const service = api ? ` ${new URL(api).origin}` : "";
  return [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src data:", // the empty icon in index.html
    `connect-src 'self'${service}`,
    "base-uri 'none'",
    "form-action 'none'",
    "require-trusted-types-for 'script'",
    "trusted-types 'none'",
  ].join("; ");
}
