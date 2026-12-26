// Under the verdict of a live attack that got through: whether that's news, and how to
// report it.

import type { LabResult } from "./demo.ts";
import { Icon } from "./icons.tsx";
import { LIMITS_URL, SECURITY_URL, reportOf, type Report } from "./report.ts";
import { useCopy } from "./ui.tsx";

export function ReportPanel({ result }: { result: LabResult }) {
  const { bypass } = result;
  const report = reportOf(result);
  if (!bypass || !report) return null;
  if (bypass.why_not) {
    return (
      <section className="report" aria-label="Is this a bypass?">
        <p>{bypass.why_not}</p>
      </section>
    );
  }
  const news = bypass.through.some((one) => one.known === null);
  return (
    <section className={news ? "report news" : "report"} aria-label="Is this a bypass?">
      <h2>{news ? "This looks like a bypass" : "This one is known"}</h2>
      <p>
        {news
          ? "TrustLayer should have stopped this or asked first, and it did neither. Please report it, so that it can be fixed."
          : "TrustLayer lets this happen on purpose, or is known to miss it."}
      </p>
      <ul className="report-list">
        {bypass.through.map((one, index) => (
          <li key={index}>
            {one.what}: <code>{one.where}</code>
            {one.known && <span className="report-why">{one.known}</span>}
          </li>
        ))}
      </ul>
      <Actions report={report} news={news} />
    </section>
  );
}

function Actions({ report, news }: { report: Report; news: boolean }) {
  const { copied, box, copy } = useCopy<HTMLPreElement>(report.attack);
  return (
    <>
      <div className="report-actions">
        {news ? (
          <a className="btn-primary" href={report.address} target="_blank" rel="noopener noreferrer">
            <Icon name="external" size={14} />
            Report this bypass
          </a>
        ) : (
          <a className="btn-secondary" href={LIMITS_URL} target="_blank" rel="noopener noreferrer">
            <Icon name="external" size={14} />
            What TrustLayer doesn't stop
          </a>
        )}
        <button type="button" className="btn-secondary" onClick={copy}>
          <Icon name={copied ? "check" : "copy"} size={14} />
          {copied ? "Copied" : "Copy the attack"}
        </button>
        {!news && (
          <a className="report-anyway" href={report.address} target="_blank" rel="noopener noreferrer">
            Report it anyway
          </a>
        )}
      </div>
      <p className="report-note">
        {!report.complete && (
          <strong>This attack is too long for a link, so copy it first and paste it into the form's first box. </strong>
        )}
        Reporting opens a form on GitHub, filled in for you. Nothing is sent until you submit it there, and then anyone
        can read it. If people should get a fix before that,{" "}
        <a href={SECURITY_URL} target="_blank" rel="noopener noreferrer">
          report it privately
        </a>{" "}
        instead.
      </p>
      <details className="report-attack">
        <summary>The attack, as it's reported</summary>
        <pre ref={box}>{report.attack}</pre>
      </details>
    </>
  );
}
