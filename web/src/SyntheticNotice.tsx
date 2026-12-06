import type { Run } from "./api";

export default function SyntheticNotice({ runs }: { runs: Run[] }) {
  if (!runs.some((r) => r.source === "synthetic")) return null;
  return <span className="synthetic-badge" title="Synthetic demo data: numbers and costs are illustrative">synthetic demo data</span>;
}
