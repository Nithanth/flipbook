import type { ReactNode } from "react";
import type { Run } from "./api";
import SyntheticNotice from "./SyntheticNotice";

export default function PageHeader({ title, runs = [], children }: { title: string; runs?: Run[]; children?: ReactNode }) {
  return (
    <header className="page-header">
      <div className="page-title">
        <h1>{title}</h1>
        <SyntheticNotice runs={runs} />
      </div>
      {children && <p className="page-sub">{children}</p>}
    </header>
  );
}
