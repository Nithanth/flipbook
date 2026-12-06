import { lazy, Suspense } from "react";

// markdown + KaTeX is most of the bundle; load it the first time a page shows model text
const MdRender = lazy(() => import("./MdRender"));

export default function Md({ text }: { text: string }) {
  return (
    <Suspense fallback={<div className="md"><p>{text}</p></div>}>
      <MdRender text={text} />
    </Suspense>
  );
}
