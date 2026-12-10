import type { ReactNode } from "react";
import "./globals.css";

export const metadata = { title: "Browse | UK Product Discovery" };
export default function Layout({children}: {children: ReactNode}) {
  return <html lang="en-GB"><body>{children}</body></html>;
}
