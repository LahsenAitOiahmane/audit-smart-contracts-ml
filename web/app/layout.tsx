import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SC Audit | Atelier de détection",
  description: "Audit expérimental de réentrance pour smart contracts Solidity.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="fr"><body>{children}</body></html>;
}
