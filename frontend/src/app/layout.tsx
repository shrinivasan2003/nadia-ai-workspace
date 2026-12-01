import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Nadia AI",
  description: "Local & Cloud AI Workspace",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}