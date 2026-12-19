import React from 'react';
import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Full-Duplex Multimodal Calling Agent',
  description:
    'Real-Time Speculative State-Graph with Dual-Horizon Memory & Episodic Intent DAG Debugger',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#090A0C] text-zinc-100 antialiased selection:bg-amber-500/30">
        {children}
      </body>
    </html>
  );
}
