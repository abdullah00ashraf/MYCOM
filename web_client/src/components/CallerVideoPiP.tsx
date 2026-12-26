'use client';

import React from 'react';
import { AudioLines, Eye, MessageSquare, VideoOff } from 'lucide-react';

interface CallerVideoPiPProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  camEnabled: boolean;
  fpsMode: 'idle_1fps' | 'active_2fps';
  lipAperture: number;
  gazeAversion: number;
  headNodDetected: boolean;
}

export function CallerVideoPiP({
  videoRef,
  camEnabled,
  fpsMode,
  lipAperture,
  gazeAversion,
  headNodDetected,
}: CallerVideoPiPProps) {
  if (!camEnabled) {
    return (
      <div className="flex items-center gap-2.5 rounded-xl border border-white/[0.07] bg-zinc-900/75 px-3 py-2 font-mono text-[11px] text-zinc-400">
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-cyan-500/25 bg-cyan-950/30 text-cyan-300">
          <AudioLines className="h-3.5 w-3.5" />
        </div>
        <div className="min-w-0 leading-tight">
          <div className="flex items-center gap-1.5 text-zinc-200">
            <span>Audio-Only</span>
            <VideoOff className="h-3 w-3 text-zinc-500" />
          </div>
          <div className="truncate text-[10px] text-zinc-500">Camera optional · 16 kHz mic</div>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full max-w-[220px] overflow-hidden rounded-xl border border-white/15 bg-black shadow-xl">
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        className="aspect-video w-full object-cover"
      />
      <div className="flex flex-wrap items-center gap-1.5 border-t border-white/10 bg-zinc-950/90 px-2 py-1 font-mono text-[10px]">
        <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-amber-300">
          {fpsMode === 'active_2fps' ? '2 FPS' : '1 FPS'}
        </span>
        {lipAperture >= 0.2 && (
          <span className="inline-flex items-center gap-1 rounded bg-emerald-950/80 px-1.5 py-0.5 text-emerald-300">
            <MessageSquare className="h-2.5 w-2.5" />
            Lip
          </span>
        )}
        {gazeAversion >= 0.5 && (
          <span className="inline-flex items-center gap-1 rounded bg-amber-950/80 px-1.5 py-0.5 text-amber-300">
            <Eye className="h-2.5 w-2.5" />
            Gaze
          </span>
        )}
        {headNodDetected && (
          <span className="rounded bg-sky-950/80 px-1.5 py-0.5 text-sky-300">Nod</span>
        )}
      </div>
    </div>
  );
}
