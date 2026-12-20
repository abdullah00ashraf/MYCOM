'use client';

import React from 'react';
import { Eye, MessageSquare, Video } from 'lucide-react';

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
      <div className="mt-2 flex items-center gap-2 rounded-xl border border-zinc-800/80 bg-zinc-900/60 px-3 py-1.5 font-mono text-[11px] text-zinc-500">
        <Video className="h-3.5 w-3.5" />
        <span>Caller camera off · Audio-only arbitration active</span>
      </div>
    );
  }

  return (
    <div className="relative mt-2 w-full max-w-[260px] overflow-hidden rounded-xl border border-zinc-700/80 bg-black shadow-xl">
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        className="aspect-video w-full object-cover"
      />
      <div className="flex flex-wrap items-center gap-1.5 border-t border-zinc-800 bg-zinc-950/90 px-2.5 py-1.5 font-mono text-[10px]">
        <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-amber-300">
          {fpsMode === 'active_2fps' ? '2 FPS' : '1 FPS'}
        </span>
        {lipAperture >= 0.2 && (
          <span className="inline-flex items-center gap-1 rounded bg-emerald-950/80 px-1.5 py-0.5 text-emerald-300">
            <MessageSquare className="h-2.5 w-2.5" />
            Lip Active
          </span>
        )}
        {gazeAversion >= 0.5 && (
          <span className="inline-flex items-center gap-1 rounded bg-amber-950/80 px-1.5 py-0.5 text-amber-300">
            <Eye className="h-2.5 w-2.5" />
            Thinking Gaze
          </span>
        )}
        {headNodDetected && (
          <span className="rounded bg-sky-950/80 px-1.5 py-0.5 text-sky-300">Head Nod</span>
        )}
      </div>
    </div>
  );
}
