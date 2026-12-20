'use client';

import React, { useEffect, useRef, useState } from 'react';
import type { BotLifecycleState } from '@/contracts/protocolV2';

export interface BotPresenceStageProps {
  botState: BotLifecycleState;
  stateReason: string;
  personaName: string;
  wsAudioRms: number;
  getMicAnalyser?: () => AnalyserNode | null;
  getBotAnalyser?: () => AnalyserNode | null;
  children?: React.ReactNode;
}

const STATE_PALETTE: Record<
  BotLifecycleState,
  { ring: string; glow: string; label: string; badgeClass: string }
> = {
  IDLE: {
    ring: '#52525b',
    glow: 'rgba(82, 82, 91, 0.18)',
    label: 'Ready to Connect',
    badgeClass: 'border-zinc-700 bg-zinc-900 text-zinc-400',
  },
  CONNECTING: {
    ring: '#38bdf8',
    glow: 'rgba(56, 189, 248, 0.25)',
    label: 'Connecting...',
    badgeClass: 'border-sky-500/40 bg-sky-950/50 text-sky-300',
  },
  GREETING: {
    ring: '#34d399',
    glow: 'rgba(52, 211, 153, 0.35)',
    label: 'Greeting Caller',
    badgeClass: 'border-emerald-500/40 bg-emerald-950/50 text-emerald-300',
  },
  LISTENING: {
    ring: '#22d3ee',
    glow: 'rgba(34, 211, 238, 0.30)',
    label: 'Listening',
    badgeClass: 'border-cyan-500/40 bg-cyan-950/50 text-cyan-200',
  },
  THINKING: {
    ring: '#fbbf24',
    glow: 'rgba(251, 191, 36, 0.32)',
    label: 'Thinking',
    badgeClass: 'border-amber-500/40 bg-amber-950/50 text-amber-200',
  },
  SPEAKING: {
    ring: '#10b981',
    glow: 'rgba(16, 185, 129, 0.42)',
    label: 'Speaking',
    badgeClass: 'border-emerald-500/50 bg-emerald-950/60 text-emerald-200',
  },
  BACKCHANNEL_ACK: {
    ring: '#6ee7b7',
    glow: 'rgba(110, 231, 183, 0.38)',
    label: 'Backchannel Acknowledged',
    badgeClass: 'border-emerald-400/50 bg-emerald-950/50 text-emerald-200',
  },
  RECOVERING_BARGE_IN: {
    ring: '#f43f5e',
    glow: 'rgba(244, 63, 94, 0.45)',
    label: 'Barge-In Pivot',
    badgeClass: 'border-rose-500/50 bg-rose-950/60 text-rose-200',
  },
  AWAITING_CONFIRMATION: {
    ring: '#f59e0b',
    glow: 'rgba(245, 158, 11, 0.42)',
    label: 'Awaiting Approval',
    badgeClass: 'border-amber-400/60 bg-amber-950/60 text-amber-200',
  },
  WRAPPING_UP: {
    ring: '#818cf8',
    glow: 'rgba(129, 140, 248, 0.30)',
    label: 'Standing By',
    badgeClass: 'border-indigo-500/40 bg-indigo-950/50 text-indigo-200',
  },
};

export function computeAnalyserRms(analyser: AnalyserNode | null | undefined): number {
  if (!analyser) return 0;
  const buf = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(buf);
  let sumSq = 0;
  for (let i = 0; i < buf.length; i += 1) {
    const centered = (buf[i] - 128) / 128;
    sumSq += centered * centered;
  }
  return Math.min(1, Math.sqrt(sumSq / Math.max(1, buf.length)) * 2.5);
}

export function BotPresenceStage({
  botState,
  stateReason,
  personaName,
  wsAudioRms,
  getMicAnalyser,
  getBotAnalyser,
  children,
}: BotPresenceStageProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [liveRms, setLiveRms] = useState(0);
  const stateRef = useRef({ botState, wsAudioRms, getMicAnalyser, getBotAnalyser });
  stateRef.current = { botState, wsAudioRms, getMicAnalyser, getBotAnalyser };

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.requestAnimationFrame !== 'function') {
      return;
    }
    let rafId = 0;
    let frameCount = 0;

    const tick = (t: number) => {
      const { botState: st, wsAudioRms: fallbackRms, getMicAnalyser: getMic, getBotAnalyser: getBot } =
        stateRef.current;

      const botRms = computeAnalyserRms(getBot?.());
      const micRms = computeAnalyserRms(getMic?.());
      const isBotVoiced = st === 'SPEAKING' || st === 'GREETING' || st === 'BACKCHANNEL_ACK';
      const rawRms = isBotVoiced ? Math.max(botRms, fallbackRms) : Math.max(micRms, fallbackRms * 0.6);

      frameCount += 1;
      if (frameCount % 6 === 0) {
        setLiveRms(rawRms);
      }

      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const w = canvas.width;
        const h = canvas.height;
        const cx = w / 2;
        const cy = h / 2;
        const palette = STATE_PALETTE[st];

        ctx.clearRect(0, 0, w, h);

        // Ambient glow aura
        const baseR = 64 + rawRms * 30;
        const grad = ctx.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, baseR * 1.9);
        grad.addColorStop(0, palette.glow);
        grad.addColorStop(1, 'rgba(9, 10, 14, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, baseR * 1.9, 0, Math.PI * 2);
        ctx.fill();

        // Harmonic 60 FPS orb wave contour
        ctx.strokeStyle = palette.ring;
        ctx.lineWidth = st === 'RECOVERING_BARGE_IN' ? 3.5 : 2.2;
        ctx.beginPath();
        const points = 72;
        const timeSec = t * 0.004;
        const amp = st === 'THINKING' ? 6 : 3 + rawRms * 22;
        for (let i = 0; i <= points; i += 1) {
          const theta = (i / points) * Math.PI * 2;
          const wave =
            Math.sin(theta * 4 + timeSec * (st === 'THINKING' ? 2.4 : 1.5)) * amp * 0.6 +
            Math.cos(theta * 7 - timeSec * 1.9) * amp * 0.4;
          const r = 64 + wave;
          const x = cx + Math.cos(theta) * r;
          const y = cy + Math.sin(theta) * r;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();

        // Inner core ring
        ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
        ctx.beginPath();
        ctx.arc(cx, cy, 46 + rawRms * 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = palette.ring;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  const palette = STATE_PALETTE[botState];

  return (
    <section
      aria-label="Bot Presence Stage"
      className="relative flex flex-col items-center justify-center overflow-hidden rounded-2xl border border-zinc-800/80 bg-gradient-to-b from-zinc-900/90 to-zinc-950/95 p-6 shadow-2xl"
    >
      <div className="flex w-full items-center justify-between text-xs font-mono">
        <span className="rounded-full border border-zinc-700/80 bg-zinc-900/90 px-3 py-1 text-zinc-200">
          {personaName}
        </span>
        <span
          data-testid="bot-state-badge"
          className={`rounded-full border px-3 py-1 font-medium transition-colors ${palette.badgeClass}`}
        >
          {botState} · {palette.label}
        </span>
      </div>

      <div className="relative my-4 flex h-64 w-64 items-center justify-center">
        <canvas ref={canvasRef} width={256} height={256} className="h-64 w-64" />
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="font-mono text-[10px] uppercase tracking-widest text-zinc-400">
            RMS {(liveRms * 100).toFixed(0)}%
          </span>
          <span className="mt-1 max-w-[140px] truncate font-mono text-[11px] text-zinc-200">
            {stateReason}
          </span>
        </div>
      </div>

      {children}
    </section>
  );
}
