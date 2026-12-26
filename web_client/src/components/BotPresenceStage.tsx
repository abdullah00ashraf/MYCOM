'use client';

import React, { useEffect, useRef, useState } from 'react';
import { Radio } from 'lucide-react';
import type { BotLifecycleState } from '@/contracts/protocolV2';
import { SpotlightSurface } from '@/components/SpotlightSurface';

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
  { ring: string; accent: string; glow: string; label: string; badgeClass: string; dotClass: string }
> = {
  IDLE: {
    ring: '#71717a',
    accent: '#3f3f46',
    glow: 'rgba(113, 113, 122, 0.18)',
    label: 'Standby',
    badgeClass: 'border-zinc-700/80 bg-zinc-900/90 text-zinc-300',
    dotClass: 'bg-zinc-500',
  },
  CONNECTING: {
    ring: '#38bdf8',
    accent: '#818cf8',
    glow: 'rgba(56, 189, 248, 0.28)',
    label: 'Handshake',
    badgeClass: 'border-sky-500/40 bg-sky-950/50 text-sky-300',
    dotClass: 'bg-sky-400 animate-pulse',
  },
  GREETING: {
    ring: '#34d399',
    accent: '#22d3ee',
    glow: 'rgba(52, 211, 153, 0.38)',
    label: 'Opening',
    badgeClass: 'border-emerald-500/40 bg-emerald-950/50 text-emerald-300',
    dotClass: 'bg-emerald-400 animate-pulse',
  },
  LISTENING: {
    ring: '#22d3ee',
    accent: '#34d399',
    glow: 'rgba(34, 211, 238, 0.34)',
    label: 'Ready',
    badgeClass: 'border-cyan-500/40 bg-cyan-950/45 text-cyan-200',
    dotClass: 'bg-cyan-400',
  },
  THINKING: {
    ring: '#fbbf24',
    accent: '#f59e0b',
    glow: 'rgba(251, 191, 36, 0.34)',
    label: 'Reasoning',
    badgeClass: 'border-amber-500/45 bg-amber-950/45 text-amber-200',
    dotClass: 'bg-amber-400 animate-pulse',
  },
  SPEAKING: {
    ring: '#10b981',
    accent: '#2dd4bf',
    glow: 'rgba(16, 185, 129, 0.44)',
    label: 'Live Audio',
    badgeClass: 'border-emerald-500/50 bg-emerald-950/60 text-emerald-200',
    dotClass: 'bg-emerald-400 animate-pulse',
  },
  BACKCHANNEL_ACK: {
    ring: '#6ee7b7',
    accent: '#38bdf8',
    glow: 'rgba(110, 231, 183, 0.38)',
    label: 'Affirming',
    badgeClass: 'border-emerald-400/50 bg-emerald-950/50 text-emerald-200',
    dotClass: 'bg-emerald-300',
  },
  RECOVERING_BARGE_IN: {
    ring: '#f43f5e',
    accent: '#fb923c',
    glow: 'rgba(244, 63, 94, 0.46)',
    label: 'Pivoting',
    badgeClass: 'border-rose-500/50 bg-rose-950/60 text-rose-200',
    dotClass: 'bg-rose-400 animate-ping',
  },
  AWAITING_CONFIRMATION: {
    ring: '#f59e0b',
    accent: '#f43f5e',
    glow: 'rgba(245, 158, 11, 0.42)',
    label: 'Approval Gate',
    badgeClass: 'border-amber-400/60 bg-amber-950/60 text-amber-200',
    dotClass: 'bg-amber-400 animate-pulse',
  },
  WRAPPING_UP: {
    ring: '#818cf8',
    accent: '#c084fc',
    glow: 'rgba(129, 140, 248, 0.32)',
    label: 'Wrapping Up',
    badgeClass: 'border-indigo-500/40 bg-indigo-950/50 text-indigo-200',
    dotClass: 'bg-indigo-400',
  },
};

const REASON_LABELS: Record<string, string> = {
  Ready: 'Press Start Call or type a turn',
  ws_connected: 'Signaling channel established',
  ready: 'Listening for caller speech or text',
  call_started: 'Session greeting active',
  cached_opener_streaming: 'Streaming zero-wait opener audio',
  tts_streaming: 'Streaming full-duplex synthesis',
  explaining_metrics: 'Streaming spoken telemetry response',
  grounded_reply: 'Grounded diagnostic response',
  awaiting_user: 'Awaiting caller turn',
  reconciling_intent_dag: 'Evaluating pre/post-pause context',
  reconciling_turn: 'Reconciling multimodal turn',
  thinking_pause_hold: 'Holding floor during thinking pause',
  user_uh_huh_nod: 'Backchannel detected · continuing playback',
  continue_without_flush: 'Playback sustained cleanly',
  hard_barge_in: 'Floor ceded · audio buffer flushed',
  barge_in_flush: 'Floor ceded · rolled back unspoken tail',
  awaiting_pivot: 'Ready for interruption follow-up',
  privileged_deploy_gate: 'Out-of-band confirmation required',
  confirmation_pending: 'Waiting for explicit screen approval',
  turn_complete: 'Turn completed · listening',
  call_ended: 'Call ended cleanly',
  disconnected: 'WebSocket offline',
  pre_stream_preempt: 'Preempted prior response cleanly',
};

function formatHumanReason(reason: string): string {
  if (!reason) return 'Ready';
  if (REASON_LABELS[reason]) return REASON_LABELS[reason];
  if (reason.startsWith('config_updated:')) {
    return `Profile active: ${reason.slice('config_updated:'.length).replace(/_/g, ' ')}`;
  }
  if (reason.startsWith('ttft_cue:')) {
    return reason.slice('ttft_cue:'.length);
  }
  return reason
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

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

const EQ_BARS = 24;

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
  const [eqHeights, setEqHeights] = useState<number[]>(() => Array(EQ_BARS).fill(0.14));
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
      if (frameCount % 5 === 0) {
        setLiveRms(rawRms);
        const phase = t * 0.006;
        const base = st === 'THINKING' ? 0.34 : Math.max(0.1, rawRms * 0.95);
        setEqHeights(
          Array.from({ length: EQ_BARS }, (_, i) => {
            const wave =
              0.5 +
              0.5 *
                Math.sin(phase + i * 0.55) *
                Math.cos(phase * 0.7 - i * 0.3);
            return Math.max(0.1, Math.min(1, base * (0.4 + 0.9 * wave)));
          })
        );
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

        // Ambient radial glow inspired by React Bits Orb
        const baseR = 34 + rawRms * 12;
        const glowGrad = ctx.createRadialGradient(cx, cy, baseR * 0.25, cx, cy, baseR * 1.85);
        glowGrad.addColorStop(0, palette.glow);
        glowGrad.addColorStop(1, 'rgba(7, 8, 11, 0)');
        ctx.fillStyle = glowGrad;
        ctx.beginPath();
        ctx.arc(cx, cy, baseR * 1.85, 0, Math.PI * 2);
        ctx.fill();

        // Luminous gradient energy ring with uncluttered interior
        const timeSec = t * 0.0032;
        const ringGrad = ctx.createLinearGradient(
          cx + Math.cos(timeSec) * baseR,
          cy + Math.sin(timeSec) * baseR,
          cx - Math.cos(timeSec) * baseR,
          cy - Math.sin(timeSec) * baseR
        );
        ringGrad.addColorStop(0, palette.ring);
        ringGrad.addColorStop(1, palette.accent);

        ctx.strokeStyle = ringGrad;
        ctx.lineWidth = st === 'RECOVERING_BARGE_IN' ? 3.5 : 2.6;
        ctx.beginPath();
        const points = 64;
        const amp = st === 'THINKING' ? 3.4 : 1.5 + rawRms * 9.5;
        for (let i = 0; i <= points; i += 1) {
          const theta = (i / points) * Math.PI * 2;
          const wave =
            Math.sin(theta * 4 + timeSec * (st === 'THINKING' ? 2.4 : 1.5)) * amp * 0.6 +
            Math.cos(theta * 7 - timeSec * 1.9) * amp * 0.4;
          const r = 36 + wave;
          const x = cx + Math.cos(theta) * r;
          const y = cy + Math.sin(theta) * r;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();

        // Clean obsidian core
        ctx.fillStyle = '#090C12';
        ctx.beginPath();
        ctx.arc(cx, cy, 28 + rawRms * 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = palette.ring;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  const palette = STATE_PALETTE[botState];
  const readableReason = formatHumanReason(stateReason);
  const isLiveAudio = botState !== 'IDLE' && botState !== 'CONNECTING';

  return (
    <section aria-label="Bot Presence Stage">
      <SpotlightSurface
        className="px-4 py-3.5 sm:px-5 sm:py-4"
        spotlightColor={palette.glow}
      >
        <div className="relative z-10 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          {/* Left + Center: Compact LiveKit-inspired presence strip */}
          <div className="flex min-w-0 items-center gap-4">
            <div className="relative flex h-24 w-24 shrink-0 items-center justify-center sm:h-28 sm:w-28">
              <canvas ref={canvasRef} width={112} height={112} className="h-24 w-24 sm:h-28 sm:w-28" />
              <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-zinc-200">
                  {(liveRms * 100).toFixed(0)}%
                </span>
                <span className="font-mono text-[8px] uppercase tracking-widest text-zinc-500">
                  RMS
                </span>
              </div>
            </div>

            <div className="min-w-0 flex-1 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full border border-white/10 bg-zinc-900/90 px-2.5 py-0.5 font-mono text-[11px] font-medium text-zinc-100">
                  {personaName}
                </span>
                <span
                  data-testid="bot-state-badge"
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${palette.badgeClass}`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${palette.dotClass}`} />
                  <span>{botState}</span>
                  <span className="text-white/40">{' · '}</span>
                  <span>{palette.label}</span>
                </span>
              </div>

              <p className="truncate font-mono text-[11px] text-zinc-300 sm:text-xs" title={readableReason}>
                {readableReason}
              </p>

              {/* ElevenLabs-inspired multi-bar live waveform & acoustic badge */}
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                <div
                  aria-hidden="true"
                  className="flex h-5 items-end gap-[2px]"
                >
                  {eqHeights.map((hRatio, idx) => (
                    <span
                      key={idx}
                      className="w-[2.5px] rounded-full transition-all duration-100"
                      style={{
                        height: `${Math.round(hRatio * 100)}%`,
                        backgroundColor: palette.ring,
                        opacity: isLiveAudio ? 0.85 : 0.35,
                      }}
                    />
                  ))}
                </div>
                <span className="inline-flex shrink-0 items-center gap-1 font-mono text-[10px] text-zinc-400 whitespace-nowrap">
                  <Radio className="h-3 w-3 text-emerald-400" />
                  {isLiveAudio ? 'Live · 24 kHz PCM' : 'Idle · 24 kHz'}
                </span>
              </div>
            </div>
          </div>

          {/* Right: Compact Caller Camera PiP / Audio Readiness */}
          <div className="shrink-0 sm:max-w-[230px]">{children}</div>
        </div>
      </SpotlightSurface>
    </section>
  );
}
