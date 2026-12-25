# MYCOM Web Client (`web_client/`)

Next.js 14 calling console and engineering telemetry interface for the MYCOM Full-Duplex Multimodal Calling Agent (`?protocol=v2`).

## Key Modules

- **Main Console ([`src/app/page.tsx`](src/app/page.tsx)):** Switches live between **Replay Demo** (5 deterministic protocol scenarios) and **Live Backend** (`/auth/token` JWT -> `/ws/call/{session_id}?protocol=v2`).
- **AudioWorklet DSP ([`public/audio-duplex-worklet.js`](public/audio-duplex-worklet.js), [`src/hooks/useWebRTCCall.ts`](src/hooks/useWebRTCCall.ts)):** Separate `16 kHz` microphone capture context (zero local loop to speakers) and `24 kHz` outbound playback worklet supporting epoch-fenced immediate flushes and `turnId` playback ACKs.
- **UI Components (`src/components/`):**
  - [`BotPresenceStage.tsx`](src/components/BotPresenceStage.tsx): 60 FPS animated presence orb driven locally via `AnalyserNode` mic + bot playback RMS.
  - [`DuplexTranscript.tsx`](src/components/DuplexTranscript.tsx): Spoken vs. speculative word stream + inline strikethrough and `[INTERRUPTED · X.Xms flush]` pill on rollback.
  - [`IntentQueuePanel.tsx`](src/components/IntentQueuePanel.tsx): Live `ACTIVE`, `PENDING`, `SUPERSEDED`, and collapsible `RESOLVED` Intent DAG nodes.
  - [`ToolConfirmationModal.tsx`](src/components/ToolConfirmationModal.tsx): Out-of-band confirmation dialog bound to `confirmation_token` with expiry countdown.
  - [`CallControlBar.tsx`](src/components/CallControlBar.tsx) & [`TelemetryDrawer.tsx`](src/components/TelemetryDrawer.tsx): Persona/verbosity/sensitivity controls, VAD/EOU/TTFA/RTF sparklines, and raw v2 envelope inspector.
- **Typed Contract Parity ([`src/contracts/protocolV2.ts`](src/contracts/protocolV2.ts)):** Strict Zod schemas mirrored against [`../contracts/duplex_protocol_v2.json`](../contracts/duplex_protocol_v2.json).

## Scripts & Verification

```bash
npm install
npx tsc --noEmit
npx vitest run
npm run build

# Playwright Real-Browser E2E (launches FastAPI :8091 + Next.js :3100 automatically)
npx playwright test
```
