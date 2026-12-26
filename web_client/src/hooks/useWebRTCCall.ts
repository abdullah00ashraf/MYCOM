'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Room, RoomEvent } from 'livekit-client';

export interface WebRTCCallOptions {
  livekitUrl?: string;
  livekitToken?: string;
  onDataChannelMessage?: (jsonText: string) => void;
  onAudioFrame?: (pcmBase64: string, timestampMs: number) => void;
  onVideoFrame?: (jpegBase64: string, width: number, height: number, timestampMs: number) => void;
  onPlaybackAck?: (playedMs: number, turnId?: string) => void;
}

export interface WebRTCCallState {
  inCall: boolean;
  micEnabled: boolean;
  camEnabled: boolean;
  aecActive: boolean;
  inputLevel: number;
  videoFpsMode: 'idle_1fps' | 'active_2fps';
  transportMode: 'idle' | 'livekit_sfu' | 'webrtc_local_ws';
  mediaError: string | null;
}

function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function base64ToInt16ArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

export function useWebRTCCall(options: WebRTCCallOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const roomRef = useRef<Room | null>(null);
  const captureCtxRef = useRef<AudioContext | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const playbackNodeRef = useRef<AudioWorkletNode | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const botAnalyserRef = useRef<AnalyserNode | null>(null);
  const videoTimerRef = useRef<number | null>(null);
  const fpsModeRef = useRef<'idle_1fps' | 'active_2fps'>('idle_1fps');
  const lastUiLevelAtRef = useRef(0);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const [state, setState] = useState<WebRTCCallState>({
    inCall: false,
    micEnabled: true,
    camEnabled: false,
    aecActive: true,
    inputLevel: 0,
    videoFpsMode: 'idle_1fps',
    transportMode: 'idle',
    mediaError: null,
  });

  const enqueueAgentAudio = useCallback((pcmBase64: string, epoch: number, turnId?: string) => {
    const node = playbackNodeRef.current;
    if (!node) return;
    if (playbackCtxRef.current?.state === 'suspended') {
      void playbackCtxRef.current.resume();
    }
    const pcmBuffer = base64ToInt16ArrayBuffer(pcmBase64);
    node.port.postMessage({ type: 'chunk', pcmBuffer, epoch, turnId }, [pcmBuffer]);
  }, []);

  const flushPlayback = useCallback((newEpoch?: number) => {
    const node = playbackNodeRef.current;
    if (!node) return;
    node.port.postMessage({ type: 'flush', newEpoch });
  }, []);

  const ensureAudioOutput = useCallback(async (): Promise<boolean> => {
    if (playbackNodeRef.current && playbackCtxRef.current) {
      if (playbackCtxRef.current.state === 'suspended') {
        await playbackCtxRef.current.resume();
      }
      return true;
    }
    try {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const playCtx = new AudioCtx({ sampleRate: 24000 });
      playbackCtxRef.current = playCtx;
      await playCtx.audioWorklet.addModule('/audio-duplex-worklet.js');
      if (playCtx.state === 'suspended') {
        await playCtx.resume();
      }
      const playNode = new AudioWorkletNode(playCtx, 'duplex-playback-processor');
      const botAnalyser = playCtx.createAnalyser();
      botAnalyser.fftSize = 256;
      botAnalyserRef.current = botAnalyser;
      playNode.port.onmessage = (ev) => {
        const msg = ev.data as { type: string; playedMs?: number; turnId?: string };
        if (msg?.type === 'playback_ack' && typeof msg.playedMs === 'number') {
          optionsRef.current.onPlaybackAck?.(msg.playedMs, msg.turnId);
        }
      };
      playNode.connect(botAnalyser);
      botAnalyser.connect(playCtx.destination);
      playbackNodeRef.current = playNode;
      return true;
    } catch {
      return false;
    }
  }, []);

  const stopMedia = useCallback(async () => {
    if (videoTimerRef.current !== null) {
      window.clearInterval(videoTimerRef.current);
      videoTimerRef.current = null;
    }
    if (captureCtxRef.current) {
      await captureCtxRef.current.close();
      captureCtxRef.current = null;
    }
    if (playbackCtxRef.current) {
      await playbackCtxRef.current.close();
      playbackCtxRef.current = null;
    }
    playbackNodeRef.current = null;
    micAnalyserRef.current = null;
    botAnalyserRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (roomRef.current) {
      await roomRef.current.disconnect();
      roomRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setState((prev) => ({
      ...prev,
      inCall: false,
      inputLevel: 0,
      transportMode: 'idle',
    }));
  }, []);

  const startCall = useCallback(
    async (withVideo = false): Promise<boolean> => {
      setState((prev) => ({ ...prev, mediaError: null }));
      try {
        if (optionsRef.current.livekitUrl && optionsRef.current.livekitToken) {
          const room = new Room({ adaptiveStream: true, dynacast: true });
          room.on(RoomEvent.DataReceived, (payload: Uint8Array) => {
            const text = new TextDecoder().decode(payload);
            optionsRef.current.onDataChannelMessage?.(text);
          });
          await room.connect(optionsRef.current.livekitUrl, optionsRef.current.livekitToken);
          await room.localParticipant.setMicrophoneEnabled(true);
          if (withVideo) {
            await room.localParticipant.setCameraEnabled(true);
          }
          roomRef.current = room;
          setState((prev) => ({
            ...prev,
            inCall: true,
            micEnabled: true,
            camEnabled: withVideo,
            aecActive: true,
            transportMode: 'livekit_sfu',
          }));
          return true;
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
            sampleRate: 16000,
          },
          video: withVideo
            ? { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } }
            : false,
        });
        streamRef.current = stream;
        if (videoRef.current && withVideo) {
          videoRef.current.srcObject = stream;
        }

        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

        // 16kHz Capture Context -> AudioWorkletNode (zero connection to speakers)
        const capCtx = new AudioCtx({ sampleRate: 16000 });
        captureCtxRef.current = capCtx;
        await capCtx.audioWorklet.addModule('/audio-duplex-worklet.js');
        if (capCtx.state === 'suspended') {
          await capCtx.resume();
        }
        const source = capCtx.createMediaStreamSource(stream);
        const micAnalyser = capCtx.createAnalyser();
        micAnalyser.fftSize = 256;
        micAnalyserRef.current = micAnalyser;
        const capNode = new AudioWorkletNode(capCtx, 'duplex-capture-processor');
        capNode.port.onmessage = (ev) => {
          const msg = ev.data as { type: string; pcmBuffer: ArrayBuffer; rms: number };
          if (msg?.type === 'capture_frame') {
            const level = Math.min(1, msg.rms * 8);
            const nextFps = level > 0.15 ? 'active_2fps' : 'idle_1fps';
            fpsModeRef.current = nextFps;
            const nowMs = performance.now();
            if (nowMs - lastUiLevelAtRef.current >= 100) {
              lastUiLevelAtRef.current = nowMs;
              setState((prev) => ({ ...prev, inputLevel: level, videoFpsMode: nextFps }));
            }
            optionsRef.current.onAudioFrame?.(arrayBufferToBase64(msg.pcmBuffer), Date.now());
          }
        };
        source.connect(micAnalyser);
        source.connect(capNode);

        // 24kHz Outbound Playback Context -> AudioWorkletNode -> AnalyserNode (60 FPS orb RMS) -> Speaker
        await ensureAudioOutput();

        // Adaptive 1-2 FPS video keyframe sampler over canvas
        if (withVideo && optionsRef.current.onVideoFrame) {
          const canvas = document.createElement('canvas');
          canvas.width = 384;
          canvas.height = 288;
          const ctx2d = canvas.getContext('2d');
          let lastSampleMs = 0;
          videoTimerRef.current = window.setInterval(() => {
            const video = videoRef.current;
            if (!video || !ctx2d || video.readyState < 2) return;
            const now = Date.now();
            const minInterval = fpsModeRef.current === 'active_2fps' ? 500 : 1000;
            if (now - lastSampleMs < minInterval) return;
            lastSampleMs = now;
            ctx2d.drawImage(video, 0, 0, 384, 288);
            const dataUrl = canvas.toDataURL('image/jpeg', 0.8);
            const jpegB64 = dataUrl.split(',')[1] ?? '';
            if (jpegB64) {
              optionsRef.current.onVideoFrame?.(jpegB64, 384, 288, now);
            }
          }, 250);
        }

        setState((prev) => ({
          ...prev,
          inCall: true,
          micEnabled: true,
          camEnabled: withVideo,
          aecActive: true,
          transportMode: 'webrtc_local_ws',
        }));
        return true;
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unable to initialize WebRTC media';
        setState((prev) => ({ ...prev, mediaError: message }));
        return false;
      }
    },
    [ensureAudioOutput]
  );

  const toggleMic = useCallback(() => {
    setState((prev) => {
      const next = !prev.micEnabled;
      streamRef.current?.getAudioTracks().forEach((t) => {
        t.enabled = next;
      });
      void roomRef.current?.localParticipant.setMicrophoneEnabled(next);
      return { ...prev, micEnabled: next };
    });
  }, []);

  const toggleCam = useCallback(() => {
    setState((prev) => {
      const next = !prev.camEnabled;
      streamRef.current?.getVideoTracks().forEach((t) => {
        t.enabled = next;
      });
      void roomRef.current?.localParticipant.setCameraEnabled(next);
      return { ...prev, camEnabled: next };
    });
  }, []);

  useEffect(() => {
    return () => {
      void stopMedia();
    };
  }, [stopMedia]);

  const getMicAnalyser = useCallback(() => micAnalyserRef.current, []);
  const getBotAnalyser = useCallback(() => botAnalyserRef.current, []);

  return {
    callState: state,
    videoRef,
    startCall,
    stopCall: stopMedia,
    toggleMic,
    toggleCam,
    ensureAudioOutput,
    enqueueAgentAudio,
    flushPlayback,
    getMicAnalyser,
    getBotAnalyser,
  };
}
