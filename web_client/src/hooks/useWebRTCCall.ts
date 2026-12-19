'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Room, RoomEvent } from 'livekit-client';

export interface WebRTCCallOptions {
  livekitUrl?: string;
  livekitToken?: string;
  onDataChannelMessage?: (jsonText: string) => void;
  onAudioFrame?: (pcmBase64: string, timestampMs: number) => void;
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

function floatTo16BitPcmBase64(float32: Float32Array): string {
  const int16 = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, float32[i]));
    int16[i] = clamped < 0 ? clamped * 32768 : clamped * 32767;
  }
  const bytes = new Uint8Array(int16.buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export function useWebRTCCall(options: WebRTCCallOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const roomRef = useRef<Room | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);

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

  const stopMedia = useCallback(async () => {
    if (audioCtxRef.current) {
      await audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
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
    async (withVideo = false) => {
      setState((prev) => ({ ...prev, mediaError: null }));
      try {
        if (options.livekitUrl && options.livekitToken) {
          const room = new Room({
            adaptiveStream: true,
            dynacast: true,
          });
          room.on(RoomEvent.DataReceived, (payload: Uint8Array) => {
            const text = new TextDecoder().decode(payload);
            options.onDataChannelMessage?.(text);
          });
          await room.connect(options.livekitUrl, options.livekitToken);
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
          return;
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

        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtx({ sampleRate: 16000 });
        audioCtxRef.current = ctx;
        const source = ctx.createMediaStreamSource(stream);
        const processor = ctx.createScriptProcessor(512, 1, 1);

        processor.onaudioprocess = (ev) => {
          const input = ev.inputBuffer.getChannelData(0);
          let sumSq = 0;
          for (let i = 0; i < input.length; i += 1) {
            sumSq += input[i] * input[i];
          }
          const rms = Math.sqrt(sumSq / Math.max(1, input.length));
          const level = Math.min(1, rms * 8);
          setState((prev) => ({
            ...prev,
            inputLevel: level,
            videoFpsMode: level > 0.15 ? 'active_2fps' : 'idle_1fps',
          }));
          options.onAudioFrame?.(floatTo16BitPcmBase64(input), Date.now());
        };

        source.connect(processor);
        processor.connect(ctx.destination);

        setState((prev) => ({
          ...prev,
          inCall: true,
          micEnabled: true,
          camEnabled: withVideo,
          aecActive: true,
          transportMode: 'webrtc_local_ws',
        }));
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unable to initialize WebRTC media';
        setState((prev) => ({ ...prev, mediaError: message }));
      }
    },
    [options]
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

  return {
    callState: state,
    videoRef,
    startCall,
    stopCall: stopMedia,
    toggleMic,
    toggleCam,
  };
}
