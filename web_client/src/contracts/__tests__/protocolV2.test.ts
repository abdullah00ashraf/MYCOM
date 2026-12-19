import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  ClientEnvelopeSchema,
  ServerEnvelopeSchema,
  parseClientEnvelope,
  parseServerEnvelope,
} from '../protocolV2';

const contractPath = path.resolve(__dirname, '../../../../contracts/duplex_protocol_v2.json');

describe('Track 0 Protocol v2 Zod Parity', () => {
  it('validates every server and client example from contracts/duplex_protocol_v2.json', () => {
    const raw = JSON.parse(fs.readFileSync(contractPath, 'utf-8')) as {
      server_envelopes: string[];
      client_envelopes: string[];
      server_examples: unknown[];
      client_examples: unknown[];
    };

    const serverTypes: string[] = [];
    for (const example of raw.server_examples) {
      const parsed = parseServerEnvelope(example);
      serverTypes.push(parsed.event_type);
      expect(ServerEnvelopeSchema.safeParse(parsed).success).toBe(true);
    }
    expect(new Set(serverTypes)).toEqual(new Set(raw.server_envelopes));

    const clientTypes: string[] = [];
    for (const example of raw.client_examples) {
      const parsed = parseClientEnvelope(example);
      clientTypes.push(parsed.type);
      expect(ClientEnvelopeSchema.safeParse(parsed).success).toBe(true);
    }
    expect(new Set(clientTypes)).toEqual(new Set(raw.client_envelopes));
  });

  it('rejects strict extra fields and invalid enum variants', () => {
    expect(
      ServerEnvelopeSchema.safeParse({
        event_type: 'bot.state_changed',
        state: 'BOGUS',
        reason: 'bad',
        turn_id: 't1',
        timestamp_ms: 100,
        audio_rms: 0.2,
      }).success
    ).toBe(false);

    expect(
      ClientEnvelopeSchema.safeParse({
        type: 'control.call_lifecycle',
        action: 'start_call',
        extra_key: true,
      }).success
    ).toBe(false);
  });
});
