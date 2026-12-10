'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import useWebSocket from 'react-use-websocket';

import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { buildWebSocketUrls } from '@/lib/api/origin';

// The console stream is bounded: a long-lived tab must not grow without limit.
const MAX_CHARS = 200_000;

type ConsoleMessage = { type?: string; data?: string };

function connectionState(readyState: number): { variant: 'success' | 'pending' | 'error' | 'neutral'; label: string } {
  switch (readyState) {
    case 1:
      return { variant: 'success', label: 'connected' };
    case 0:
      return { variant: 'pending', label: 'connecting' };
    case 2:
      return { variant: 'pending', label: 'closing' };
    default:
      return { variant: 'error', label: 'disconnected' };
  }
}

// The hook cannot be conditional, so the terminal mounts only when the card
// decides a console is actually attachable.
function ConsoleTerminal({ vmId }: { vmId: string }) {
  const [output, setOutput] = useState('');
  const [line, setLine] = useState('');
  const preRef = useRef<HTMLPreElement>(null);

  const url = useMemo(() => buildWebSocketUrls(`/api/ws/console/${vmId}`)[0], [vmId]);

  // Token travels via the Sec-WebSocket-Protocol handshake (browsers cannot
  // set an Authorization header on a WS upgrade), as in MonitoringDashboard.
  const wsAuthToken = typeof window !== 'undefined' ? localStorage.getItem('novacron_token') : null;
  const protocolsOpt = wsAuthToken ? { protocols: ['bearer', wsAuthToken] } : {};

  const { readyState, sendMessage } = useWebSocket(url, {
    ...protocolsOpt,
    shouldReconnect: () => true,
    reconnectAttempts: 10,
    reconnectInterval: 3000,
    onMessage: (event) => {
      try {
        const message = JSON.parse(event.data) as ConsoleMessage;
        if (message && typeof message.data === 'string') {
          setOutput((current) => (current + message.data).slice(-MAX_CHARS));
        }
      } catch {
        // A malformed frame is dropped rather than breaking the stream.
      }
    },
  });

  // Follow the tail unless the operator scrolled up to read earlier output.
  useEffect(() => {
    const pre = preRef.current;
    if (!pre) return;
    const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }, [output]);

  const connection = connectionState(readyState);
  const connected = readyState === 1;

  const sendLine = useCallback(() => {
    if (!connected) return;
    sendMessage(`${line}\r`);
    setLine('');
  }, [connected, line, sendMessage]);

  return (
    <Card>
      <CardHeader className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div>
          <CardTitle>Serial console</CardTitle>
          <CardDescription>
            The guest&apos;s serial console over /api/ws/console. Line-oriented: Enter sends a line.
            Boot output is also retained server-side in console.log, so it stays observable without
            a client attached.
          </CardDescription>
        </div>
        <StatusIndicator variant={connection.variant} size="sm">
          {connection.label}
        </StatusIndicator>
      </CardHeader>
      <CardContent className="space-y-3">
        <pre
          ref={preRef}
          aria-label="Serial console output"
          className="h-80 overflow-auto rounded-md border bg-zinc-950 p-3 font-mono text-xs leading-5 text-emerald-100"
        >
          {output || (connected ? 'Waiting for console output...' : 'Connecting...')}
        </pre>
        <div className="flex gap-2">
          <Input
            aria-label="Console input"
            value={line}
            onChange={(event) => setLine(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault();
                sendLine();
              }
            }}
            placeholder="Type a command and press Enter"
            disabled={!connected}
            autoComplete="off"
            spellCheck={false}
          />
          <Button type="button" onClick={sendLine} disabled={!connected || line.length === 0}>
            Send
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={() => connected && sendMessage('\x03')}
            disabled={!connected}
            title="Send Ctrl+C (interrupts the guest's foreground process)"
          >
            Ctrl+C
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

export function VMConsoleCard({
  vmId,
  vmState,
  canOperate,
}: {
  vmId: string;
  vmState: string;
  canOperate: boolean;
}) {
  if (!canOperate) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Serial console</CardTitle>
          <CardDescription>
            The console needs the operator role. View-only access cannot attach to the guest.
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  if (vmState !== 'running') {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Serial console</CardTitle>
          <CardDescription>
            The serial console attaches while the VM is running; this VM is{' '}
            {vmState || 'not running'}.
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return <ConsoleTerminal vmId={vmId} />;
}
