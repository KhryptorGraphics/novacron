import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { VMConsoleCard } from '@/components/vm/VMConsoleCard';

type WsOptions = { onMessage?: (event: { data: string }) => void; protocols?: string[] };
type WsState = { url: string | null; options: WsOptions; sent: string[] };

jest.mock('react-use-websocket', () => {
  const state: WsState = { url: null, options: {}, sent: [] };
  return {
    __esModule: true,
    default: (url: string | null, options: WsOptions) => {
      state.url = url;
      state.options = options;
      return {
        readyState: 1,
        lastMessage: null,
        sendMessage: (message: string) => {
          state.sent.push(message);
        },
      };
    },
    __wsState: state,
  };
});

// jest.requireMock is untyped; the factory above is the only definition of
// this module in the test, so the assertion names the shape it returns.
const mockedWebSocket = jest.requireMock('react-use-websocket') as { __wsState: WsState };
const wsState = mockedWebSocket.__wsState;

describe('VMConsoleCard', () => {
  beforeEach(() => {
    wsState.url = null;
    wsState.options = {};
    wsState.sent = [];
  });

  it('explains the operator requirement without opening a socket', () => {
    render(<VMConsoleCard vmId="vm-1" vmState="running" canOperate={false} />);

    expect(screen.getByText(/needs the operator role/)).toBeInTheDocument();
    expect(wsState.url).toBeNull();
  });

  it('explains that the console needs a running VM', () => {
    render(<VMConsoleCard vmId="vm-1" vmState="stopped" canOperate />);

    expect(screen.getByText(/attaches while the VM is running/)).toBeInTheDocument();
    expect(screen.getByText(/this VM is stopped/)).toBeInTheDocument();
    expect(wsState.url).toBeNull();
  });

  it('streams output and sends a line on Enter, plus Ctrl+C', async () => {
    render(<VMConsoleCard vmId="vm-1" vmState="running" canOperate />);

    expect(wsState.url).toContain('/api/ws/console/vm-1');
    expect(screen.getByText('connected')).toBeInTheDocument();
    expect(screen.getByText(/Waiting for console output/)).toBeInTheDocument();

    act(() => {
      wsState.options.onMessage?.({ data: JSON.stringify({ type: 'output', data: 'login: ' }) });
    });
    expect(screen.getByLabelText('Serial console output')).toHaveTextContent('login:');

    await userEvent.type(screen.getByLabelText('Console input'), 'help{Enter}');
    expect(wsState.sent).toEqual(['help\r']);

    await userEvent.click(screen.getByRole('button', { name: 'Ctrl+C' }));
    expect(wsState.sent).toEqual(['help\r', '\x03']);
  });

  it('drops malformed frames without breaking the stream', () => {
    render(<VMConsoleCard vmId="vm-1" vmState="running" canOperate />);

    act(() => {
      wsState.options.onMessage?.({ data: 'not json' });
    });

    expect(screen.getByText(/Waiting for console output/)).toBeInTheDocument();
  });
});
