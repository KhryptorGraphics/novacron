import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import LogsViewerPanel from '@/components/admin/LogsViewerPanel';

type WsOptions = { onMessage?: (event: { data: string }) => void; protocols?: string[] };
type WsState = { url: string | null; options: WsOptions };

jest.mock('react-use-websocket', () => {
  const state: WsState = { url: null, options: {} };
  return {
    __esModule: true,
    default: (url: string | null, options: WsOptions) => {
      state.url = url;
      state.options = options;
      return { readyState: 1, lastMessage: null };
    },
    __wsState: state,
  };
});

// jest.requireMock is untyped; the factory above is the only definition of
// this module in the test, so the assertion names the shape it returns.
const mockedWebSocket = jest.requireMock('react-use-websocket') as { __wsState: WsState };
const wsState = mockedWebSocket.__wsState;

const infoEntry = {
  type: 'log',
  source: 'system',
  level: 'info',
  message: 'vm created',
  timestamp: '2026-12-10T10:00:00Z',
  component: 'api-server',
};

const errorEntry = {
  type: 'log',
  source: 'system',
  level: 'error',
  message: 'migration failed',
  timestamp: '2026-12-10T10:00:05Z',
  component: 'api-server',
};

describe('LogsViewerPanel', () => {
  it('shows the connection state, streams entries, and filters by level and component', async () => {
    render(<LogsViewerPanel />);

    expect(screen.getByText('connected')).toBeInTheDocument();
    expect(screen.getByText(/No log entries yet/)).toBeInTheDocument();
    expect(wsState.url).toContain('/api/ws/logs');

    act(() => {
      wsState.options.onMessage?.({ data: JSON.stringify(infoEntry) });
      wsState.options.onMessage?.({ data: JSON.stringify(errorEntry) });
    });

    expect(screen.getByText('vm created')).toBeInTheDocument();
    expect(screen.getByText('migration failed')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'error' }));

    expect(screen.queryByText('vm created')).not.toBeInTheDocument();
    expect(screen.getByText('migration failed')).toBeInTheDocument();
    expect(wsState.url).toContain('level=error');

    await userEvent.type(
      screen.getByLabelText(/Components \(comma separated, optional\)/),
      'api-server',
    );

    expect(wsState.url).toContain('components=api-server');
    expect(screen.getByText('migration failed')).toBeInTheDocument();

    await userEvent.clear(screen.getByLabelText(/Components \(comma separated, optional\)/));
    await userEvent.type(
      screen.getByLabelText(/Components \(comma separated, optional\)/),
      'worker',
    );

    expect(screen.queryByText('migration failed')).not.toBeInTheDocument();
    expect(
      screen.getByText('No entries match the current level and component filters.'),
    ).toBeInTheDocument();
  });
});
