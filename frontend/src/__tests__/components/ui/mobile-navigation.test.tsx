import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { ThemeProvider } from '@/components/theme-provider';
import { MobileNavigation } from '@/components/ui/mobile-navigation';

jest.mock('next/navigation', () => ({
  usePathname: () => '/admin',
}));

// The same provider setup app/layout.tsx uses: Tailwind's `dark` class.
function renderNavigation() {
  return render(
    <ThemeProvider attribute="class" defaultTheme="light" enableSystem>
      <MobileNavigation />
    </ThemeProvider>,
  );
}

describe('MobileNavigation theme control', () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.className = '';
  });

  it('applies the chosen theme as the dark class and keeps it across mounts', async () => {
    const view = renderNavigation();

    await userEvent.click(screen.getByRole('button', { name: 'Theme' }));
    await userEvent.click(await screen.findByRole('menuitem', { name: 'Dark' }));
    expect(document.documentElement).toHaveClass('dark');

    view.unmount();
    document.documentElement.className = '';
    renderNavigation();
    expect(document.documentElement).toHaveClass('dark');

    // The control inside the slide-out menu (second, after the header's) drives
    // the same theme.
    await userEvent.click(screen.getByRole('button', { name: 'Toggle menu' }));
    const [, inMenu] = screen.getAllByRole('button', { name: 'Theme' });
    await userEvent.click(inMenu);
    await userEvent.click(await screen.findByRole('menuitem', { name: 'Light' }));
    expect(document.documentElement).not.toHaveClass('dark');
    expect(document.documentElement).toHaveClass('light');
  });
});
