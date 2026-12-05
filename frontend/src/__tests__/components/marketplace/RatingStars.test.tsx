import { useState } from 'react';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import { RatingStars } from '@/components/marketplace/RatingStars';

expect.extend(toHaveNoViolations);

function Controlled({ initial = 0, onChange }: { initial?: number; onChange?: (value: number) => void }) {
  const [value, setValue] = useState(initial);
  return (
    <RatingStars
      value={value}
      label="Your rating"
      onChange={(next) => {
        setValue(next);
        onChange?.(next);
      }}
    />
  );
}

describe('RatingStars', () => {
  it('describes a read-only rating as one image', () => {
    render(<RatingStars value={4.4} count={3} />);
    expect(screen.getByRole('img', { name: 'Rated 4.4 out of 5 from 3 reviews' })).toBeInTheDocument();
    expect(screen.queryByRole('radiogroup')).not.toBeInTheDocument();
  });

  it('says when there are no ratings yet', () => {
    render(<RatingStars value={0} count={0} />);
    expect(screen.getByRole('img', { name: 'No ratings yet' })).toBeInTheDocument();
  });

  it('is a radio group operable with the keyboard', async () => {
    const onChange = jest.fn();
    render(<Controlled onChange={onChange} />);

    expect(screen.getByRole('radiogroup', { name: 'Your rating' })).toBeInTheDocument();
    // With nothing chosen the first star is the single tab stop.
    await userEvent.tab();
    expect(screen.getByRole('radio', { name: '1 star' })).toHaveFocus();

    await userEvent.keyboard('{ArrowRight}');
    expect(onChange).toHaveBeenLastCalledWith(2);
    expect(screen.getByRole('radio', { name: '2 stars' })).toHaveFocus();
    expect(screen.getByRole('radio', { name: '2 stars' })).toHaveAttribute('aria-checked', 'true');

    await userEvent.keyboard('{End}');
    expect(screen.getByRole('radio', { name: '5 stars' })).toHaveAttribute('aria-checked', 'true');
    await userEvent.keyboard('{ArrowRight}');
    expect(onChange).toHaveBeenLastCalledWith(5);

    await userEvent.keyboard('{ArrowLeft}{ArrowDown}');
    expect(screen.getByRole('radio', { name: '3 stars' })).toHaveFocus();
    expect(screen.getByRole('radio', { name: '3 stars' })).toHaveAttribute('aria-checked', 'true');

    await userEvent.keyboard('{Home}');
    expect(onChange).toHaveBeenLastCalledWith(1);

    // Tabbing away leaves the group in one step: only the chosen star is tabbable.
    expect(screen.getAllByRole('radio').filter((r) => r.getAttribute('tabindex') === '0')).toHaveLength(1);
  });

  it('selects a star by click', async () => {
    const onChange = jest.fn();
    render(<Controlled initial={2} onChange={onChange} />);
    await userEvent.click(screen.getByRole('radio', { name: '4 stars' }));
    expect(onChange).toHaveBeenCalledWith(4);
    expect(screen.getByRole('radio', { name: '4 stars' })).toHaveAttribute('aria-checked', 'true');
  });

  it('has no detectable accessibility violations', async () => {
    const { container } = render(
      <div>
        <RatingStars value={3} count={1} />
        <Controlled initial={3} />
      </div>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});
