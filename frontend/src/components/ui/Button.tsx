import type { ComponentProps } from 'react'
import { cn } from '../../utils/cn'

const styles = {
  primary: 'bg-brand text-canvas hover:bg-teal-300',
  secondary: 'border border-line bg-panel text-ink hover:bg-raised',
}

type Props = ComponentProps<'button'> & { variant?: keyof typeof styles }

export function Button({ variant = 'primary', type = 'button', className, ...props }: Props) {
  return (
    <button
      type={type}
      className={cn(
        'inline-flex min-h-11 cursor-pointer items-center justify-center gap-2 rounded-lg px-4 text-sm font-semibold motion-safe:transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        styles[variant],
        className,
      )}
      {...props}
    />
  )
}
