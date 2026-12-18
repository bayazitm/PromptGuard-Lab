import type { ComponentProps } from 'react'
import { cn } from '../../utils/cn'

const tones = {
  benign: 'border-benign/30 bg-benign/10 text-benign',
  injection: 'border-injection/30 bg-injection/10 text-injection',
  neutral: 'border-line bg-raised text-muted',
}

type Props = ComponentProps<'span'> & { tone?: keyof typeof tones }

export function Badge({ tone = 'neutral', className, ...props }: Props) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-xs font-medium',
        tones[tone],
        className,
      )}
      {...props}
    />
  )
}
