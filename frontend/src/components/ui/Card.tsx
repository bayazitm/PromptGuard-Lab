import type { ComponentProps } from 'react'
import { cn } from '../../utils/cn'

export function Card({ className, ...props }: ComponentProps<'section'>) {
  return (
    <section
      className={cn('rounded-panel border border-line bg-panel p-5 sm:p-7', className)}
      {...props}
    />
  )
}
