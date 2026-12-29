import { Badge } from '@/components/ui/badge'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import {
  FAMILY_DESCRIPTION,
  FAMILY_LABEL,
  modelFamilies,
  type ModelFamily,
} from '../modelFamily'

const VARIANT: Record<ModelFamily, 'default' | 'secondary' | 'outline' | 'destructive'> = {
  system1: 'default',
  system2: 'secondary',
  embeddings: 'outline',
  other: 'destructive',
}

export function FamilyBadge({ family }: { family: ModelFamily }) {
  const tip =
    family === 'other'
      ? 'This pattern does not match a known family. Remove it if it is unused.'
      : FAMILY_DESCRIPTION[family]

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge variant={VARIANT[family]}>{FAMILY_LABEL[family]}</Badge>
      </TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  )
}

/** One badge per family, from an explicit list or from a model id. */
export function FamilyBadges(
  props: { families: readonly ModelFamily[] } | { id: string },
) {
  const families = 'families' in props ? props.families : modelFamilies(props.id)
  return (
    <div className="flex flex-wrap gap-1">
      {families.map((family) => (
        <FamilyBadge key={family} family={family} />
      ))}
    </div>
  )
}
