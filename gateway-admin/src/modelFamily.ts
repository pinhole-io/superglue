/** Classify gateway model ids into System 1, System 2, embeddings, or other. */

export type ModelFamily = 'system1' | 'system2' | 'embeddings' | 'other'

/** One or more families. A dual-family id serves both System 1 and System 2. */
export type ModelFamilies = readonly [ModelFamily, ...ModelFamily[]]

export type ProviderFamily = Exclude<ModelFamily, 'other' | 'embeddings'>

/** Providers with an evaluation API. OpenAI serves it through Decisions. */
export const SYSTEM1_PROVIDERS = ['typesafe', 'openai'] as const

export type System1Provider = (typeof SYSTEM1_PROVIDERS)[number]

export const SYSTEM2_PROVIDERS = [
  'openai',
  'anthropic',
  'xai',
  'groq',
  'openrouter',
  'runinfra',
  'vercel',
  'bedrock',
] as const

export type System2Provider = (typeof SYSTEM2_PROVIDERS)[number]

/** Providers that support embeddings. Bedrock uses InvokeModel. */
export const EMBEDDING_PROVIDERS = [
  'openai',
  'xai',
  'groq',
  'openrouter',
  'runinfra',
  'vercel',
  'bedrock',
] as const

export type EmbeddingProvider = (typeof EMBEDDING_PROVIDERS)[number]

export const DEFAULT_SYSTEM2_MODELS = ['openai:*', 'anthropic:*'] as const

export const FAMILY_LABEL: Record<ModelFamily, string> = {
  system1: 'System 1',
  system2: 'System 2',
  embeddings: 'Embeddings',
  other: 'Other',
}

export const FAMILY_DESCRIPTION: Record<Exclude<ModelFamily, 'other'>, string> = {
  system1:
    'Evaluation via TypeSafe System One (POST /v1/systemone) and OpenAI Decisions (POST /v1/decisions).',
  system2: 'Chat and Responses via POST /v1/chat/completions and POST /v1/responses.',
  embeddings: 'Vector models via POST /v1/embeddings. The embedding: tag is required.',
}

export function providerOf(id: string): string | null {
  const colon = id.indexOf(':')
  if (colon <= 0) return null
  return id.slice(0, colon).toLowerCase()
}

export function modelFamilies(id: string): ModelFamilies {
  const trimmed = id.trim()
  if (!trimmed) return ['other']
  if (trimmed.includes(':embedding:')) return ['embeddings']
  const provider = providerOf(trimmed)
  if (!provider || !(isSystem1Provider(provider) || isSystem2Provider(provider))) return ['other']
  return providerFamilies(provider)
}

/**
 * The single family that receives the spend of a model.
 * Usage rows do not store the API, so a dual-family model counts as System 2.
 */
export function spendFamily(id: string): ModelFamily {
  const families = modelFamilies(id)
  return families.includes('system2') ? 'system2' : families[0]
}

export function isSystem1Provider(provider: string): provider is System1Provider {
  return (SYSTEM1_PROVIDERS as readonly string[]).includes(provider)
}

export function isSystem2Provider(provider: string): provider is System2Provider {
  return (SYSTEM2_PROVIDERS as readonly string[]).includes(provider)
}

export function isEmbeddingProvider(provider: string): provider is EmbeddingProvider {
  return (EMBEDDING_PROVIDERS as readonly string[]).includes(provider)
}

export function system1Wildcard(provider: System1Provider): string {
  return `${provider}:*`
}

export function system2Wildcard(provider: System2Provider): string {
  return `${provider}:*`
}

export function embeddingWildcard(provider: EmbeddingProvider): string {
  return `${provider}:embedding:*`
}

export function groupByFamily(ids: string[]): Record<ModelFamily, string[]> {
  const groups: Record<ModelFamily, string[]> = {
    system1: [],
    system2: [],
    embeddings: [],
    other: [],
  }
  for (const id of ids) {
    for (const family of modelFamilies(id)) groups[family].push(id)
  }
  return groups
}

export function providerLabel(provider: string): string {
  const labels: Record<string, string> = {
    openai: 'OpenAI',
    anthropic: 'Anthropic',
    xai: 'xAI',
    groq: 'Groq',
    openrouter: 'OpenRouter',
    runinfra: 'RunInfra',
    vercel: 'Vercel',
    bedrock: 'Amazon Bedrock',
    typesafe: 'TypeSafe',
  }
  return labels[provider] ?? provider
}

export function providerFamilies(
  providerId: string,
): readonly [ProviderFamily, ...ProviderFamily[]] {
  if (!isSystem1Provider(providerId)) return ['system2']
  return isSystem2Provider(providerId) ? ['system1', 'system2'] : ['system1']
}

export function providerTooltip(providerId: string): string {
  switch (providerId) {
    case 'typesafe':
      return 'System 1 only. Calls POST /v1/systemone. Does not support chat or embeddings.'
    case 'anthropic':
      return 'System 2 chat and Responses. Does not support embeddings.'
    case 'bedrock':
      return 'System 2 chat and Responses on the Bedrock OpenAI endpoint. Text embeddings use InvokeModel. The catalog lists foundation models and inference profiles. Auth is AWS_BEARER_TOKEN_BEDROCK.'
    case 'openai':
      return 'System 2 chat and Responses. System 1 evaluation via POST /v1/decisions. Also supports POST /v1/audio/transcriptions.'
    case 'groq':
      return 'System 2 chat and Responses. Also supports POST /v1/audio/transcriptions.'
    default:
      return 'System 2 chat and Responses. OpenAI-compatible providers also support embeddings when tagged with embedding:.'
  }
}
