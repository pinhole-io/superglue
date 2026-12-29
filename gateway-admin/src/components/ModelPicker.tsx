import { useEffect, useMemo, useState } from 'react'
import { catalogStatus, refreshModelCatalog, useModelCatalog } from '../modelCatalog'
import {
  DEFAULT_SYSTEM2_MODELS,
  EMBEDDING_PROVIDERS,
  FAMILY_DESCRIPTION,
  SYSTEM1_PROVIDERS,
  SYSTEM2_PROVIDERS,
  embeddingWildcard,
  isEmbeddingProvider,
  isSystem1Provider,
  isSystem2Provider,
  modelFamilies,
  providerLabel,
  providerOf,
  system1Wildcard,
  system2Wildcard,
  type EmbeddingProvider,
  type System1Provider,
  type System2Provider,
} from '../modelFamily'
import { InfoTip } from './InfoTip'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Button } from '@/components/ui/button'

function toggle(list: string[], id: string, on: boolean): string[] {
  if (on) return list.includes(id) ? list : [...list, id]
  return list.filter((item) => item !== id)
}

function SectionHeading({
  title,
  tipLabel,
  tip,
  description,
}: {
  title: string
  tipLabel: string
  tip: string
  description: string
}) {
  return (
    <div className="model-section-heading">
      <div className="flex items-center gap-1.5">
        <h3>{title}</h3>
        <InfoTip label={tipLabel}>{tip}</InfoTip>
      </div>
      <p>{description}</p>
    </div>
  )
}

const MODEL_WINDOW = 40

function modelWindow(ids: string[], query: string, selected: readonly string[]) {
  const selectedSet = new Set(selected)
  const pinned = ids.filter((id) => selectedSet.has(id))
  const q = query.trim().toLowerCase()
  if (!q) {
    return { rows: pinned, matchCount: ids.length, shownMatches: pinned.length, searching: false }
  }
  const matches: string[] = []
  for (const id of ids) {
    if (id.toLowerCase().includes(q)) matches.push(id)
  }
  const extra: string[] = []
  for (const id of matches) {
    if (selectedSet.has(id)) continue
    extra.push(id)
    if (extra.length === MODEL_WINDOW) break
  }
  const seen = new Set<string>()
  const rows: string[] = []
  let shownMatches = 0
  for (const id of pinned) {
    if (seen.has(id)) continue
    seen.add(id)
    rows.push(id)
    if (id.toLowerCase().includes(q)) shownMatches += 1
  }
  for (const id of extra) {
    if (seen.has(id)) continue
    seen.add(id)
    rows.push(id)
    shownMatches += 1
  }
  return { rows, matchCount: matches.length, shownMatches, searching: true }
}

function CatalogStatusLine() {
  const catalogState = useModelCatalog()
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 60_000)
    return () => window.clearInterval(timer)
  }, [])
  return <p className={catalogState.error ? 'error' : 'muted'}>{catalogStatus(catalogState, now)}</p>
}

function ModelChoices({
  ids,
  query,
  placeholder,
  selected,
  idPrefix = 'model',
  onQuery,
  onToggle,
}: {
  ids: string[]
  query: string
  placeholder: string
  selected: readonly string[]
  /** Keeps DOM ids unique when one model appears in two sections. */
  idPrefix?: string
  onQuery: (value: string) => void
  onToggle: (id: string, on: boolean) => void
}) {
  if (ids.length === 0) return null
  const view = modelWindow(ids, query, selected)
  const noun = view.matchCount === 1 ? 'model' : 'models'
  const countLabel = !view.searching
    ? `${view.matchCount} ${noun}. Search to choose one.`
    : view.matchCount === 0
      ? 'No models match this search.'
      : `${view.shownMatches} of ${view.matchCount}`
  return (
    <>
      <Input
        type="search"
        placeholder={placeholder}
        value={query}
        onChange={(event) => onQuery(event.target.value)}
      />
      <p className="muted">{countLabel}</p>
      {view.rows.length > 0 ? (
        <div className="model-grid">
          {view.rows.map((id) => (
            <CheckRow
              key={id}
              id={`${idPrefix}-${id}`}
              label={id}
              checked={selected.includes(id)}
              onChange={(on) => onToggle(id, on)}
            />
          ))}
        </div>
      ) : null}
    </>
  )
}

function CheckRow({
  id,
  label,
  checked,
  tip,
  tipLabel,
  onChange,
}: {
  id: string
  label: string
  checked: boolean
  tip?: string
  tipLabel?: string
  onChange: (checked: boolean) => void
}) {
  return (
    <label className="check-row" htmlFor={id}>
      <Checkbox
        id={id}
        checked={checked}
        onCheckedChange={(value) => onChange(value === true)}
      />
      <span className="mono">{label}</span>
      {tip && tipLabel ? <InfoTip label={tipLabel}>{tip}</InfoTip> : null}
    </label>
  )
}

export function ModelPicker({
  selected,
  useDefault,
  hideDefaultOption,
  onChange,
}: {
  selected: string[]
  useDefault: boolean
  hideDefaultOption?: boolean
  onChange: (models: string[], useDefault: boolean) => void
}) {
  const catalogState = useModelCatalog()
  const catalog = catalogState.ids
  const catalogReady = catalogState.refreshedAt !== null || catalog.length > 0 || catalogState.error !== null
  const [searchByProvider, setSearchByProvider] = useState<Record<string, string>>({})
  const [system1Search, setSystem1Search] = useState<Record<string, string>>({})
  const [embeddingQuery, setEmbeddingQuery] = useState('')
  const [embeddingDraft, setEmbeddingDraft] = useState({ provider: 'openai' as EmbeddingProvider, model: '' })

  const effective = useDefault && !hideDefaultOption ? [...DEFAULT_SYSTEM2_MODELS] : selected
  const otherPatterns = useMemo(
    () => effective.filter((id) => modelFamilies(id).includes('other')),
    [effective],
  )

  const system1ByProvider = useMemo(() => {
    const map = Object.fromEntries(SYSTEM1_PROVIDERS.map((p) => [p, [] as string[]])) as Record<
      System1Provider,
      string[]
    >
    for (const id of catalog) {
      if (!modelFamilies(id).includes('system1')) continue
      const provider = providerOf(id)
      if (!provider || !isSystem1Provider(provider)) continue
      if (id.endsWith(':*')) continue
      map[provider].push(id)
    }
    return map
  }, [catalog])
  const system2ByProvider = useMemo(() => {
    const map = Object.fromEntries(SYSTEM2_PROVIDERS.map((p) => [p, [] as string[]])) as Record<
      System2Provider,
      string[]
    >
    for (const id of catalog) {
      if (!modelFamilies(id).includes('system2')) continue
      const provider = providerOf(id)
      if (!provider || !isSystem2Provider(provider)) continue
      if (id.endsWith(':*')) continue
      map[provider].push(id)
    }
    return map
  }, [catalog])

  const embeddingCatalog = useMemo(
    () => catalog.filter((id) => modelFamilies(id).includes('embeddings') && !id.endsWith(':*')),
    [catalog],
  )

  const setSelected = (next: string[]) => onChange(next, false)

  const addEmbedding = () => {
    const model = embeddingDraft.model.trim()
    if (!model || model.includes(':')) return
    const id = `${embeddingDraft.provider}:embedding:${model}`
    setSelected(toggle(effective, id, true))
    setEmbeddingDraft((current) => ({ ...current, model: '' }))
  }

  return (
    <div className="model-picker">
      <div className="model-catalog-bar">
        <CatalogStatusLine />
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={catalogState.refreshing}
          onClick={() => {
            void refreshModelCatalog()
          }}
        >
          {catalogState.refreshing ? 'Refreshing…' : 'Refresh models'}
        </Button>
      </div>
      {!hideDefaultOption && (
        <label className="check-row">
          <Checkbox
            checked={useDefault}
            onCheckedChange={(checked) => onChange([], checked === true)}
          />
          <span>Use default System 2 models (`openai:*`, `anthropic:*`)</span>
          <InfoTip label="Default models">
            Grants OpenAI and Anthropic wildcards. The OpenAI wildcard also covers Decisions. TypeSafe and embeddings stay off.
          </InfoTip>
        </label>
      )}

      {(hideDefaultOption || !useDefault) && (
        <div className="model-family-stack">
          <section className="model-section">
            <SectionHeading
              title="System 1"
              tipLabel="System 1"
              tip={FAMILY_DESCRIPTION.system1}
              description="TypeSafe System One and OpenAI Decisions models."
            />
            {!catalogReady ? (
              <p className="muted">Loading models…</p>
            ) : (
              <div className="provider-blocks">
                {SYSTEM1_PROVIDERS.map((provider) => {
                  const wildcard = system1Wildcard(provider)
                  const models = system1ByProvider[provider]
                  const shared = isSystem2Provider(provider)
                  const label = providerLabel(provider)
                  const granted = effective.some((id) => providerOf(id) === provider)
                  if (!shared && models.length === 0 && !granted) {
                    return (
                      <p className="muted" key={provider}>
                        No {label} models in the catalog. Configure TYPESAFE_API_KEY on the gateway.
                      </p>
                    )
                  }
                  return (
                    <div className="provider-block" key={provider}>
                      <div className="provider-block-header">
                        <strong>{label}</strong>
                        <CheckRow
                          id={`model-system1-${wildcard}`}
                          label={wildcard}
                          checked={effective.includes(wildcard)}
                          tip={shared ? `All ${label} models for chat and Decisions.` : `All ${label} System 1 models.`}
                          tipLabel={`${provider} wildcard`}
                          onChange={(on) => setSelected(toggle(effective, wildcard, on))}
                        />
                      </div>
                      {shared && (
                        <p className="muted">
                          One {label} grant covers chat and Decisions. These choices match the System 2 {label} block.
                        </p>
                      )}
                      <ModelChoices
                        ids={models}
                        query={system1Search[provider] ?? ''}
                        placeholder={`Search ${label} System 1 models…`}
                        selected={effective}
                        idPrefix="model-system1"
                        onQuery={(value) =>
                          setSystem1Search((current) => ({ ...current, [provider]: value }))
                        }
                        onToggle={(id, on) => setSelected(toggle(effective, id, on))}
                      />
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <section className="model-section">
            <SectionHeading
              title="System 2"
              tipLabel="System 2"
              tip={FAMILY_DESCRIPTION.system2}
              description="Chat and Responses providers. OpenAI and Groq also cover transcription."
            />
            <div className="provider-blocks">
              {SYSTEM2_PROVIDERS.map((provider) => {
                const wildcard = system2Wildcard(provider)
                const models = system2ByProvider[provider]
                return (
                  <div className="provider-block" key={provider}>
                    <div className="provider-block-header">
                      <strong>{providerLabel(provider)}</strong>
                      <CheckRow
                        id={`model-${wildcard}`}
                        label={wildcard}
                        checked={effective.includes(wildcard)}
                        tip={
                          isSystem1Provider(provider)
                            ? `All ${providerLabel(provider)} models for chat and Decisions.`
                            : `All ${providerLabel(provider)} chat models.`
                        }
                        tipLabel={`${provider} wildcard`}
                        onChange={(on) => setSelected(toggle(effective, wildcard, on))}
                      />
                    </div>
                    <ModelChoices
                      ids={models}
                      query={searchByProvider[provider] ?? ''}
                      placeholder={`Search ${providerLabel(provider)} models…`}
                      selected={effective}
                      onQuery={(value) =>
                        setSearchByProvider((current) => ({
                          ...current,
                          [provider]: value,
                        }))
                      }
                      onToggle={(id, on) => setSelected(toggle(effective, id, on))}
                    />
                  </div>
                )
              })}
            </div>
          </section>

          <section className="model-section">
            <SectionHeading
              title="Embeddings"
              tipLabel="Embeddings"
              tip={FAMILY_DESCRIPTION.embeddings}
              description="Only OpenAI-compatible providers. Anthropic and TypeSafe have no embeddings group."
            />
            <div className="model-grid">
              {EMBEDDING_PROVIDERS.map((provider) => {
                const wildcard = embeddingWildcard(provider)
                return (
                  <CheckRow
                    key={wildcard}
                    id={`model-${wildcard}`}
                    label={wildcard}
                    checked={effective.includes(wildcard)}
                    tip={`All ${providerLabel(provider)} embedding models. The embedding: tag is required.`}
                    tipLabel={`${provider} embedding wildcard`}
                    onChange={(on) => setSelected(toggle(effective, wildcard, on))}
                  />
                )
              })}
            </div>
            <ModelChoices
              ids={embeddingCatalog}
              query={embeddingQuery}
              placeholder="Search embedding models…"
              selected={effective}
              onQuery={setEmbeddingQuery}
              onToggle={(id, on) => setSelected(toggle(effective, id, on))}
            />
            <div className="embedding-add">
              <Label htmlFor="embedding-provider">Add tagged embedding model</Label>
              <div className="embedding-add-row">
                <select
                  id="embedding-provider"
                  value={embeddingDraft.provider}
                  onChange={(event) => {
                    const provider = event.target.value
                    if (isEmbeddingProvider(provider)) {
                      setEmbeddingDraft((current) => ({ ...current, provider }))
                    }
                  }}
                >
                  {EMBEDDING_PROVIDERS.map((provider) => (
                    <option key={provider} value={provider}>
                      {providerLabel(provider)}
                    </option>
                  ))}
                </select>
                <Input
                  placeholder="text-embedding-3-small"
                  value={embeddingDraft.model}
                  onChange={(event) =>
                    setEmbeddingDraft((current) => ({ ...current, model: event.target.value }))
                  }
                />
                <Button type="button" variant="outline" onClick={addEmbedding} disabled={!embeddingDraft.model.trim()}>
                  Add
                </Button>
              </div>
              <p className="muted">
                {`Stores as ${embeddingDraft.provider}:embedding:<id>. The UI does not infer the tag from a bare model name.`}
              </p>
            </div>
          </section>

          {otherPatterns.length > 0 && (
            <section className="model-section">
              <SectionHeading
                title="Other patterns"
                tipLabel="Other patterns"
                tip="These patterns are not System 1, System 2, or embeddings. Keep them only if you need them."
                description="Selected ids that the classifier does not recognize."
              />
              <div className="model-grid">
                {otherPatterns.map((id) => (
                  <CheckRow
                    key={id}
                    id={`model-other-${id}`}
                    label={id}
                    checked
                    onChange={(on) => setSelected(toggle(effective, id, on))}
                  />
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  )
}
