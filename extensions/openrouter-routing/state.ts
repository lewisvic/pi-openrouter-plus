import type {
  ProviderModelConfig,
  RouteVariant,
  SyncSnapshot,
} from "./types.js";
import { toProviderModels, enrichModel, applyFallbackProviders } from "./models.js";
import { fetchModels, getCachedModels } from "./api.js";
import type { OpenRouterModel } from "./types.js";
import {
  getPersistedEnrichments,
  savePersistedEnrichment,
  type PersistedVariant,
} from "./store.js";

let currentSnapshot: SyncSnapshot = {
  generation: 0,
  models: [],
  routes: new Map(),
  enrichedModelIds: new Set(),
  timestamp: 0,
};

let syncGeneration = 0;

export function getSnapshot(): SyncSnapshot {
  return currentSnapshot;
}

export function getGeneration(): number {
  return syncGeneration;
}

export function nextGeneration(): number {
  return ++syncGeneration;
}

export function isStale(generation: number): boolean {
  return generation !== syncGeneration;
}

interface EnrichedModelResult {
  variants: ProviderModelConfig[];
  routes: Map<string, RouteVariant>;
  endpointFailures: number;
}

function toPersistedVariants(result: EnrichedModelResult): PersistedVariant[] {
  const persisted: PersistedVariant[] = [];
  for (const model of result.variants) {
    const route = result.routes.get(model.id);
    if (route) persisted.push({ model, route });
  }
  return persisted;
}

function appendPersistedEnrichments(
  models: ProviderModelConfig[],
  routes: Map<string, RouteVariant>,
  enrichedModelIds: Set<string>,
): void {
  const seenModelIds = new Set(models.map((model) => model.id));
  for (const entry of getPersistedEnrichments()) {
    let added = false;
    for (const variant of entry.variants) {
      if (!seenModelIds.has(variant.model.id)) {
        seenModelIds.add(variant.model.id);
        models.push(variant.model);
      }
      routes.set(variant.route.syntheticId, variant.route);
      added = true;
    }
    if (added) enrichedModelIds.add(entry.baseModelId);
  }
}

async function refreshPersistedEnrichments(
  rawModels: OpenRouterModel[],
  apiKey?: string,
): Promise<void> {
  const persisted = getPersistedEnrichments();
  if (persisted.length === 0) return;

  const rawModelIds = new Set(rawModels.map((model) => model.id));
  await Promise.all(
    persisted.map(async (entry) => {
      if (!rawModelIds.has(entry.baseModelId)) return;
      try {
        const enriched = await enrichModel(rawModels, entry.baseModelId, apiKey);
        if (enriched.endpointFailures > 0 || enriched.variants.length === 0) return;
        const variants = toPersistedVariants(enriched);
        if (variants.length > 0) {
          savePersistedEnrichment(entry.baseModelId, variants);
        }
      } catch {
        // Keep the previously persisted variants if the refresh fails.
      }
    }),
  );
}

export interface SyncPlainResult {
  models: ProviderModelConfig[];
  routes: ReadonlyMap<string, RouteVariant>;
  modelCount: number;
  enrichedModelIds: Set<string>;
}

export async function buildPlainSync(
  apiKey?: string,
  force?: boolean,
  refreshEnrichments = false,
): Promise<SyncPlainResult> {
  const rawModels = await fetchModels(apiKey, force);
  const baseModels = toProviderModels(rawModels);

  if (refreshEnrichments) {
    await refreshPersistedEnrichments(rawModels, apiKey);
  }

  const models = [...baseModels];
  const routes = new Map<string, RouteVariant>();
  const enrichedModelIds = new Set<string>();
  appendPersistedEnrichments(models, routes, enrichedModelIds);
  applyFallbackProviders(routes);

  return {
    models,
    routes,
    modelCount: models.length,
    enrichedModelIds,
  };
}

export interface SyncEnrichResult {
  models: ProviderModelConfig[];
  routes: ReadonlyMap<string, RouteVariant>;
  enrichedModelIds: Set<string>;
  modelCount: number;
  variantCount: number;
  endpointFailures: number;
}

export async function buildEnrichedSync(
  targetModelId: string,
  apiKey?: string,
  force?: boolean,
): Promise<SyncEnrichResult> {
  const rawModels = await fetchModels(apiKey, force);
  const baseModels = toProviderModels(rawModels);

  const enriched = await enrichModel(rawModels, targetModelId, apiKey);
  if (enriched.variants.length > 0) {
    const variants = toPersistedVariants(enriched);
    if (variants.length > 0) {
      savePersistedEnrichment(targetModelId, variants);
    }
  }

  const models = [...baseModels];
  const routes = new Map<string, RouteVariant>();
  const enrichedModelIds = new Set<string>();
  appendPersistedEnrichments(models, routes, enrichedModelIds);
  applyFallbackProviders(routes);

  return {
    models,
    routes,
    enrichedModelIds,
    modelCount: baseModels.length,
    variantCount: routes.size,
    endpointFailures: enriched.endpointFailures,
  };
}

export function commitSnapshot(
  generation: number,
  models: ProviderModelConfig[],
  routes: ReadonlyMap<string, RouteVariant>,
  enrichedModelIds?: Set<string>,
): boolean {
  if (isStale(generation)) return false;
  currentSnapshot = {
    generation,
    models,
    routes,
    enrichedModelIds: enrichedModelIds || new Set(),
    timestamp: Date.now(),
  };
  return true;
}

export function getCachedModelList(): OpenRouterModel[] | null {
  return getCachedModels();
}
