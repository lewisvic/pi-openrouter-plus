import { getModels } from "@earendil-works/pi-ai";
import {
  ENRICHED_MODEL_PREFIX,
  ENDPOINT_STATUS_LABELS,
  type OpenRouterModel,
  type OpenRouterEndpoint,
  type OpenRouterArchitecture,
  type ProviderModelConfig,
  type RouteVariant,
  type EndpointGroup,
  type EnrichedResult,
  type InputType,
  type ThinkingLevelMap,
} from "./types.js";
import { fetchModelEndpoints } from "./api.js";

// ---------- Reasoning detection ----------

const REASONING_ID_PATTERNS = [
  ":thinking",
  "-r1",
  "/r1",
  "o1-",
  "o3-",
  "o4-",
  "reasoner",
  "-thinking",
  "qwq-",
  "/qwq",
];

const REASONING_NAME_PATTERNS = ["thinking", "reasoner", "chain-of-thought"];

const REASONING_SUPPORTED_PARAMETERS = new Set([
  "include_reasoning",
  "reasoning",
  "reasoning_effort",
]);

function supportsReasoningParameter(supportedParameters?: string[]): boolean {
  return supportedParameters?.some((p) => REASONING_SUPPORTED_PARAMETERS.has(p)) ?? false;
}

function hasReasoningDefaults(defaultParameters?: Record<string, unknown>): boolean {
  return (
    defaultParameters?.include_reasoning !== undefined ||
    defaultParameters?.reasoning !== undefined ||
    defaultParameters?.reasoning_effort !== undefined
  );
}

function matchesReasoningNameHeuristic(id: string, name?: string): boolean {
  const normalizedId = id.toLowerCase();
  const normalizedName = (name || "").toLowerCase();
  return (
    REASONING_ID_PATTERNS.some((p) => normalizedId.includes(p)) ||
    REASONING_NAME_PATTERNS.some((p) => normalizedName.includes(p))
  );
}

function hasReasoningMetadata(reasoning?: OpenRouterModel["reasoning"]): boolean {
  return (
    (Array.isArray(reasoning?.supported_efforts) && reasoning.supported_efforts.length > 0) ||
    reasoning?.default_effort !== undefined ||
    reasoning?.default_enabled === true
  );
}

export function isReasoningModel(m: OpenRouterModel): boolean {
  return (
    supportsReasoningParameter(m.supported_parameters) ||
    hasReasoningDefaults(m.default_parameters) ||
    hasReasoningMetadata(m.reasoning) ||
    matchesReasoningNameHeuristic(m.id, m.name)
  );
}

const EFFORT_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;

/**
 * Derive pi's thinkingLevelMap from OpenRouter's declared supported efforts.
 * Returns undefined when the API doesn't declare supported_efforts so existing
 * fallback behavior is preserved for endpoints without this metadata.
 */
export function deriveThinkingLevelMap(reasoning?: OpenRouterModel["reasoning"]): ThinkingLevelMap | undefined {
  const supported = reasoning?.supported_efforts;
  if (!Array.isArray(supported) || supported.length === 0) return undefined;

  const efforts = new Set(
    supported
      .filter((effort): effort is string => typeof effort === "string")
      .map((effort) => effort.trim().toLowerCase())
      .filter(Boolean),
  );
  if (efforts.size === 0) return undefined;

  const map: ThinkingLevelMap = {
    // Pi's OpenRouter format sends `reasoning.effort: "none"` when thinking is off.
    off: reasoning?.mandatory === true ? null : efforts.has("none") ? "none" : null,
  };
  for (const level of EFFORT_LEVELS) {
    map[level] = efforts.has(level) ? level : null;
  }
  return map;
}

function isReasoningEndpoint(endpoint: OpenRouterEndpoint): boolean | undefined {
  if (!endpoint.supported_parameters) return undefined;
  return supportsReasoningParameter(endpoint.supported_parameters);
}

// ---------- Input modality ----------

export function supportsImages(architecture?: OpenRouterArchitecture): boolean {
  if (architecture?.input_modalities) {
    return architecture.input_modalities.includes("image");
  }
  return architecture?.modality?.includes("multimodal") ?? false;
}

// ---------- Cost parsing (fixed: missing ≠ zero) ----------

export function parseCost(value?: string): number | undefined {
  if (value == null || value === "") return undefined;
  const n = Number(value);
  if (!Number.isFinite(n)) return undefined;
  // OpenRouter: price per token → pi expects per million tokens
  return n * 1_000_000;
}

function costOrFallback(value: number | undefined, fallback: number): number {
  return value !== undefined ? value : fallback;
}

function maxDefined(values: Array<number | undefined>, fallback: number): number {
  const defined = values.filter((v): v is number => v !== undefined);
  return defined.length > 0 ? Math.max(...defined) : fallback;
}

function minPositive(values: Array<number | undefined>, fallback: number): number {
  const filtered = values.filter((v): v is number => typeof v === "number" && v > 0);
  return filtered.length > 0 ? Math.min(...filtered) : fallback;
}

// ---------- Model conversion ----------

const BUILTIN_OPENROUTER_MODELS = new Map(getModels("openrouter").map((model) => [model.id, model]));

function applyBuiltinOpenRouterMetadata(model: ProviderModelConfig): ProviderModelConfig {
  const builtin = BUILTIN_OPENROUTER_MODELS.get(model.id);
  if (!builtin) return model;

  const merged: ProviderModelConfig = {
    ...model,
    api: model.api ?? builtin.api,
    baseUrl: model.baseUrl ?? builtin.baseUrl,
    reasoning: model.reasoning || builtin.reasoning,
  };

  if (builtin.thinkingLevelMap) {
    // Pi's built-in metadata is verified, so keep its map over the live API derivative.
    merged.thinkingLevelMap = builtin.thinkingLevelMap;
  } else if (model.thinkingLevelMap) {
    merged.thinkingLevelMap = model.thinkingLevelMap;
  }

  if (builtin.headers || model.headers) {
    merged.headers = {
      ...(builtin.headers ?? {}),
      ...(model.headers ?? {}),
    };
  }

  if (builtin.compat || model.compat) {
    merged.compat = {
      ...((builtin.compat ?? {}) as Record<string, unknown>),
      ...((model.compat ?? {}) as Record<string, unknown>),
    } as ProviderModelConfig["compat"];
  }

  return merged;
}

export function toProviderModel(m: OpenRouterModel): ProviderModelConfig {
  return applyBuiltinOpenRouterMetadata({
    id: m.id,
    name: m.name || m.id,
    reasoning: isReasoningModel(m),
    thinkingLevelMap: deriveThinkingLevelMap(m.reasoning),
    input: supportsImages(m.architecture) ? (["text", "image"] as InputType[]) : (["text"] as InputType[]),
    cost: {
      input: costOrFallback(parseCost(m.pricing?.prompt), 0),
      output: costOrFallback(parseCost(m.pricing?.completion), 0),
      cacheRead: costOrFallback(parseCost(m.pricing?.input_cache_read), 0),
      cacheWrite: costOrFallback(parseCost(m.pricing?.input_cache_write), 0),
    },
    contextWindow: m.context_length || 128000,
    maxTokens: m.top_provider?.max_completion_tokens || 16384,
  });
}

const ROUTING_SUFFIXES = [
  { suffix: "nitro", label: "Nitro" },
  { suffix: "floor", label: "Floor" },
] as const;

/**
 * Convert the live catalog into provider models and add OpenRouter's generic
 * routing shortcut variants (e.g. `:nitro` for throughput and `:floor` for price).
 * OpenRouter accepts these suffixes on base model IDs, but does not list them in
 * the /models response, so register aliases that inherit the base metadata.
 */
export function toProviderModels(rawModels: OpenRouterModel[]): ProviderModelConfig[] {
  const baseModels = rawModels.map(toProviderModel);
  const seen = new Set(baseModels.map((model) => model.id));
  const suffixModels: ProviderModelConfig[] = [];

  for (let i = 0; i < rawModels.length; i++) {
    const raw = rawModels[i]!;
    const base = baseModels[i]!;
    if (raw.id.includes(":")) continue;

    for (const { suffix, label } of ROUTING_SUFFIXES) {
      const id = `${raw.id}:${suffix}`;
      if (seen.has(id)) continue;
      seen.add(id);
      suffixModels.push({
        ...base,
        id,
        name: `${base.name} — ${label}`,
      });
    }
  }

  return [...baseModels, ...suffixModels];
}

// ---------- Variant ID / name creation ----------

export function slugifyProvider(value?: string): string {
  return (
    (value || "unknown-provider")
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "unknown-provider"
  );
}

function getProviderSlug(endpoint: OpenRouterEndpoint): string {
  const fromTag = endpoint.tag?.split("/")[0]?.trim().toLowerCase();
  return fromTag || slugifyProvider(endpoint.provider_name);
}

export function createVariantId(
  baseModelId: string,
  providerSlug: string,
  quantization?: string,
  serviceTier?: string,
): string {
  const routeParts = [providerSlug];
  if (quantization) routeParts.push(quantization.toLowerCase());
  if (serviceTier) routeParts.push(serviceTier.toLowerCase());
  return `${ENRICHED_MODEL_PREFIX}${routeParts.join(":")}:${baseModelId}`;
}

function createVariantName(
  baseName: string,
  providerName: string,
  quantization?: string,
  serviceTierLabel?: string,
): string {
  const parts = [providerName];
  if (quantization) parts.push(quantization);
  if (serviceTierLabel) parts.push(serviceTierLabel);
  return `${parts.join(" · ")} — ${baseName}`;
}

// ---------- Endpoint grouping ----------

function normalizeQuantizationForGrouping(value?: string): string | undefined {
  const normalized = (value || "").trim().toLowerCase();
  if (!normalized || normalized === "unknown") return undefined;
  return normalized;
}

function normalizeServiceTier(value?: string | null): string | undefined {
  const normalized = (value || "").trim().toLowerCase();
  if (!normalized || normalized === "default" || normalized === "standard") return undefined;
  if (normalized === "fast") return "priority";
  return normalized;
}

function getServiceTierLabel(endpoint: OpenRouterEndpoint, serviceTier?: string): string | undefined {
  if (!serviceTier) return undefined;
  const tagParts = endpoint.tag?.trim().toLowerCase().split("/") || [];
  const tierSuffix = tagParts.length > 1 ? tagParts[tagParts.length - 1] : undefined;
  if (tierSuffix && tierSuffix !== "default" && tierSuffix !== "standard") {
    return tierSuffix;
  }
  return serviceTier === "priority" ? "fast" : serviceTier;
}

function compareFallbackRoutes(a: RouteVariant, b: RouteVariant, reference: RouteVariant): number {
  const sameQuantA = reference.quantization && a.quantization === reference.quantization ? 1 : 0;
  const sameQuantB = reference.quantization && b.quantization === reference.quantization ? 1 : 0;
  if (sameQuantA !== sameQuantB) return sameQuantB - sameQuantA;

  const cacheA = a.supportsCaching ? 1 : 0;
  const cacheB = b.supportsCaching ? 1 : 0;
  if (cacheA !== cacheB) return cacheB - cacheA;

  const statusA = a.endpointStatus ?? -99;
  const statusB = b.endpointStatus ?? -99;
  if (statusA !== statusB) return statusB - statusA;

  const uptimeA = a.uptimePct ?? -1;
  const uptimeB = b.uptimePct ?? -1;
  if (uptimeA !== uptimeB) return uptimeB - uptimeA;

  const latencyA = a.latencyP50;
  const latencyB = b.latencyP50;
  if (latencyA !== undefined && latencyB === undefined) return -1;
  if (latencyA === undefined && latencyB !== undefined) return 1;
  if (latencyA !== undefined && latencyB !== undefined && latencyA !== latencyB) {
    return latencyA - latencyB;
  }

  const quantCompare = (a.quantization || "").localeCompare(b.quantization || "");
  if (quantCompare !== 0) return quantCompare;
  return a.providerName.localeCompare(b.providerName);
}

/**
 * Fill fallback provider slugs for each route variant based on the other
 * variants available for the same base model. The selected provider stays
 * first for prompt-cache affinity; fallbacks are only used when it is slow or
 * unavailable.
 */
export function applyFallbackProviders(routes: ReadonlyMap<string, RouteVariant>): void {
  const byBase = new Map<string, RouteVariant[]>();
  for (const route of routes.values()) {
    const list = byBase.get(route.baseModelId);
    if (list) list.push(route);
    else byBase.set(route.baseModelId, [route]);
  }

  for (const groupRoutes of byBase.values()) {
    for (const route of groupRoutes) {
      const seen = new Set<string>([route.providerSlug]);
      const fallbacks: string[] = [];
      const candidates = groupRoutes
        .filter((candidate) => candidate.providerSlug !== route.providerSlug)
        .sort((a, b) => compareFallbackRoutes(a, b, route));
      for (const candidate of candidates) {
        if (seen.has(candidate.providerSlug)) continue;
        seen.add(candidate.providerSlug);
        fallbacks.push(candidate.providerSlug);
      }
      for (const slug of route.fallbackProviderSlugs ?? []) {
        if (!slug || seen.has(slug)) continue;
        seen.add(slug);
        fallbacks.push(slug);
      }
      route.fallbackProviderSlugs = fallbacks;
    }
  }
}

export function groupEndpoints(
  base: OpenRouterModel,
  endpoints: OpenRouterEndpoint[],
): EndpointGroup[] {
  const groups = new Map<string, EndpointGroup>();

  for (const endpoint of endpoints) {
    const providerSlug = getProviderSlug(endpoint);
    const providerName = endpoint.provider_name || providerSlug;
    const quantizationNorm = normalizeQuantizationForGrouping(endpoint.quantization);
    const quantizationRaw = endpoint.quantization?.trim() || undefined;
    const serviceTier = normalizeServiceTier(endpoint.service_tier);
    const serviceTierLabel = getServiceTierLabel(endpoint, serviceTier);
    const syntheticId = createVariantId(base.id, providerSlug, quantizationNorm, serviceTier);
    const key = `${providerSlug}::${quantizationNorm || "default"}::${serviceTier || "standard"}`;

    const group = groups.get(key);
    if (group) {
      group.endpoints.push(endpoint);
    } else {
      groups.set(key, {
        route: {
          syntheticId,
          baseModelId: base.id,
          providerSlug,
          providerName,
          quantization: quantizationNorm,
          quantizationRaw,
          serviceTier,
          serviceTierLabel,
        },
        endpoints: [endpoint],
      });
    }
  }

  // Compute health stats from the best endpoint in each group
  for (const group of groups.values()) {
    const best = group.endpoints.reduce((a, b) => {
      const aStatus = a.status ?? -99;
      const bStatus = b.status ?? -99;
      return bStatus > aStatus ? b : a;
    });
    group.route.endpointStatus = best.status ?? undefined;
    group.route.uptimePct = best.uptime_last_30m ?? undefined;
    group.route.latencyP50 = best.latency_last_30m?.p50 ?? undefined;
    group.route.throughputP50 = best.throughput_last_30m?.p50 ?? undefined;
    group.route.supportsCaching = group.endpoints.some((e) => e.supports_implicit_caching);
  }

  const result = Array.from(groups.values()).sort((a, b) => {
    const providerCompare = a.route.providerName.localeCompare(b.route.providerName);
    if (providerCompare !== 0) return providerCompare;
    const quantCompare = (a.route.quantization || "").localeCompare(b.route.quantization || "");
    if (quantCompare !== 0) return quantCompare;
    return (a.route.serviceTier || "").localeCompare(b.route.serviceTier || "");
  });

  applyFallbackProviders(new Map(result.map((group) => [group.route.syntheticId, group.route])));
  return result;
}

// ---------- Variant model building ----------

function buildVariantModel(
  base: OpenRouterModel,
  route: RouteVariant,
  endpoints: OpenRouterEndpoint[],
): ProviderModelConfig {
  const fallback = toProviderModel(base);
  const endpointReasoning = endpoints
    .map(isReasoningEndpoint)
    .filter((value): value is boolean => value !== undefined);

  return {
    id: route.syntheticId,
    name: createVariantName(
      fallback.name,
      route.providerName,
      route.quantization,
      route.serviceTierLabel,
    ),
    api: fallback.api,
    baseUrl: fallback.baseUrl,
    reasoning: endpointReasoning.length > 0 ? endpointReasoning.some(Boolean) : fallback.reasoning,
    thinkingLevelMap: fallback.thinkingLevelMap,
    input: fallback.input,
    cost: {
      input: maxDefined(
        endpoints.map((e) => parseCost(e.pricing?.prompt)),
        fallback.cost.input,
      ),
      output: maxDefined(
        endpoints.map((e) => parseCost(e.pricing?.completion)),
        fallback.cost.output,
      ),
      cacheRead: maxDefined(
        endpoints.map((e) => parseCost(e.pricing?.input_cache_read)),
        fallback.cost.cacheRead,
      ),
      cacheWrite: maxDefined(
        endpoints.map((e) => parseCost(e.pricing?.input_cache_write)),
        fallback.cost.cacheWrite,
      ),
    },
    contextWindow: minPositive(
      endpoints.map((e) => e.context_length),
      fallback.contextWindow,
    ),
    maxTokens: minPositive(
      endpoints.map((e) => e.max_completion_tokens),
      fallback.maxTokens,
    ),
    headers: fallback.headers,
    compat: fallback.compat,
  };
}

// ---------- Enrichment for a single model ----------

export async function enrichModel(
  models: OpenRouterModel[],
  targetModelId: string,
  apiKey?: string,
): Promise<EnrichedResult> {
  const targetModel = models.find((m) => m.id === targetModelId);
  if (!targetModel) {
    throw new Error(`OpenRouter model not found: ${targetModelId}`);
  }

  const variants: ProviderModelConfig[] = [];
  const routes = new Map<string, RouteVariant>();
  let endpointFailures = 0;

  try {
    const endpoints = await fetchModelEndpoints(targetModel.id, apiKey);
    for (const group of groupEndpoints(targetModel, endpoints)) {
      variants.push(buildVariantModel(targetModel, group.route, group.endpoints));
      routes.set(group.route.syntheticId, group.route);
    }
  } catch {
    endpointFailures = 1;
  }

  return { variants, routes, variantCount: variants.length, endpointFailures };
}

// ---------- Format helpers ----------

export function formatEndpointHealth(route: RouteVariant): string {
  const parts: string[] = [];

  if (route.endpointStatus != null) {
    parts.push(ENDPOINT_STATUS_LABELS[route.endpointStatus] || `status: ${route.endpointStatus}`);
  }
  if (route.uptimePct != null) {
    parts.push(`uptime: ${route.uptimePct.toFixed(0)}%`);
  }
  if (route.latencyP50 != null) {
    parts.push(`TTFT: ${route.latencyP50.toFixed(0)}ms`);
  }
  if (route.throughputP50 != null) {
    parts.push(`${route.throughputP50.toFixed(0)} tok/s`);
  }
  if (route.supportsCaching) {
    parts.push("📦 caching");
  }

  return parts.length > 0 ? parts.join(" · ") : "no health data";
}
