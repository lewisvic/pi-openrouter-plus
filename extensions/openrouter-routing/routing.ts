import {
  streamSimpleOpenAICompletions,
  type Api,
  type AssistantMessageEventStream,
  type Context,
  type Model,
  type SimpleStreamOptions,
} from "@earendil-works/pi-ai";
import { ENRICHED_MODEL_PREFIX, type RouteVariant } from "./types.js";

const SERVICE_TIER_TOKENS = new Set(["default", "standard", "fast", "priority", "flex", "ultrafast"]);

function routeFromVariantParts(
  syntheticId: string,
  baseModelId: string,
  routeParts: string[],
): RouteVariant | undefined {
  const providerSlug = routeParts[0]?.trim();
  if (!providerSlug) return undefined;

  let quantization: string | undefined;
  let serviceTier: string | undefined;

  if (routeParts.length === 2) {
    const second = routeParts[1]!;
    if (SERVICE_TIER_TOKENS.has(second)) {
      serviceTier = second;
    } else {
      quantization = second;
    }
  } else if (routeParts.length >= 3) {
    quantization = routeParts[1];
    serviceTier = routeParts[2];
  }

  return {
    syntheticId,
    baseModelId,
    providerSlug,
    providerName: providerSlug,
    quantization,
    quantizationRaw: quantization,
    serviceTier,
    serviceTierLabel: serviceTier,
  };
}

/**
 * Recover routing metadata from a persisted/enriched model id even when the
 * enrichment map was rebuilt or the provider's exact variant disappeared.
 * This keeps saved selections usable and lets OpenRouter fall back instead of
 * failing with a stale-variant error.
 */
export function parseVariantRoute(
  variantId: string,
  baseModelIds: readonly string[] = [],
): RouteVariant | undefined {
  if (!variantId.startsWith(ENRICHED_MODEL_PREFIX)) return undefined;
  const rest = variantId.slice(ENRICHED_MODEL_PREFIX.length);
  if (!rest) return undefined;

  const sortedBaseIds = [...baseModelIds].sort((a, b) => b.length - a.length);
  for (const baseModelId of sortedBaseIds) {
    const suffix = `:${baseModelId}`;
    if (!rest.endsWith(suffix)) continue;
    const routePrefix = rest.slice(0, rest.length - suffix.length);
    const routeParts = routePrefix.split(":").filter(Boolean);
    if (routeParts.length === 0) continue;
    return routeFromVariantParts(variantId, baseModelId, routeParts);
  }

  // Generic fallback for a model id that is not in the current catalog: the
  // base model id always contains a "/", while the route parts do not.
  const parts = rest.split(":");
  const baseStart = parts.findIndex((part) => part.includes("/"));
  if (baseStart > 0) {
    const baseModelId = parts.slice(baseStart).join(":");
    return routeFromVariantParts(variantId, baseModelId, parts.slice(0, baseStart));
  }

  return undefined;
}

function dedupeStrings(values: string[]): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const value of values) {
    if (!value || seen.has(value)) continue;
    seen.add(value);
    result.push(value);
  }
  return result;
}

export function createStreamFactory(
  routes: ReadonlyMap<string, RouteVariant>,
  baseModelIds: readonly string[] = [],
) {
  return function streamOpenRouter(
    model: Model<Api>,
    context: Context,
    options?: SimpleStreamOptions,
  ): AssistantMessageEventStream {
    const route = routes.get(model.id) ?? parseVariantRoute(model.id, baseModelIds);

    if (!route) {
      return streamSimpleOpenAICompletions(model as Model<"openai-completions">, context, options);
    }

    return streamSimpleOpenAICompletions(model as Model<"openai-completions">, context, {
      ...options,
      onPayload: async (payload, payloadModel) => {
        let nextPayload = payload;
        if (options?.onPayload) {
          const userPayload = await options.onPayload(payload, payloadModel);
          if (userPayload !== undefined) nextPayload = userPayload;
        }

        if (!nextPayload || typeof nextPayload !== "object" || Array.isArray(nextPayload)) {
          return nextPayload;
        }

        const record = nextPayload as Record<string, unknown>;
        const existingProvider =
          record.provider && typeof record.provider === "object" && !Array.isArray(record.provider)
            ? { ...(record.provider as Record<string, unknown>) }
            : {};

        // Keep the selected provider first for prompt-cache affinity, but allow
        // OpenRouter to fall back to other providers if it is unavailable.
        existingProvider.order = dedupeStrings([
          route.providerSlug,
          ...(route.fallbackProviderSlugs ?? []),
        ]);
        existingProvider.allow_fallbacks = true;
        delete existingProvider.only;
        if (route.quantizationRaw) {
          existingProvider.quantizations = [route.quantizationRaw];
        } else if (route.quantization) {
          existingProvider.quantizations = [route.quantization];
        }

        return {
          ...record,
          model: route.baseModelId,
          // Pin the selected tier explicitly. "default" keeps priority endpoints
          // out of standard-tier selections.
          service_tier: route.serviceTier ?? "default",
          provider: existingProvider,
        };
      },
    });
  };
}
