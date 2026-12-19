import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import type { ProviderModelConfig, RouteVariant } from "./types.js";

export interface PersistedVariant {
  model: ProviderModelConfig;
  route: RouteVariant;
}

export interface PersistedEnrichment {
  baseModelId: string;
  updatedAt: number;
  variants: PersistedVariant[];
}

interface StoreFile {
  version: 1;
  enrichments: Record<string, PersistedEnrichment>;
}

const STORE_FILENAME = "openrouter-routing.json";

function getStorePath(): string {
  return join(getAgentDir(), STORE_FILENAME);
}

function emptyStore(): StoreFile {
  return { version: 1, enrichments: {} };
}

function isPersistedVariant(value: unknown): value is PersistedVariant {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<PersistedVariant>;
  if (!candidate.model || typeof candidate.model.id !== "string") return false;
  if (!candidate.route || typeof candidate.route.syntheticId !== "string") return false;
  if (typeof candidate.route.baseModelId !== "string") return false;
  if (typeof candidate.route.providerSlug !== "string") return false;
  return true;
}

function parseStore(content: string): StoreFile {
  let parsed: unknown;
  try {
    parsed = JSON.parse(content);
  } catch {
    return emptyStore();
  }

  if (!parsed || typeof parsed !== "object") return emptyStore();
  const rawEnrichments = (parsed as { enrichments?: unknown }).enrichments;
  if (!rawEnrichments || typeof rawEnrichments !== "object" || Array.isArray(rawEnrichments)) {
    return emptyStore();
  }

  const enrichments: Record<string, PersistedEnrichment> = {};
  for (const [key, entry] of Object.entries(rawEnrichments as Record<string, unknown>)) {
    if (!entry || typeof entry !== "object") continue;
    const raw = entry as Partial<PersistedEnrichment>;
    const variants = Array.isArray(raw.variants)
      ? raw.variants.filter(isPersistedVariant)
      : [];
    if (variants.length === 0) continue;
    const baseModelId = typeof raw.baseModelId === "string" ? raw.baseModelId : key;
    enrichments[baseModelId] = {
      baseModelId,
      updatedAt: typeof raw.updatedAt === "number" ? raw.updatedAt : 0,
      variants,
    };
  }

  return { version: 1, enrichments };
}

function readStoreFromDisk(): StoreFile {
  const path = getStorePath();
  try {
    if (!existsSync(path)) return emptyStore();
    return parseStore(readFileSync(path, "utf-8"));
  } catch {
    return emptyStore();
  }
}

function writeStoreToDisk(store: StoreFile): void {
  const path = getStorePath();
  try {
    mkdirSync(dirname(path), { recursive: true });
    const json = JSON.stringify(store, null, 2);
    const tmpPath = `${path}.${process.pid}.tmp`;
    writeFileSync(tmpPath, json, "utf-8");
    try {
      renameSync(tmpPath, path);
    } catch {
      writeFileSync(path, json, "utf-8");
    }
  } catch {
    // Persistence is best-effort: routing still works for the current session.
  }
}

export function getStoreFilePath(): string {
  return getStorePath();
}

export function getPersistedEnrichments(): PersistedEnrichment[] {
  const store = readStoreFromDisk();
  return Object.values(store.enrichments).sort((a, b) =>
    a.baseModelId.localeCompare(b.baseModelId),
  );
}

export function getPersistedEnrichment(baseModelId: string): PersistedEnrichment | undefined {
  return readStoreFromDisk().enrichments[baseModelId];
}

export function savePersistedEnrichment(
  baseModelId: string,
  variants: PersistedVariant[],
): void {
  if (variants.length === 0) return;
  const store = readStoreFromDisk();
  store.enrichments[baseModelId] = {
    baseModelId,
    updatedAt: Date.now(),
    variants,
  };
  writeStoreToDisk(store);
}

export function removePersistedEnrichment(baseModelId: string): boolean {
  const store = readStoreFromDisk();
  if (!store.enrichments[baseModelId]) return false;
  delete store.enrichments[baseModelId];
  writeStoreToDisk(store);
  return true;
}

export function clearPersistedEnrichments(): number {
  const store = readStoreFromDisk();
  const count = Object.keys(store.enrichments).length;
  if (count > 0) writeStoreToDisk(emptyStore());
  return count;
}
