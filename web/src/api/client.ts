import type {
  BenchmarkResults,
  HealthResponse,
  MapGeometryResponse,
  PredictRequest,
  PredictResponse,
  RoundDetailResponse,
  RoundSummary,
} from "../types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/api/health");
}

export function fetchMapGeometry(): Promise<MapGeometryResponse> {
  return fetchJson<MapGeometryResponse>("/api/map");
}

export function fetchBenchmarks(): Promise<BenchmarkResults> {
  return fetchJson<BenchmarkResults>("/api/benchmarks");
}

export async function fetchRounds(): Promise<RoundSummary[]> {
  const data = await fetchJson<{ rounds: RoundSummary[] }>("/api/rounds");
  return data.rounds;
}

export function fetchRoundDetail(roundId: string): Promise<RoundDetailResponse> {
  return fetchJson<RoundDetailResponse>(`/api/rounds/${encodeURIComponent(roundId)}`);
}

export function postPredict(req: PredictRequest, signal?: AbortSignal): Promise<PredictResponse> {
  return fetchJson<PredictResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal,
  });
}
