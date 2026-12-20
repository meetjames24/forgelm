"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Cloud,
  Cpu,
  Download,
  ExternalLink,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { formatModelDisplay, formatParams } from "@/lib/format";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const FAMILY_CHIPS = [
  { id: "", label: "All Families" },
  { id: "gemma_4", label: "Gemma 4" },
  { id: "muse_glimmer", label: "Meta Muse Glimmer" },
  { id: "qwen3", label: "Qwen 3.5 / 3" },
  { id: "llama", label: "Llama 4 / 3.2" },
  { id: "medgemma", label: "MedGemma" },
  { id: "smollm", label: "SmolLM" },
];

function formatEta(seconds?: number | null): string {
  if (!seconds || seconds <= 0) return "";
  if (seconds < 60) return `~${seconds}s left`;
  const mins = Math.floor(seconds / 60);
  return `~${mins}m left`;
}

function parseJsonSafe(raw?: string | null): any {
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return {};
  }
}

export default function ModelsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [tab, setTab] = useState<"local" | "hub">("local");
  const [pulledModels, setPulledModels] = useState<any[]>([]);
  const [hubData, setHubData] = useState<any>({ total: 0, count: 0, items: [], active_pulls: [] });

  const [q, setQ] = useState("");
  const [family, setFamily] = useState("");
  const [fitsMacOnly, setFitsMacOnly] = useState(false);
  const [visibleCount, setVisibleCount] = useState(20);

  const [syncing, setSyncing] = useState(false);
  const [searchingHf, setSearchingHf] = useState(false);
  const [expandedId, setExpandedId] = useState<string>("");
  const [planMap, setPlanMap] = useState<Record<string, any>>({});
  const [msg, setMsg] = useState<string>("");

  const loadModels = useCallback(async () => {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    if (family) params.set("family", family);
    if (fitsMacOnly) params.set("fits_mac", "true");
    params.set("limit", "150");

    const [localRes, catalogRes] = await Promise.all([
      apiFetch("/api/models?pulled_only=true&limit=50"),
      apiFetch(`/api/models?${params.toString()}`),
    ]);
    setPulledModels(localRes.items || []);
    setHubData(catalogRes);
  }, [q, family, fitsMacOnly]);

  useEffect(() => {
    loadModels().catch(() => {});
  }, [loadModels]);

  useEffect(() => {
    const hasPulling = (hubData.active_pulls || []).some(
      (p: any) => p.pulled_status === "pulling"
    );
    if (!hasPulling) return;
    const timer = setInterval(() => loadModels().catch(() => {}), 1500);
    return () => clearInterval(timer);
  }, [hubData.active_pulls, loadModels]);

  const sortedLocalModels = useMemo(() => {
    return [...pulledModels].sort((a, b) => {
      const aNv = /nvfp4/i.test(a.id) ? 1 : 0;
      const bNv = /nvfp4/i.test(b.id) ? 1 : 0;
      if (aNv !== bNv) return aNv - bNv;
      return (b.params_b || 0) - (a.params_b || 0);
    });
  }, [pulledModels]);

  const sortedHubItems = useMemo(() => {
    const items: any[] = hubData.items || [];
    const wantsEmbed = /embed/i.test(q);
    return [...items]
      .filter((m) => wantsEmbed || !/-embedding/i.test(m.id))
      .sort((a, b) => {
        const aPulled = a.pulled_status === "pulled" ? 1 : 0;
        const bPulled = b.pulled_status === "pulled" ? 1 : 0;
        if (aPulled !== bPulled) return bPulled - aPulled;
        return (b.downloads || 0) - (a.downloads || 0);
      });
  }, [hubData.items, q]);

  const handlePull = async (modelId: string) => {
    setMsg("");
    try {
      await apiFetch("/api/models/pull", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      setMsg(`Started downloading ${modelId}. Track live gigabyte progress below.`);
      await loadModels();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const handlePauseOrCancel = async (modelId: string, deletePartial: boolean) => {
    try {
      const res = await apiFetch("/api/models/pull/cancel", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId, delete_partial: deletePartial }),
      });
      setMsg(
        deletePartial
          ? `Cancelled ${modelId}.`
          : `Paused ${modelId} at ${res.cached_gb} GB cached—resume anytime.`
      );
      await loadModels();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const toggleDetails = async (modelId: string) => {
    if (expandedId === modelId) {
      setExpandedId("");
      return;
    }
    setExpandedId(modelId);
    if (!planMap[modelId]) {
      try {
        const p = await apiFetch(`/api/models/pull-plan?model_id=${encodeURIComponent(modelId)}`);
        setPlanMap((prev) => ({ ...prev, [modelId]: p }));
      } catch {
        // ignore
      }
    }
  };

  const handleLiveHfSearch = async () => {
    const term = q.trim() || family.replace("_", "-");
    if (!term) return;
    setSearchingHf(true);
    try {
      const res = await apiFetch(`/api/models/search-hf?q=${encodeURIComponent(term)}&limit=20`);
      await loadModels();
      setMsg(`Indexed ${res.count} "${res.query}" models from Hugging Face Hub.`);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setSearchingHf(false);
    }
  };

  const handleSync = async () => {
    setSyncing(true);
    try {
      const res = await apiFetch("/api/models/sync", { method: "POST" });
      await loadModels();
      setMsg(`Synced ${res.synced_count} trainable Hugging Face models.`);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setSyncing(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* PAGE HEADER + SEGMENTED SWITCHER */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-foreground">Base Models</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            Choose a downloaded model on your Mac, or pull new open-weight checkpoints from Hugging Face.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-border bg-card p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setTab("local")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "local"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            On This Mac ({sortedLocalModels.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("hub")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "hub"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            Hugging Face Catalog ({hubData.total})
          </button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm font-medium shadow-sm">
          {msg}
        </div>
      )}

      {/* ACTIVE DOWNLOADS (ONLY WHEN PRESENT) */}
      {(hubData.active_pulls || []).length > 0 && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle>Active Downloads</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {hubData.active_pulls.map((p: any) => {
              const pct = Math.round((p.progress || 0) * 1000) / 10;
              const paused =
                p.pulled_status === "paused" ||
                p.pulled_status === "error" ||
                (p.pulled_status === "pulling" && !p.worker_alive);
              return (
                <div
                  key={p.model_id}
                  className="rounded-xl border border-border bg-muted/40 p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm">{p.model_id}</span>
                      <Badge variant={paused ? "warning" : "default"}>
                        {paused ? "Paused" : "Downloading"}
                      </Badge>
                    </div>
                    <div className="flex gap-2">
                      {paused ? (
                        <Button size="sm" onClick={() => handlePull(p.model_id)}>
                          <Play className="h-3.5 w-3.5" /> Resume ({p.downloaded_gb} GB)
                        </Button>
                      ) : (
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => handlePauseOrCancel(p.model_id, false)}
                        >
                          <Pause className="h-3.5 w-3.5" /> Pause
                        </Button>
                      )}
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => handlePauseOrCancel(p.model_id, true)}
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Cancel
                      </Button>
                    </div>
                  </div>
                  <div className="flex justify-between text-xs font-mono font-semibold">
                    <span>
                      {p.downloaded_gb} GB / {p.total_gb} GB ({pct}%)
                    </span>
                    <span>
                      {p.speed_mb_s > 0 ? `${p.speed_mb_s} MB/s` : ""}{" "}
                      {p.eta_seconds ? formatEta(p.eta_seconds) : ""}
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                    <div
                      className={`h-full ${paused ? "bg-amber-500" : "bg-emerald-600"}`}
                      style={{ width: `${Math.max(pct, 3)}%` }}
                    />
                  </div>
                  {p.mac_compat_warning && (
                    <div className="flex items-start gap-2 rounded-lg border border-amber-600/30 bg-amber-500/10 p-2.5 text-xs text-amber-900 dark:text-amber-200">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                      <span>{p.mac_compat_warning}</span>
                    </div>
                  )}
                </div>
              );
            })}
          </CardContent>
        </Card>
      )}

      {/* VIEW A: LOCAL MODELS ON THIS MAC */}
      {tab === "local" ? (
        <div className="space-y-4">
          {sortedLocalModels.length === 0 ? (
            <Card>
              <CardContent className="py-12 text-center space-y-3">
                <p className="text-sm text-muted-foreground">
                  No local models downloaded on this Mac yet.
                </p>
                <Button onClick={() => setTab("hub")}>Browse Hugging Face Catalog →</Button>
              </CardContent>
            </Card>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              {sortedLocalModels.map((m: any) => {
                const selected = selection.modelId === m.id;
                const display = formatModelDisplay(m.id);
                const mem = parseJsonSafe(m.memory_estimates_json);
                const trainRam = mem.qlora || mem.lora || (m.params_b < 0.2 ? 0.6 : null);

                return (
                  <Card
                    key={m.id}
                    className={`transition-all ${
                      selected
                        ? "ring-2 ring-primary border-primary"
                        : "hover:border-foreground/25"
                    }`}
                  >
                    <CardContent className="p-5 flex flex-col justify-between h-full space-y-4">
                      <div className="space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="flex items-center gap-2 flex-wrap">
                              <h3 className="text-base font-bold tracking-tight text-foreground">
                                {display.title}
                              </h3>
                              {selected && (
                                <span className="inline-flex items-center gap-1 rounded-full bg-primary px-2 py-0.5 text-[10px] font-bold text-primary-foreground">
                                  <Check className="h-3 w-3" /> Selected
                                </span>
                              )}
                            </div>
                            <p className="text-xs text-muted-foreground font-mono mt-0.5">
                              {m.id}
                            </p>
                          </div>

                          <Badge variant={display.isNvidiaOnly ? "warning" : "success"}>
                            {display.isNvidiaOnly ? "NVIDIA FP4" : "Ready on Mac"}
                          </Badge>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <Badge variant="secondary">{formatParams(m.params_b)} params</Badge>
                          <Badge variant="outline">{display.formatLabel}</Badge>
                          {trainRam && !display.isNvidiaOnly && (
                            <Badge variant="outline">~{trainRam} GB RAM to train</Badge>
                          )}
                        </div>

                        {display.isNvidiaOnly && (
                          <div className="rounded-lg border border-amber-600/25 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
                            Uses NVIDIA Blackwell <code>NVFP4</code> tensors—prefer{" "}
                            <strong>Gemma 4 E4B Instruct (MLX 4-bit)</strong> for native Apple Silicon training.
                          </div>
                        )}
                      </div>

                      <div className="flex items-center justify-between gap-2 border-t border-border pt-3.5">
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => {
                            setSelection({ modelId: m.id });
                            router.push("/specialize");
                          }}
                        >
                          <Sparkles className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
                          Autopilot
                        </Button>

                        <Button
                          size="sm"
                          onClick={() => {
                            setSelection({ modelId: m.id });
                            router.push("/datasets");
                          }}
                        >
                          Select &amp; Pick Dataset <ArrowRight className="h-3.5 w-3.5" />
                        </Button>
                      </div>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        /* VIEW B: HUGGING FACE CATALOG TABLE */
        <Card>
          <CardHeader className="pb-4 space-y-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Hugging Face Trainable Catalog</CardTitle>
                <CardDescription>
                  Hardware fit and unified-memory estimates calculated automatically for this Apple Silicon Mac.
                </CardDescription>
              </div>
              <Button size="sm" variant="outline" onClick={handleSync} disabled={syncing}>
                <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
                {syncing ? "Syncing..." : "Sync Hub"}
              </Button>
            </div>

            <div className="flex flex-wrap gap-2">
              <div className="relative flex-1 min-w-[240px]">
                <Input
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleLiveHfSearch()}
                  placeholder="Search models (e.g. gemma 4, muse glimmer, qwen 3.5, llama)..."
                />
              </div>
              <Button variant="secondary" onClick={handleLiveHfSearch} disabled={searchingHf}>
                <Search className="h-4 w-4" />
                {searchingHf ? "Searching..." : "Search HF Live"}
              </Button>
              <label className="flex items-center gap-2 rounded-lg border border-border bg-muted/50 px-3 text-xs font-semibold cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={fitsMacOnly}
                  onChange={(e) => setFitsMacOnly(e.target.checked)}
                />
                Fits This Mac Only
              </label>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {FAMILY_CHIPS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setFamily(c.id)}
                  className={`rounded-lg border px-3 py-1 text-xs font-semibold transition-colors ${
                    family === c.id
                      ? "border-primary bg-primary text-primary-foreground"
                      : "border-border bg-muted/40 text-foreground hover:bg-accent"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </CardHeader>

          <CardContent className="p-0">
            <div className="overflow-x-auto border-t border-border">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border bg-muted/40 text-left text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    <th className="px-6 py-3">Model</th>
                    <th className="px-4 py-3">Params</th>
                    <th className="px-4 py-3">Hardware Fit &amp; Cost</th>
                    <th className="px-4 py-3">License</th>
                    <th className="px-6 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {sortedHubItems.slice(0, visibleCount).map((m: any) => {
                    const fits = parseJsonSafe(m.fits_targets_json);
                    const mem = parseJsonSafe(m.memory_estimates_json);
                    const mac = fits.local_mlx || fits["local-mlx"] || {};
                    const cloud = fits.cloud_skypilot || fits.cheapest_cloud || {};
                    const fullMem = mem.full_ft ?? mem.full;
                    const display = formatModelDisplay(m.id);
                    const plan = planMap[m.id];

                    const fitsLocal = Boolean(mac.fits_train);
                    const cloudSku = String(cloud.sku || "A40").replace(":1", "");
                    const cloudRate = Number(cloud.spot_usd_hr ?? cloud.usd_hr ?? 0.39);

                    return (
                      <React.Fragment key={m.id}>
                        <tr className="hover:bg-muted/30 transition-colors">
                          <td className="px-6 py-3.5">
                            <div className="flex items-center gap-2">
                              <span className="font-semibold text-foreground">{display.title}</span>
                              {m.gated && (
                                <Badge variant="warning" className="gap-1">
                                  <Lock className="h-3 w-3" /> Gated
                                </Badge>
                              )}
                              <a
                                href={`https://huggingface.co/${m.id}`}
                                target="_blank"
                                rel="noreferrer"
                                className="text-muted-foreground hover:text-foreground"
                                title={m.id}
                              >
                                <ExternalLink className="h-3.5 w-3.5" />
                              </a>
                            </div>
                            <div className="flex items-center gap-2 mt-0.5 text-xs text-muted-foreground">
                              <span className="font-mono truncate max-w-[300px]">{m.id}</span>
                              <span>·</span>
                              <button
                                type="button"
                                onClick={() => toggleDetails(m.id)}
                                className="whitespace-nowrap font-medium text-foreground/80 underline-offset-2 hover:underline"
                              >
                                {expandedId === m.id ? "Hide specs" : "RAM & size"}
                              </button>
                            </div>
                          </td>

                          <td className="px-4 py-3.5 font-mono text-xs font-semibold">
                            {formatParams(m.params_b)}
                          </td>

                          <td className="px-4 py-3.5">
                            {fitsLocal ? (
                              <div className="space-y-0.5">
                                <Badge variant="success" className="gap-1">
                                  <Cpu className="h-3 w-3" /> Local Mac · Free
                                </Badge>
                                {mem.qlora && (
                                  <div className="text-[11px] text-muted-foreground">
                                    ~{mem.qlora} GB unified RAM
                                  </div>
                                )}
                              </div>
                            ) : (
                              <div className="space-y-0.5">
                                <Badge variant="secondary" className="gap-1">
                                  <Cloud className="h-3 w-3" /> Cloud {cloudSku} · ${cloudRate.toFixed(2)}/hr
                                </Badge>
                                {mem.qlora && (
                                  <div className="text-[11px] text-muted-foreground">
                                    Needs {mem.qlora} GB VRAM (QLoRA)
                                  </div>
                                )}
                              </div>
                            )}
                          </td>

                          <td className="px-4 py-3.5 text-xs text-muted-foreground font-medium">
                            {m.license || "open"}
                          </td>

                          <td className="px-6 py-3.5 text-right">
                            {m.pulled_status === "pulled" ? (
                              <Button
                                size="sm"
                                onClick={() => {
                                  setSelection({ modelId: m.id });
                                  router.push("/datasets");
                                }}
                              >
                                <CheckCircle2 className="h-3.5 w-3.5" /> Select
                              </Button>
                            ) : m.pulled_status === "pulling" ? (
                              <Badge>Downloading...</Badge>
                            ) : (
                              <Button
                                size="sm"
                                variant="outline"
                                onClick={() => handlePull(m.id)}
                              >
                                <Download className="h-3.5 w-3.5" /> Pull
                              </Button>
                            )}
                          </td>
                        </tr>

                        {expandedId === m.id && (
                          <tr className="bg-muted/35 text-xs">
                            <td colSpan={5} className="px-6 py-3 space-y-1">
                              <div>
                                <strong>Estimated Training Memory:</strong> 4-bit QLoRA{" "}
                                <strong>{mem.qlora ?? "—"} GB</strong> · 16-bit LoRA{" "}
                                <strong>{mem.lora ?? "—"} GB</strong> · Full Fine-Tune{" "}
                                <strong>{fullMem ?? "—"} GB</strong>
                              </div>
                              {plan?.ready && (
                                <div>
                                  <strong>Download Size:</strong> {plan.total_gb} GB ({plan.file_count} files) · Free Disk:{" "}
                                  {plan.free_disk_gb} GB
                                </div>
                              )}
                              {plan?.mac_compat_warning && (
                                <div className="font-semibold text-amber-800 dark:text-amber-200">
                                  {plan.mac_compat_warning}
                                </div>
                              )}
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {sortedHubItems.length > visibleCount && (
              <div className="border-t border-border p-4 text-center">
                <Button variant="outline" onClick={() => setVisibleCount((c) => c + 25)}>
                  Show More Models ({sortedHubItems.length - visibleCount} remaining)
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
