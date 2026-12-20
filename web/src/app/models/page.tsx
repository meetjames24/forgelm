"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Download,
  ExternalLink,
  HardDrive,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const FAMILY_CHIPS = [
  { id: "", label: "All" },
  { id: "gemma_4", label: "Gemma 4" },
  { id: "muse_glimmer", label: "Meta Muse Glimmer" },
  { id: "qwen3", label: "Qwen 3.5" },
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

export default function ModelsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [tab, setTab] = useState<"local" | "hub">("local");
  const [data, setData] = useState<any>({ total: 0, count: 0, items: [], active_pulls: [] });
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
    const res = await apiFetch(`/api/models?${params.toString()}`);
    setData(res);
  }, [q, family, fitsMacOnly]);

  useEffect(() => {
    loadModels().catch(() => {});
  }, [loadModels]);

  useEffect(() => {
    const hasPulling = (data.active_pulls || []).some((p: any) => p.pulled_status === "pulling");
    if (!hasPulling) return;
    const timer = setInterval(() => loadModels().catch(() => {}), 1500);
    return () => clearInterval(timer);
  }, [data.active_pulls, loadModels]);

  const localReadyModels = useMemo(
    () => (data.items || []).filter((m: any) => m.pulled_status === "pulled"),
    [data.items]
  );

  const handlePull = async (modelId: string) => {
    setMsg("");
    try {
      await apiFetch("/api/models/pull", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      setMsg(`Started downloading ${modelId}. Watch live gigabyte progress above.`);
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
          : `Paused ${modelId} at ${res.cached_gb} GB cached—click Resume anytime.`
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
      {/* CLEAN HEADER + SEGMENTED TABS */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight">1. Base Models</h1>
          <p className="text-sm text-muted-foreground">
            Select a model already on your Mac, or download trainable weights from Hugging Face.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-border bg-card p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setTab("local")}
            className={`rounded-lg px-4 py-2 text-sm font-semibold transition-colors ${
              tab === "local"
                ? "bg-primary text-primary-foreground"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            On This Mac ({localReadyModels.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("hub")}
            className={`rounded-lg px-4 py-2 text-sm font-semibold transition-colors ${
              tab === "hub"
                ? "bg-primary text-primary-foreground"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            Browse Hugging Face ({data.total})
          </button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-primary/40 bg-primary/10 px-4 py-3 text-sm font-medium">
          {msg}
        </div>
      )}

      {/* ACTIVE DOWNLOADS (ONLY WHEN PRESENT) */}
      {(data.active_pulls || []).length > 0 && (
        <Card className="border-2 border-primary/40">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Active Downloads</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {data.active_pulls.map((p: any) => {
              const pct = Math.round((p.progress || 0) * 1000) / 10;
              const paused =
                p.pulled_status === "paused" ||
                p.pulled_status === "error" ||
                (p.pulled_status === "pulling" && !p.worker_alive);
              return (
                <div key={p.model_id} className="rounded-xl border border-border bg-muted/35 p-4 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-bold text-sm">{p.model_id}</span>
                      <Badge className="ml-2" variant={paused ? "warning" : "default"}>
                        {paused ? "Paused" : "Downloading"}
                      </Badge>
                    </div>
                    <div className="flex gap-2">
                      {paused ? (
                        <Button size="sm" onClick={() => handlePull(p.model_id)}>
                          <Play className="h-3.5 w-3.5" /> Resume ({p.downloaded_gb} GB)
                        </Button>
                      ) : (
                        <Button size="sm" variant="secondary" onClick={() => handlePauseOrCancel(p.model_id, false)}>
                          <Pause className="h-3.5 w-3.5" /> Pause
                        </Button>
                      )}
                      <Button size="sm" variant="outline" onClick={() => handlePauseOrCancel(p.model_id, true)}>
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
                      className={`h-full ${paused ? "bg-amber-500" : "bg-primary"}`}
                      style={{ width: `${Math.max(pct, 3)}%` }}
                    />
                  </div>
                  {p.mac_compat_warning && (
                    <div className="flex items-start gap-2 rounded-lg border border-amber-600/40 bg-amber-500/15 p-2.5 text-xs text-amber-950 dark:text-amber-100">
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

      {/* VIEW A: ON THIS MAC */}
      {tab === "local" ? (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 text-primary" />
              Downloaded &amp; Ready to Train (0 GB Download)
            </CardTitle>
            <CardDescription>
              Pick any local model below to move straight to Step 2 (Datasets) or Specialize Autopilot.
            </CardDescription>
          </CardHeader>
          <CardContent className="p-0">
            {localReadyModels.length === 0 ? (
              <div className="p-8 text-center space-y-3">
                <p className="text-sm text-muted-foreground">No local models downloaded yet.</p>
                <Button onClick={() => setTab("hub")}>Browse Hugging Face Catalog →</Button>
              </div>
            ) : (
              <div className="divide-y divide-border border-t border-border">
                {localReadyModels.map((m: any) => {
                  const selected = selection.modelId === m.id;
                  return (
                    <div
                      key={m.id}
                      className={`flex flex-wrap items-center justify-between gap-4 px-6 py-4 ${
                        selected ? "bg-primary/10" : "hover:bg-muted/40"
                      }`}
                    >
                      <div className="space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-base">{m.id}</span>
                          <Badge variant="success">Ready</Badge>
                          <Badge variant="outline">{m.params_b}B</Badge>
                        </div>
                        <div className="text-xs text-muted-foreground">
                          Local cache: <code>models/{String(m.local_path || "").split("/").pop()}</code>
                        </div>
                      </div>

                      <div className="flex items-center gap-2">
                        <Button
                          onClick={() => {
                            setSelection({ modelId: m.id });
                            router.push("/datasets");
                          }}
                        >
                          Use Model <ArrowRight className="h-4 w-4" />
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>
      ) : (
        /* VIEW B: CLEAN HUGGING FACE TABLE (NO 300-CARD OVERLOAD) */
        <Card>
          <CardHeader className="pb-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Hugging Face Trainable Catalog</CardTitle>
              <Button size="sm" variant="outline" onClick={handleSync} disabled={syncing}>
                <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
                {syncing ? "Syncing..." : "Refresh Catalog"}
              </Button>
            </div>

            <div className="flex flex-wrap gap-2">
              <div className="relative flex-1 min-w-[240px]">
                <Input
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleLiveHfSearch()}
                  placeholder="Search models (e.g. gemma 4, muse glimmer, qwen 3.5)..."
                />
              </div>
              <Button variant="secondary" onClick={handleLiveHfSearch} disabled={searchingHf}>
                <Search className="h-4 w-4" />
                {searchingHf ? "Searching..." : "Search HF Live"}
              </Button>
              <label className="flex items-center gap-2 rounded-lg border border-border bg-muted/40 px-3 text-sm font-medium cursor-pointer">
                <input
                  type="checkbox"
                  checked={fitsMacOnly}
                  onChange={(e) => setFitsMacOnly(e.target.checked)}
                />
                Fits This Mac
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
                      : "border-border bg-muted/30 text-foreground hover:bg-accent"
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
                  <tr className="border-b border-border bg-muted/50 text-left text-xs font-bold uppercase text-muted-foreground">
                    <th className="px-6 py-3">Model</th>
                    <th className="px-4 py-3">Size</th>
                    <th className="px-4 py-3">Where It Trains</th>
                    <th className="px-4 py-3">License</th>
                    <th className="px-6 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {(data.items || []).slice(0, visibleCount).map((m: any) => {
                    const fits = JSON.parse(m.fits_targets_json || "{}");
                    const mem = JSON.parse(m.memory_estimates_json || "{}");
                    const mac = fits["local-mlx"] || {};
                    const cloud = fits["cheapest_cloud"] || {};
                    const plan = planMap[m.id];

                    return (
                      <React.Fragment key={m.id}>
                        <tr className="hover:bg-muted/30">
                          <td className="px-6 py-3.5">
                            <div className="flex items-center gap-2">
                              <span className="font-bold text-foreground">{m.id}</span>
                              {m.gated && (
                                <Badge variant="warning" className="gap-1">
                                  <Lock className="h-3 w-3" /> Gated
                                </Badge>
                              )}
                              <a
                                href={`https://huggingface.co/${m.id}`}
                                target="_blank"
                                rel="noreferrer"
                                className="text-muted-foreground hover:text-primary"
                              >
                                <ExternalLink className="h-3.5 w-3.5" />
                              </a>
                            </div>
                            <button
                              type="button"
                              onClick={() => toggleDetails(m.id)}
                              className="text-xs font-medium text-primary hover:underline mt-0.5"
                            >
                              {expandedId === m.id ? "Hide specs" : "Show RAM & download size"}
                            </button>
                          </td>

                          <td className="px-4 py-3.5 font-mono font-semibold">{m.params_b}B</td>

                          <td className="px-4 py-3.5">
                            {mac.fits_train ? (
                              <Badge variant="success">Local Mac ($0)</Badge>
                            ) : (
                              <Badge variant="secondary">
                                Cloud {cloud.sku} (${Number(cloud.usd_hr || 0).toFixed(2)}/hr)
                              </Badge>
                            )}
                          </td>

                          <td className="px-4 py-3.5 text-xs font-medium">{m.license}</td>

                          <td className="px-6 py-3.5 text-right">
                            {m.pulled_status === "pulled" ? (
                              <Button
                                size="sm"
                                onClick={() => {
                                  setSelection({ modelId: m.id });
                                  router.push("/datasets");
                                }}
                              >
                                <CheckCircle2 className="h-3.5 w-3.5" /> Use
                              </Button>
                            ) : m.pulled_status === "pulling" ? (
                              <Badge>Downloading...</Badge>
                            ) : (
                              <Button size="sm" variant="secondary" onClick={() => handlePull(m.id)}>
                                <Download className="h-3.5 w-3.5" /> Pull
                              </Button>
                            )}
                          </td>
                        </tr>

                        {expandedId === m.id && (
                          <tr className="bg-muted/40 text-xs">
                            <td colSpan={5} className="px-6 py-3 space-y-1">
                              <div>
                                <strong>Memory Required:</strong> 4-bit QLoRA{" "}
                                <strong>{mem.qlora} GB</strong> · 16-bit LoRA{" "}
                                <strong>{mem.lora} GB</strong> · Full FT{" "}
                                <strong>{mem.full} GB</strong>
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

            {(data.items || []).length > visibleCount && (
              <div className="border-t border-border p-4 text-center">
                <Button variant="outline" onClick={() => setVisibleCount((c) => c + 25)}>
                  Show More Models ({data.items.length - visibleCount} remaining)
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
