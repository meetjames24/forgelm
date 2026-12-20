"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Download,
  ExternalLink,
  Globe,
  HardDrive,
  Info,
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

const FAMILY_PILLS = [
  { id: "", label: "All Families" },
  { id: "muse_glimmer", label: "Meta Muse Glimmer (30B)" },
  { id: "gemma_4", label: "Gemma 4" },
  { id: "medgemma", label: "MedGemma" },
  { id: "qwen3", label: "Qwen 3.5 / 3" },
  { id: "llama", label: "Llama 4 / 3.2" },
  { id: "smollm", label: "SmolLM 2 / 3" },
  { id: "deepseek", label: "DeepSeek R1" },
  { id: "mistral", label: "Mistral" },
  { id: "phi", label: "Phi" },
];

function splitRepoId(id: string): { publisher: string; name: string } {
  if (!id.includes("/")) return { publisher: "local", name: id };
  const [publisher, ...rest] = id.split("/");
  return { publisher, name: rest.join("/") };
}

function formatEta(seconds?: number | null): string {
  if (!seconds || seconds <= 0) return "";
  if (seconds < 60) return `~${seconds}s left`;
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return secs > 0 ? `~${mins}m ${secs}s left` : `~${mins}m left`;
}

export default function ModelsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [data, setData] = useState<any>({ total: 0, count: 0, items: [] });
  const [localMacModels, setLocalMacModels] = useState<any[]>([]);
  const [q, setQ] = useState("");
  const [familyFilter, setFamilyFilter] = useState("");
  const [sizeTier, setSizeTier] = useState("all");
  const [commercialOk, setCommercialOk] = useState(false);
  const [fitsMac, setFitsMac] = useState(false);
  const [hideGated, setHideGated] = useState(false);
  const [engine, setEngine] = useState("");

  const [syncing, setSyncing] = useState(false);
  const [searchingLiveHf, setSearchingLiveHf] = useState(false);
  const [pullPlans, setPullPlans] = useState<Record<string, any>>({});
  const [loadingPlanId, setLoadingPlanId] = useState<string>("");
  const [banner, setBanner] = useState<{ kind: "info" | "warn"; text: string } | null>(null);

  const loadModels = useCallback(async () => {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    if (familyFilter) params.set("family", familyFilter);
    if (commercialOk) params.set("commercial_ok", "true");
    if (fitsMac) params.set("fits_mac", "true");
    if (hideGated) params.set("hide_gated", "true");
    if (engine) params.set("engine", engine);
    if (sizeTier === "sub0.5") params.set("max_params_b", "0.55");
    if (sizeTier === "0.5-4") {
      params.set("min_params_b", "0.5");
      params.set("max_params_b", "4.5");
    }
    if (sizeTier === "4-12") {
      params.set("min_params_b", "4.5");
      params.set("max_params_b", "13.0");
    }
    if (sizeTier === "12+") params.set("min_params_b", "13.0");
    params.set("limit", "300");

    const res = await apiFetch(`/api/models?${params.toString()}`);
    setData(res);
  }, [q, familyFilter, sizeTier, commercialOk, fitsMac, hideGated, engine]);

  useEffect(() => {
    loadModels().catch(() => {});
    apiFetch("/api/models/local-mac").then(setLocalMacModels).catch(() => {});
  }, [loadModels]);

  useEffect(() => {
    const hasPulling =
      (data.active_pulls || []).some((p: any) => p.pulled_status === "pulling") ||
      (data.items || []).some((m: any) => m.pulled_status === "pulling");
    if (!hasPulling) return;
    const timer = setInterval(() => {
      loadModels().catch(() => {});
    }, 1500);
    return () => clearInterval(timer);
  }, [data.active_pulls, data.items, loadModels]);

  const handleSync = async () => {
    setSyncing(true);
    setBanner({
      kind: "info",
      text: "Syncing trainable architectures & latest models (Gemma 4, MedGemma, Qwen 3.5, Llama 4, SmolLM...) from Hugging Face Hub...",
    });
    try {
      const res = await apiFetch("/api/models/sync", { method: "POST" });
      await loadModels();
      const mac = await apiFetch("/api/models/local-mac");
      setLocalMacModels(mac);
      setBanner({
        kind: "info",
        text: `Synced ${res.synced_count} trainable Hugging Face models + discovered ${res.local_mac_models || 0} local Mac models.`,
      });
    } catch (e: any) {
      setBanner({ kind: "warn", text: e.message || "Sync failed" });
    } finally {
      setSyncing(false);
    }
  };

  const handleLiveHfSearch = async () => {
    const term = q.trim() || familyFilter.replace("_", "-");
    if (!term) return;
    setSearchingLiveHf(true);
    setBanner({
      kind: "info",
      text: `Querying Hugging Face Hub live for "${term}" and calculating M1 memory fit...`,
    });
    try {
      const res = await apiFetch(`/api/models/search-hf?q=${encodeURIComponent(term)}&limit=25`);
      await loadModels();
      setBanner({
        kind: "info",
        text: `Found & indexed ${res.count} trainable "${res.query}" models directly from Hugging Face Hub.`,
      });
    } catch (e: any) {
      setBanner({ kind: "warn", text: e.message });
    } finally {
      setSearchingLiveHf(false);
    }
  };

  const handleInspectPlan = async (modelId: string) => {
    if (pullPlans[modelId]) {
      const copy = { ...pullPlans };
      delete copy[modelId];
      setPullPlans(copy);
      return;
    }
    setLoadingPlanId(modelId);
    try {
      const plan = await apiFetch(`/api/models/pull-plan?model_id=${encodeURIComponent(modelId)}`);
      setPullPlans((prev) => ({ ...prev, [modelId]: plan }));
    } catch (e: any) {
      setBanner({ kind: "warn", text: e.message });
    } finally {
      setLoadingPlanId("");
    }
  };

  const handleConfirmPull = async (modelId: string) => {
    setBanner(null);
    try {
      await apiFetch("/api/models/pull", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      setSelection({ modelId });
      setBanner({
        kind: "info",
        text: `Downloading ${modelId} from https://huggingface.co/${modelId} (resumes automatically from any cached bytes). Watch live GB & MB/s progress below!`,
      });
      await loadModels();
    } catch (e: any) {
      setBanner({ kind: "warn", text: e.message || `Failed pulling ${modelId}` });
    }
  };

  const handlePauseOrCancel = async (modelId: string, deletePartial: boolean) => {
    try {
      const res = await apiFetch("/api/models/pull/cancel", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId, delete_partial: deletePartial }),
      });
      setBanner({
        kind: "info",
        text: deletePartial
          ? `Cancelled ${modelId} and cleared partial cache.`
          : `Paused ${modelId} at ${res.cached_gb} GB cached on disk—click Resume anytime to pick up right where it left off.`,
      });
      await loadModels();
    } catch (e: any) {
      setBanner({ kind: "warn", text: e.message });
    }
  };

  const selectAndProceed = (modelId: string) => {
    setSelection({ modelId });
    router.push("/datasets");
  };

  const readyPulledModels = useMemo(
    () => (data.items || []).filter((m: any) => m.pulled_status === "pulled"),
    [data.items]
  );

  const ggufOnlyMacModels = useMemo(
    () => localMacModels.filter((m) => !m.trainable),
    [localMacModels]
  );

  return (
    <div className="space-y-6">
      {/* Step 1 Clear Orientation Card */}
      <div className="rounded-xl border border-primary/30 bg-primary/5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-xs font-bold uppercase tracking-wider text-primary">
              Models · Local Mac &amp; Hugging Face Hub
            </div>
            <h1 className="text-xl font-bold tracking-tight">
              Pick a Model Already on Your Mac or Pull from Hugging Face Hub
            </h1>
            <p className="text-xs text-muted-foreground max-w-3xl">
              To fine-tune a model, ForgeLM needs trainable <strong>Safetensors / MLX</strong> weights. Models already on your Mac need <strong>0 GB download</strong>; any other model pulls directly from{" "}
              <code>huggingface.co/&lt;publisher&gt;/&lt;model&gt;</code> into your shared local cache (<code>~/.cache/huggingface/hub</code>).
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant="outline">{data.total} trainable indexed</Badge>
            <Button onClick={handleSync} disabled={syncing} size="sm" variant="secondary">
              <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
              {syncing ? "Syncing HF Hub..." : "Sync Catalog"}
            </Button>
          </div>
        </div>
      </div>

      {banner && (
        <div
          className={`flex items-start gap-3 rounded-lg border p-3.5 text-xs ${
            banner.kind === "warn"
              ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
              : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
          }`}
        >
          {banner.kind === "warn" ? (
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
          ) : (
            <Info className="h-4 w-4 shrink-0 text-emerald-400 mt-0.5" />
          )}
          <div>{banner.text}</div>
        </div>
      )}

      {/* ACTIVE & PAUSED DOWNLOADS PANEL (Byte-Accurate GB, MB/s, ETA, Pause/Resume) */}
      {(data.active_pulls || []).length > 0 && (
        <Card className="border-primary/50 bg-primary/5">
          <CardHeader className="pb-2.5">
            <CardTitle className="text-sm flex items-center gap-2">
              <Download className="h-4 w-4 text-primary" />
              Active &amp; Resumable Hugging Face Downloads ({data.active_pulls.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {data.active_pulls.map((p: any) => {
              const pct = Math.round((p.progress || 0) * 1000) / 10;
              const isPausedOrStalled =
                p.pulled_status === "paused" ||
                p.pulled_status === "error" ||
                (p.pulled_status === "pulling" && !p.worker_alive);
              return (
                <div
                  key={p.model_id}
                  className="rounded-xl border border-border bg-card p-3.5 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-sm text-foreground">{p.model_id}</span>
                        <Badge variant={isPausedOrStalled ? "warning" : "default"}>
                          {p.pulled_status === "paused"
                            ? "Paused (Cache Saved)"
                            : p.pulled_status === "error"
                            ? "Error"
                            : !p.worker_alive
                            ? "Interrupted — Ready to Resume"
                            : "Downloading Live"}
                        </Badge>
                      </div>
                      <div className="mt-0.5 text-[11px] text-muted-foreground">
                        {p.current_file
                          ? `File ${p.file_index || 1}/${p.total_files || "?"}: ${p.current_file}`
                          : "Connecting to Hugging Face CDN..."}
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      {isPausedOrStalled ? (
                        <Button size="sm" onClick={() => handleConfirmPull(p.model_id)}>
                          <Play className="h-3.5 w-3.5" /> Resume ({p.downloaded_gb} GB cached)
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
                        title="Cancel download and delete partial cache"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Cancel
                      </Button>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center justify-between font-mono text-[11px]">
                      <span>
                        <strong>{p.downloaded_gb} GB</strong> / {p.total_gb} GB ({pct}%)
                      </span>
                      <span className="text-primary font-semibold">
                        {p.speed_mb_s > 0 ? `${p.speed_mb_s} MB/s` : isPausedOrStalled ? "Paused" : "Measuring speed..."}
                        {p.eta_seconds ? ` · ${formatEta(p.eta_seconds)}` : ""}
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                      <div
                        className={`h-full transition-all duration-500 ${
                          isPausedOrStalled ? "bg-amber-400" : "bg-primary"
                        }`}
                        style={{ width: `${Math.max(pct, 2)}%` }}
                      />
                    </div>
                  </div>

                  {p.mac_compat_warning && (
                    <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
                      <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                      <div>{p.mac_compat_warning}</div>
                    </div>
                  )}
                  {p.pull_error && (
                    <div className="text-[11px] text-red-400">{p.pull_error}</div>
                  )}
                </div>
              );
            })}
          </CardContent>
        </Card>
      )}

      {/* SECTION A: ALREADY ON YOUR MAC (0 GB Download!) */}
      <Card className="border-emerald-500/30">
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <HardDrive className="h-4 w-4 text-emerald-400" />
            Ready on Your Mac Right Now ({readyPulledModels.length} trainable · 0 GB download)
          </CardTitle>
          <CardDescription>
            Already stored on your local SSD (from Hugging Face cache or <code>~/.lmstudio/models</code>). Click{" "}
            <strong>Use This Model → Step 2</strong> to start training immediately.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {readyPulledModels.length === 0 ? (
            <div className="text-xs text-muted-foreground">
              No trainable models pulled yet. Pick any model from Hugging Face below (e.g. Gemma 4 E2B/E4B or SmolLM2-135M) to pull it.
            </div>
          ) : (
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {readyPulledModels.map((m: any) => {
                const { publisher, name } = splitRepoId(m.id);
                const isSelected = selection.modelId === m.id;
                const isLocalLms = m.license === "local-lmstudio";
                return (
                  <div
                    key={m.id}
                    className={`flex flex-col justify-between rounded-xl border p-3.5 text-xs ${
                      isSelected
                        ? "border-primary bg-primary/10"
                        : "border-border bg-card"
                    }`}
                  >
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <Badge variant="success">Ready on Disk</Badge>
                        <span className="font-mono text-muted-foreground">{m.params_b}B params</span>
                      </div>
                      <div className="text-sm font-bold text-foreground">{name}</div>
                      <div className="text-[11px] text-muted-foreground">
                        Publisher: <strong>{publisher}</strong> · Source:{" "}
                        {isLocalLms
                          ? "Local LM Studio (~/.lmstudio/models)"
                          : `Hugging Face (${m.id})`}
                      </div>
                      <div className="rounded bg-secondary/50 px-2 py-1 font-mono text-[10px] text-muted-foreground truncate" title={m.local_path}>
                        Local Cache: models/{String(m.local_path || "").split("/").pop()}
                      </div>
                    </div>
                    <Button
                      size="sm"
                      className="mt-3 w-full"
                      onClick={() => selectAndProceed(m.id)}
                    >
                      Use This Model → Step 2: Pick Dataset <ArrowRight className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                );
              })}
            </div>
          )}

          {ggufOnlyMacModels.length > 0 && (
            <div className="rounded-lg border border-border bg-secondary/30 p-3 text-xs">
              <div className="font-semibold text-muted-foreground mb-1">
                Also detected in your LM Studio folder (GGUF inference-only — cannot be fine-tuned directly; pick a Safetensors version below to train):
              </div>
              <div className="flex flex-wrap gap-2">
                {ggufOnlyMacModels.map((g) => (
                  <Badge key={g.id} variant="secondary">
                    {g.id} ({g.size_gb} GB · GGUF)
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* SECTION B: BROWSE & PULL FROM HUGGING FACE HUB */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Globe className="h-4 w-4 text-primary" />
            Browse &amp; Pull Trainable Models from Hugging Face Hub
          </CardTitle>
          <CardDescription>
            Click a family pill (like <strong>Gemma 4</strong> or <strong>MedGemma</strong>) or search any Hugging Face repo name
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Quick Family Filter Pills */}
          <div className="flex flex-wrap gap-1.5">
            {FAMILY_PILLS.map((pill) => (
              <button
                key={pill.id || "all"}
                onClick={() => setFamilyFilter(pill.id)}
                className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                  familyFilter === pill.id
                    ? "bg-primary text-primary-foreground"
                    : "bg-secondary text-muted-foreground hover:text-foreground"
                }`}
              >
                {pill.label}
              </button>
            ))}
          </div>

          {/* Search & Filter Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex flex-1 min-w-[260px] max-w-md gap-2">
              <Input
                placeholder="Type model name (e.g. gemma 4, medgemma, qwen 3.5, llama 3.2)..."
                value={q}
                onChange={(e) => setQ(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleLiveHfSearch();
                }}
              />
              <Button
                size="sm"
                variant="secondary"
                onClick={handleLiveHfSearch}
                disabled={searchingLiveHf || (!q.trim() && !familyFilter)}
                title="Query huggingface.co live for matching trainable models"
              >
                <Search className="h-3.5 w-3.5" />
                {searchingLiveHf ? "Searching HF..." : "Search HF Live"}
              </Button>
            </div>

            <select
              value={sizeTier}
              onChange={(e) => setSizeTier(e.target.value)}
              className="h-9 rounded-md border border-input bg-background px-3 text-xs"
            >
              <option value="all">All Parameter Sizes</option>
              <option value="sub0.5">Tiny (&lt; 0.5B — super fast on M1)</option>
              <option value="0.5-4">Small (0.5B – 4B — fits M1 LoRA/QLoRA)</option>
              <option value="4-12">Medium (4B – 12B — M1 4-bit QLoRA / Cloud L4)</option>
              <option value="12+">Large (12B+ — Cloud GPU via SkyPilot)</option>
            </select>

            <select
              value={engine}
              onChange={(e) => setEngine(e.target.value)}
              className="h-9 rounded-md border border-input bg-background px-3 text-xs"
            >
              <option value="">All Engines</option>
              <option value="mlx">Apple Silicon (mlx-tune / mlx-lm)</option>
              <option value="unsloth">Unsloth (1x Cloud GPU)</option>
              <option value="llama-factory">LLaMA-Factory (Multi-GPU)</option>
              <option value="litgpt">LitGPT</option>
            </select>

            <label className="flex items-center gap-1.5 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={fitsMac}
                onChange={(e) => setFitsMac(e.target.checked)}
              />
              Fits my M1 Mac (16 GB)
            </label>
            <label className="flex items-center gap-1.5 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={commercialOk}
                onChange={(e) => setCommercialOk(e.target.checked)}
              />
              Commercial-OK
            </label>
            <label className="flex items-center gap-1.5 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={hideGated}
                onChange={(e) => setHideGated(e.target.checked)}
              />
              Hide Gated
            </label>
          </div>
        </CardContent>
      </Card>

      {/* Models Grid with Crystal-Clear Provenance */}
      {data.items.length === 0 ? (
        <Card>
          <CardContent className="py-8 text-center space-y-3 text-sm">
            <div className="text-muted-foreground">
              No models in the local index matched <strong>&quot;{q || familyFilter}&quot;</strong> yet.
            </div>
            {(q.trim() || familyFilter) && (
              <Button onClick={handleLiveHfSearch} disabled={searchingLiveHf}>
                <Search className="h-4 w-4" /> Search Hugging Face Hub Live for &quot;{q || familyFilter}&quot;
              </Button>
            )}
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {(data.items || []).map((m: any) => {
            const { publisher, name } = splitRepoId(m.id);
            const tags: string[] = JSON.parse(m.tags_json || "[]");
            const engines: string[] = JSON.parse(m.supported_engines_json || "[]");
            const mem = JSON.parse(m.memory_estimates_json || "{}");
            const fits = JSON.parse(m.fits_targets_json || "{}");
            const mac = fits.local_mlx || {};
            const cloud = fits.cloud_skypilot || {};
            const plan = pullPlans[m.id];
            const isLocalLms = m.license === "local-lmstudio";
            const hfUrl = `https://huggingface.co/${m.id}`;

            return (
              <Card key={m.id} className="flex flex-col justify-between">
                <CardHeader className="pb-2">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                        <span className="font-semibold text-primary">{publisher}</span>
                        <span>·</span>
                        <span>{isLocalLms ? "Local LM Studio" : "Hugging Face Hub"}</span>
                        {!isLocalLms && (
                          <a
                            href={hfUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center text-muted-foreground hover:text-primary"
                            title={`Open ${hfUrl}`}
                          >
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        )}
                      </div>
                      <CardTitle className="mt-0.5 text-base font-bold truncate" title={m.id}>
                        {name}
                      </CardTitle>
                      <CardDescription className="mt-0.5 font-mono text-[11px]">
                        Repo: {m.id}
                      </CardDescription>
                    </div>
                    <div className="flex flex-col items-end gap-1 shrink-0">
                      <Badge variant="outline">{m.params_b}B</Badge>
                      {m.gated && (
                        <Badge variant="warning" className="gap-1">
                          <Lock className="h-3 w-3" /> Gated
                        </Badge>
                      )}
                    </div>
                  </div>
                </CardHeader>

                <CardContent className="space-y-3 text-xs">
                  <div className="flex flex-wrap gap-1">
                    {m.is_starter && <Badge variant="success">Starter {m.starter_tier}</Badge>}
                    {tags.map((t) => (
                      <Badge key={t} variant="outline">
                        {t}
                      </Badge>
                    ))}
                    <Badge variant={m.commercial_ok ? "success" : "secondary"}>{m.license}</Badge>
                    {engines.map((e) => (
                      <Badge key={e} variant="secondary">
                        {e}
                      </Badge>
                    ))}
                  </div>

                  {/* Plain-English Hardware Fit & Cost Box */}
                  <div className="rounded-lg border border-border/60 bg-secondary/40 p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-muted-foreground">On Your M1 Mac (16 GB):</span>
                      <span className={mac.fits_train ? "text-emerald-300 font-semibold" : "text-amber-300"}>
                        {mac.fits_train
                          ? `✓ Trains (${(mac.methods || []).filter((x: string) => x !== "inference").join(", ")})`
                          : mac.fits_inference
                          ? "Chat/Eval only (train on Cloud)"
                          : "Needs Cloud GPU"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-muted-foreground">On Cloud GPU (SkyPilot):</span>
                      <span className="font-medium text-foreground">
                        {cloud.sku} · ${Number(cloud.usd_hr || 0).toFixed(2)}/hr
                      </span>
                    </div>
                    <div className="text-[11px] text-muted-foreground">
                      RAM needed — 4-bit QLoRA: <strong>{mem.qlora} GB</strong> · 16-bit LoRA:{" "}
                      <strong>{mem.lora} GB</strong> · {m.downloads.toLocaleString()} HF downloads
                    </div>
                  </div>

                  {/* Inline Pull Provenance & File Plan Preview */}
                  {plan && (
                    <div className="rounded-lg border border-primary/40 bg-primary/5 p-3 space-y-2">
                      <div className="font-semibold text-primary">
                        Download Plan from Hugging Face
                      </div>
                      <div className="space-y-1 text-[11px]">
                        <div>
                          <span className="text-muted-foreground">Pulling from:</span>{" "}
                          <a
                            href={plan.source_url}
                            target="_blank"
                            rel="noreferrer"
                            className="underline font-mono text-foreground"
                          >
                            {plan.source_url}
                          </a>
                        </div>
                        <div>
                          <span className="text-muted-foreground">Saving into:</span>{" "}
                          <code>{plan.cache_location}</code> (linked in <code>models/</code>)
                        </div>
                        {plan.ready ? (
                          <div className="space-y-1">
                            <div>
                              <span className="text-muted-foreground">Download size:</span>{" "}
                              <strong>
                                {plan.total_gb} GB ({plan.file_count} files)
                              </strong>{" "}
                              {plan.cached_gb > 0 ? `· ${plan.cached_gb} GB already cached ` : ""}
                              · Free disk: <strong>{plan.free_disk_gb} GB</strong>
                            </div>
                            {plan.mac_compat_warning && (
                              <div className="rounded border border-amber-500/40 bg-amber-500/10 p-2 text-amber-200">
                                {plan.mac_compat_warning}
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="text-amber-300 font-medium">
                            {plan.gate_notice || plan.error}
                          </div>
                        )}
                      </div>
                      {plan.ready && (
                        <Button
                          size="sm"
                          className="w-full"
                          onClick={() => handleConfirmPull(m.id)}
                        >
                          <Download className="h-3.5 w-3.5" /> Confirm Pull ({plan.total_gb} GB from HF)
                        </Button>
                      )}
                    </div>
                  )}

                  {/* Primary Action Button */}
                  <div>
                    {m.pulled_status === "pulled" ? (
                      <Button
                        size="sm"
                        className="w-full"
                        onClick={() => selectAndProceed(m.id)}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" /> Use Model → Step 2: Pick Dataset
                      </Button>
                    ) : m.pulled_status === "pulling" || m.pulled_status === "paused" ? (
                      (() => {
                        const telem = data.pull_telemetry?.[m.id];
                        const pct = Math.round(((telem?.progress ?? m.pull_progress ?? 0) * 1000)) / 10;
                        const stalled = m.pulled_status === "paused" || (telem && !telem.worker_alive);
                        return (
                          <div className="space-y-2 rounded-lg border border-primary/40 bg-primary/10 p-2.5">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-semibold text-primary">
                                {stalled
                                  ? `Paused (${telem?.downloaded_gb ?? 0} / ${telem?.total_gb ?? "?"} GB)`
                                  : telem?.downloaded_gb !== undefined
                                  ? `${telem.downloaded_gb} / ${telem.total_gb} GB${telem.speed_mb_s ? ` · ${telem.speed_mb_s} MB/s` : ""}`
                                  : `Pulling ${m.id}`}
                              </span>
                              <span className="font-mono font-bold">{pct}%</span>
                            </div>
                            <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                              <div
                                className={`h-full transition-all ${stalled ? "bg-amber-400" : "bg-primary"}`}
                                style={{ width: `${Math.max(pct, 3)}%` }}
                              />
                            </div>
                            <div className="flex gap-1.5">
                              {stalled ? (
                                <Button
                                  size="sm"
                                  className="flex-1 h-7 text-[11px]"
                                  onClick={() => handleConfirmPull(m.id)}
                                >
                                  <Play className="h-3 w-3" /> Resume Pull
                                </Button>
                              ) : (
                                <Button
                                  size="sm"
                                  variant="secondary"
                                  className="flex-1 h-7 text-[11px]"
                                  onClick={() => handlePauseOrCancel(m.id, false)}
                                >
                                  <Pause className="h-3 w-3" /> Pause
                                </Button>
                              )}
                              <Button
                                size="sm"
                                variant="outline"
                                className="h-7 text-[11px]"
                                onClick={() => handlePauseOrCancel(m.id, true)}
                              >
                                Cancel
                              </Button>
                            </div>
                          </div>
                        );
                      })()
                    ) : (
                      <div className="flex gap-2">
                        <Button
                          size="sm"
                          variant="outline"
                          className="flex-1"
                          onClick={() => handleInspectPlan(m.id)}
                          disabled={loadingPlanId === m.id}
                        >
                          <Info className="h-3.5 w-3.5" />
                          {loadingPlanId === m.id
                            ? "Checking HF..."
                            : plan
                            ? "Hide Plan"
                            : "Inspect Size & Source"}
                        </Button>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => handleConfirmPull(m.id)}
                        >
                          <Download className="h-3.5 w-3.5" /> Pull
                        </Button>
                      </div>
                    )}
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
