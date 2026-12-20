"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  ArrowRightLeft,
  CheckCircle2,
  Download,
  ExternalLink,
  Eye,
  FolderUp,
  Globe,
  HardDrive,
  Loader2,
  Search,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const FORMATS = ["raw_text", "alpaca", "chatml", "sharegpt", "preference", "grpo"];

const FORMAT_LABELS: Record<string, string> = {
  chatml: "ChatML (Multi-turn user/assistant messages · Best for Chat & SFT)",
  sharegpt: "ShareGPT (Multi-turn conversations · Best for Chat & SFT)",
  alpaca: "Alpaca (Instruction + Input → Output · Best for Task/Q&A SFT)",
  preference: "Preference Pairs (Prompt + Chosen vs Rejected · Best for DPO / ORPO)",
  grpo: "GRPO Prompts + Ground Truth (Best for RL / Reasoning)",
  raw_text: "Raw Text Passages (Best for Scratch Pretrain & Domain CPT)",
};

const DATASET_CATEGORIES = [
  { id: "featured", label: "Featured (Popular)" },
  { id: "chat", label: "General Chat & Instruct" },
  { id: "coding", label: "Coding & Tool Use" },
  { id: "math_reasoning", label: "Math & Reasoning" },
  { id: "preference_dpo", label: "Preference / DPO" },
  { id: "uncensored_creative", label: "Uncensored & Roleplay" },
  { id: "pretrain_text", label: "Pretrain & Raw Text" },
  { id: "science_medical", label: "Science & Biomedical" },
];

const ROW_PRESETS = [
  { value: "250", label: "250 rows (Fast 1-min test)" },
  { value: "1000", label: "1,000 rows (Quick fine-tune)" },
  { value: "5000", label: "5,000 rows (Standard run)" },
  { value: "20000", label: "20,000 rows (Deep training)" },
];

export default function DatasetsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [localDatasets, setLocalDatasets] = useState<any[]>([]);
  const [localPreviews, setLocalPreviews] = useState<Record<string, any[]>>({});

  const [category, setCategory] = useState("featured");
  const [hfQuery, setHfQuery] = useState("");
  const [directRepoUrl, setDirectRepoUrl] = useState("");
  const [hfCatalog, setHfCatalog] = useState<any[]>([]);
  const [loadingCatalog, setLoadingCatalog] = useState(false);

  const [maxRows, setMaxRows] = useState("1000");
  const [targetFormat, setTargetFormat] = useState("");
  const [hfInspections, setHfInspections] = useState<Record<string, any>>({});
  const [inspectingId, setInspectingId] = useState<string>("");
  const [pullingId, setPullingId] = useState<string>("");

  const [localPath, setLocalPath] = useState("");
  const [uploadFiles, setUploadFiles] = useState<FileList | null>(null);
  const [uploadName, setUploadName] = useState("");
  const [busyLocal, setBusyLocal] = useState(false);
  const [msg, setMsg] = useState("");

  const reloadLocal = async () => {
    const res = await apiFetch("/api/datasets");
    setLocalDatasets(res);
  };

  const loadHfCatalog = useCallback(async (cat: string, query: string) => {
    setLoadingCatalog(true);
    try {
      const params = new URLSearchParams();
      params.set("category", cat);
      if (query.trim()) params.set("q", query.trim());
      params.set("limit", "24");
      const res = await apiFetch(`/api/datasets/search-hf?${params.toString()}`);
      setHfCatalog(res);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setLoadingCatalog(false);
    }
  }, []);

  useEffect(() => {
    reloadLocal().catch(() => {});
  }, []);

  useEffect(() => {
    loadHfCatalog(category, "").catch(() => {});
  }, [category, loadHfCatalog]);

  const handleSearchSubmit = () => {
    loadHfCatalog(category, hfQuery);
  };

  const toggleLocalPreview = async (datasetId: string) => {
    if (localPreviews[datasetId]) {
      const next = { ...localPreviews };
      delete next[datasetId];
      setLocalPreviews(next);
      return;
    }
    try {
      const res = await apiFetch(`/api/datasets/${datasetId}`);
      setLocalPreviews((prev) => ({ ...prev, [datasetId]: res.preview || [] }));
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const toggleInspectHf = async (repoId: string) => {
    if (hfInspections[repoId]) {
      const next = { ...hfInspections };
      delete next[repoId];
      setHfInspections(next);
      return;
    }
    setInspectingId(repoId);
    try {
      const info = await apiFetch(`/api/datasets/inspect-hf?repo_id=${encodeURIComponent(repoId)}`);
      setHfInspections((prev) => ({
        ...prev,
        [repoId]: {
          ...info,
          selectedConfig: info.recommended_config,
          selectedSplit: info.recommended_split,
        },
      }));
    } catch (e: any) {
      setMsg(`Preview failed for ${repoId}: ${e.message}`);
    } finally {
      setInspectingId("");
    }
  };

  const importHf = async (repoId: string, overrideConfig?: string, overrideSplit?: string) => {
    const cleanRef = repoId.trim();
    if (!cleanRef) return;
    setPullingId(cleanRef);
    setMsg(`Pulling ${maxRows} rows from Hugging Face (${cleanRef}), tokenizing, and checking benchmark overlap...`);
    try {
      const inspected = hfInspections[cleanRef];
      const ds = await apiFetch("/api/datasets/import-hf", {
        method: "POST",
        body: JSON.stringify({
          repo_id: cleanRef,
          subset: overrideConfig || inspected?.selectedConfig || null,
          split: overrideSplit || inspected?.selectedSplit || "train",
          max_rows: parseInt(maxRows, 10) || 1000,
          target_format: targetFormat || null,
          tokenizer_id: selection.modelId || "HuggingFaceTB/SmolLM2-135M",
        }),
      });
      setSelection({ datasetId: ds.id, datasetName: ds.name });
      setDirectRepoUrl("");
      setMsg(
        `Pulled "${ds.name}" (${ds.train_rows} train / ${ds.val_rows} val rows · format: ${ds.format}). Click "Use Dataset → Step 3" above!`
      );
      await reloadLocal();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setPullingId("");
    }
  };

  const importLocal = async () => {
    if (!localPath.trim()) return;
    setBusyLocal(true);
    try {
      const ds = await apiFetch("/api/datasets/import-local", {
        method: "POST",
        body: JSON.stringify({
          path: localPath.trim(),
          target_format: targetFormat || null,
          tokenizer_id: selection.modelId || "HuggingFaceTB/SmolLM2-135M",
        }),
      });
      setSelection({ datasetId: ds.id, datasetName: ds.name });
      setMsg(`Imported local dataset "${ds.name}" (${ds.row_count} rows).`);
      await reloadLocal();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusyLocal(false);
    }
  };

  const handleUpload = async () => {
    if (!uploadFiles || uploadFiles.length === 0) return;
    setBusyLocal(true);
    try {
      const fd = new FormData();
      Array.from(uploadFiles).forEach((f) => fd.append("files", f));
      fd.append("name", uploadName || uploadFiles[0].name);
      if (targetFormat) fd.append("target_format", targetFormat);
      const res = await fetch("/api/datasets/upload", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      const ds = await res.json();
      setSelection({ datasetId: ds.id, datasetName: ds.name });
      setMsg(`Uploaded "${ds.name}" (${ds.row_count} rows).`);
      await reloadLocal();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusyLocal(false);
    }
  };

  const convertDataset = async (id: string, fmt: string) => {
    setBusyLocal(true);
    try {
      const ds = await apiFetch(`/api/datasets/${id}/convert`, {
        method: "POST",
        body: JSON.stringify({ target_format: fmt }),
      });
      setSelection({ datasetId: ds.id, datasetName: ds.name });
      setMsg(`Converted dataset into ${fmt} format (${ds.name}).`);
      await reloadLocal();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusyLocal(false);
    }
  };

  const toggleOverride = async (id: string, override: boolean) => {
    await apiFetch(`/api/datasets/${id}/override-contamination`, {
      method: "POST",
      body: JSON.stringify({ override }),
    });
    await reloadLocal();
  };

  const selectAndContinue = (d: any) => {
    setSelection({ datasetId: d.id, datasetName: d.name });
    router.push("/recipes");
  };

  return (
    <div className="space-y-6">
      {/* Step 2 Clear Orientation Header */}
      <div className="rounded-xl border border-primary/30 bg-primary/5 p-4">
        <div className="text-xs font-bold uppercase tracking-wider text-primary">
          Datasets · Browse, Preview &amp; Import Training Data
        </div>
        <h1 className="mt-1 text-xl font-bold tracking-tight">
          Pull Any Dataset from Hugging Face Hub or Use Local Files for{" "}
          <span className="text-primary">{selection.modelId || "Your Model"}</span>
        </h1>
        <p className="mt-1 text-xs text-muted-foreground max-w-3xl">
          Browse general chat, coding, math/reasoning, DPO preference, uncensored/roleplay, pretraining, or science datasets below—or paste{" "}
          <strong>any</strong> <code>huggingface.co/datasets/org/name</code> URL to pull it straight in. Every imported dataset is auto-detected, split into Train/Val, checked for PII, and verified against benchmark leaks.
        </p>
      </div>

      {msg && (
        <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-2.5 text-xs">
          {msg}
        </div>
      )}

      {/* SECTION A: YOUR IMPORTED DATASETS ON DISK */}
      <Card className="border-emerald-500/30">
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <HardDrive className="h-4 w-4 text-emerald-400" />
            Ready on Your Mac ({localDatasets.length} imported)
          </CardTitle>
          <CardDescription>
            Click <strong>Preview Sample Rows</strong> to inspect what&apos;s inside, or click{" "}
            <strong>Use Dataset → Step 3: Build Recipe</strong> to train on it.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          {localDatasets.length === 0 ? (
            <div className="text-xs text-muted-foreground">
              No datasets pulled yet. Pick any Hugging Face dataset from the catalog below!
            </div>
          ) : (
            localDatasets.map((d) => {
              const tok = JSON.parse(d.token_stats_json || "{}");
              const pii = JSON.parse(d.pii_summary_json || "{}");
              const isBlocked = d.contamination_blocked && !d.contamination_override;
              const isSelected = selection.datasetId === d.id;
              const previewRows = localPreviews[d.id];
              const hfUrl =
                d.source_type === "hf"
                  ? `https://huggingface.co/datasets/${d.source_ref}`
                  : null;

              return (
                <div
                  key={d.id}
                  className={`rounded-xl border p-4 space-y-3 text-xs ${
                    isBlocked
                      ? "border-red-500/40 bg-red-500/5"
                      : isSelected
                      ? "border-primary bg-primary/10"
                      : "border-border bg-card"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-bold text-foreground">{d.name}</span>
                        <Badge variant="outline">{d.format}</Badge>
                        {isBlocked ? (
                          <Badge variant="destructive" className="gap-1">
                            <ShieldAlert className="h-3 w-3" /> Benchmark Leak Blocked (
                            {(d.contamination_max_overlap * 100).toFixed(1)}%)
                          </Badge>
                        ) : (
                          <Badge variant="success" className="gap-1">
                            <ShieldCheck className="h-3 w-3" /> Clean (
                            {(d.contamination_max_overlap * 100).toFixed(1)}% overlap)
                          </Badge>
                        )}
                      </div>
                      <div className="text-muted-foreground">
                        {FORMAT_LABELS[d.format] || d.format}
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                        <span>
                          Source:{" "}
                          <strong>
                            {d.source_type === "hf"
                              ? `Hugging Face (${d.source_ref})`
                              : `Local (${d.source_ref})`}
                          </strong>
                        </span>
                        {hfUrl && (
                          <a
                            href={hfUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-primary hover:underline"
                          >
                            View on HF <ExternalLink className="h-3 w-3" />
                          </a>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => toggleLocalPreview(d.id)}
                      >
                        <Eye className="h-3.5 w-3.5" />
                        {previewRows ? "Hide Rows" : "Preview Sample Rows"}
                      </Button>
                      <Button
                        size="sm"
                        disabled={isBlocked}
                        onClick={() => selectAndContinue(d)}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" /> Use Dataset → Step 3: Build Recipe{" "}
                        <ArrowRight className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </div>

                  <div className="grid gap-2 md:grid-cols-4 rounded-lg bg-secondary/40 p-2.5">
                    <div>
                      <span className="text-muted-foreground">Split:</span>{" "}
                      <strong>{d.train_rows.toLocaleString()} train</strong> /{" "}
                      <strong>{d.val_rows.toLocaleString()} val</strong>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Tokens:</span>{" "}
                      <strong>{Number(tok.total_tokens || 0).toLocaleString()}</strong> (avg{" "}
                      {tok.mean_tokens}/row)
                    </div>
                    <div>
                      <span className="text-muted-foreground">Quality:</span>{" "}
                      {d.duplicate_count} dups · {d.malformed_count} malformed removed
                    </div>
                    <div>
                      <span className="text-muted-foreground">PII Scan:</span>{" "}
                      {d.pii_flagged_count} flagged (email:{pii.email || 0}, phone:{pii.phone || 0})
                    </div>
                  </div>

                  {previewRows && (
                    <div className="rounded-lg border border-border bg-zinc-950 p-3 space-y-2">
                      <div className="text-[11px] font-semibold text-primary">
                        First {previewRows.length} Training Rows in {d.name}:
                      </div>
                      {previewRows.map((row, i) => (
                        <pre
                          key={i}
                          className="overflow-x-auto rounded bg-zinc-900/90 p-2 font-mono text-[11px] text-zinc-200 whitespace-pre-wrap"
                        >
                          {JSON.stringify(row, null, 2)}
                        </pre>
                      ))}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <ArrowRightLeft className="h-3.5 w-3.5 text-muted-foreground" />
                      <span className="text-muted-foreground">Auto-convert schema to:</span>
                      {FORMATS.filter((f) => f !== d.format).map((f) => (
                        <Button
                          key={f}
                          size="sm"
                          variant="outline"
                          className="h-6 px-2 text-[11px]"
                          onClick={() => convertDataset(d.id, f)}
                        >
                          {f}
                        </Button>
                      ))}
                    </div>
                    {d.contamination_blocked && (
                      <Button
                        size="sm"
                        variant={d.contamination_override ? "secondary" : "destructive"}
                        className="h-7 text-xs"
                        onClick={() => toggleOverride(d.id, !d.contamination_override)}
                      >
                        {d.contamination_override ? "Revoke Override" : "Override Contamination Block"}
                      </Button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </CardContent>
      </Card>

      {/* SECTION B: BROWSE & PULL ANY DATASET FROM HUGGING FACE HUB */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <Globe className="h-4 w-4 text-primary" />
            Browse or Pull Any Dataset from Hugging Face Hub
          </CardTitle>
          <CardDescription>
            Pick a category, search by keyword, or paste any Hugging Face dataset URL / <code>org/dataset</code> ID directly
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Direct Paste Any HF Repo or URL + Pull Options */}
          <div className="rounded-xl border border-primary/25 bg-primary/5 p-3.5 space-y-2.5 text-xs">
            <div className="font-semibold text-foreground">
              Know the exact Hugging Face dataset you want? Paste any URL or <code>publisher/dataset</code> ID:
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Input
                placeholder="e.g. teknium/OpenHermes-2.5 or https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k"
                value={directRepoUrl}
                onChange={(e) => setDirectRepoUrl(e.target.value)}
                className="flex-1 min-w-[260px]"
              />
              <select
                value={maxRows}
                onChange={(e) => setMaxRows(e.target.value)}
                className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
              >
                {ROW_PRESETS.map((p) => (
                  <option key={p.value} value={p.value}>
                    {p.label}
                  </option>
                ))}
              </select>
              <select
                value={targetFormat}
                onChange={(e) => setTargetFormat(e.target.value)}
                className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
              >
                <option value="">Auto-detect format</option>
                {FORMATS.map((f) => (
                  <option key={f} value={f}>
                    Convert → {f}
                  </option>
                ))}
              </select>
              <Button
                size="sm"
                variant="outline"
                disabled={!directRepoUrl.trim() || Boolean(inspectingId)}
                onClick={() => toggleInspectHf(directRepoUrl.trim())}
              >
                <Eye className="h-3.5 w-3.5" /> Preview
              </Button>
              <Button
                size="sm"
                disabled={!directRepoUrl.trim() || Boolean(pullingId)}
                onClick={() => importHf(directRepoUrl.trim())}
              >
                <Download className="h-3.5 w-3.5" />
                {pullingId === directRepoUrl.trim() ? "Pulling..." : "Pull Dataset"}
              </Button>
            </div>

            {directRepoUrl.trim() && hfInspections[directRepoUrl.trim()] && (
              <HfPreviewBox
                info={hfInspections[directRepoUrl.trim()]}
                maxRows={maxRows}
                pulling={pullingId === directRepoUrl.trim()}
                onChangeSplit={(cfg, sp) =>
                  setHfInspections((prev) => ({
                    ...prev,
                    [directRepoUrl.trim()]: {
                      ...prev[directRepoUrl.trim()],
                      selectedConfig: cfg,
                      selectedSplit: sp,
                    },
                  }))
                }
                onPull={(cfg, sp) => importHf(directRepoUrl.trim(), cfg, sp)}
              />
            )}
          </div>

          {/* Domain Category Pills */}
          <div className="flex flex-wrap gap-1.5">
            {DATASET_CATEGORIES.map((c) => (
              <button
                key={c.id}
                onClick={() => {
                  setCategory(c.id);
                  setHfQuery("");
                }}
                className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                  category === c.id && !hfQuery
                    ? "bg-primary text-primary-foreground"
                    : "bg-secondary text-muted-foreground hover:text-foreground"
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>

          {/* Keyword Search across all of Hugging Face Hub */}
          <div className="flex flex-wrap items-center gap-2">
            <Input
              placeholder="Search all 200,000+ Hugging Face datasets by topic (e.g. python, sql, philosophy, finance, dpo, uncensored)..."
              value={hfQuery}
              onChange={(e) => setHfQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleSearchSubmit();
              }}
              className="flex-1 min-w-[260px]"
            />
            <Button onClick={handleSearchSubmit} disabled={loadingCatalog} size="sm">
              <Search className="h-3.5 w-3.5" />
              {loadingCatalog ? "Searching HF..." : "Search Hugging Face"}
            </Button>
          </div>

          {/* Live Hugging Face Dataset Grid */}
          {loadingCatalog ? (
            <div className="flex items-center justify-center gap-2 py-8 text-xs text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin text-primary" /> Loading live datasets from Hugging Face Hub...
            </div>
          ) : (
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {hfCatalog.map((ds) => {
                const inspected = hfInspections[ds.id];
                const isPulling = pullingId === ds.id;
                const isInspecting = inspectingId === ds.id;

                return (
                  <div
                    key={ds.id}
                    className="flex flex-col justify-between rounded-xl border border-border bg-card p-3.5 text-xs space-y-3"
                  >
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                        <span className="font-semibold text-primary">{ds.publisher}</span>
                        <a
                          href={ds.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 hover:text-primary"
                        >
                          {ds.downloads.toLocaleString()} dl <ExternalLink className="h-3 w-3" />
                        </a>
                      </div>
                      <div className="text-sm font-bold text-foreground truncate" title={ds.id}>
                        {ds.name}
                      </div>
                      <div className="font-mono text-[11px] text-muted-foreground truncate">
                        {ds.id}
                      </div>
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        <Badge variant="secondary">{ds.recommended_for}</Badge>
                        {ds.gated && <Badge variant="warning">Gated</Badge>}
                      </div>
                      {ds.description && (
                        <p className="text-[11px] text-muted-foreground line-clamp-2 pt-0.5">
                          {ds.description}
                        </p>
                      )}
                    </div>

                    {inspected && (
                      <HfPreviewBox
                        info={inspected}
                        maxRows={maxRows}
                        pulling={isPulling}
                        onChangeSplit={(cfg, sp) =>
                          setHfInspections((prev) => ({
                            ...prev,
                            [ds.id]: {
                              ...prev[ds.id],
                              selectedConfig: cfg,
                              selectedSplit: sp,
                            },
                          }))
                        }
                        onPull={(cfg, sp) => importHf(ds.id, cfg, sp)}
                      />
                    )}

                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        className="flex-1"
                        disabled={isInspecting}
                        onClick={() => toggleInspectHf(ds.id)}
                      >
                        <Eye className="h-3.5 w-3.5" />
                        {isInspecting ? "Loading..." : inspected ? "Hide Preview" : "Preview Rows"}
                      </Button>
                      <Button
                        size="sm"
                        className="flex-1"
                        disabled={isPulling}
                        onClick={() => importHf(ds.id)}
                      >
                        <Download className="h-3.5 w-3.5" />
                        {isPulling ? "Pulling..." : `Pull ${Number(maxRows).toLocaleString()}`}
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* SECTION C: LOCAL FILE UPLOAD OR LOCAL FOLDER */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2 text-base">
            <FolderUp className="h-4 w-4 text-muted-foreground" />
            Or Import Your Own Local Files / Folder (.jsonl, .csv, .txt, .md, .pdf)
          </CardTitle>
          <CardDescription>
            Drop in raw PDFs, Markdown notes, CSV spreadsheets, or JSONL chat logs from your Mac
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-4 lg:grid-cols-2 text-xs">
          <div className="flex gap-2">
            <Input
              placeholder="~/Documents/training-data or /path/to/dataset.jsonl"
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
            />
            <Button size="sm" variant="secondary" onClick={importLocal} disabled={busyLocal}>
              Import Local Path
            </Button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Input
              placeholder="Custom dataset name"
              value={uploadName}
              onChange={(e) => setUploadName(e.target.value)}
              className="max-w-[170px]"
            />
            <input
              type="file"
              multiple
              accept=".jsonl,.json,.csv,.txt,.md,.pdf"
              onChange={(e) => setUploadFiles(e.target.files)}
              className="text-xs"
            />
            <Button size="sm" variant="secondary" onClick={handleUpload} disabled={busyLocal}>
              <Upload className="h-3.5 w-3.5" /> Upload Files
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function HfPreviewBox({
  info,
  maxRows,
  pulling,
  onChangeSplit,
  onPull,
}: {
  info: any;
  maxRows: string;
  pulling: boolean;
  onChangeSplit: (config: string, split: string) => void;
  onPull: (config: string, split: string) => void;
}) {
  const splits: Array<{ config: string; split: string }> = info.splits || [];
  const currentKey = `${info.selectedConfig}:::${info.selectedSplit}`;

  return (
    <div className="rounded-lg border border-primary/40 bg-zinc-950 p-3 space-y-2 text-[11px]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-semibold text-primary">
          Detected: {info.detected_format}
        </span>
        {info.total_rows_in_split != null && (
          <span className="text-muted-foreground">
            {Number(info.total_rows_in_split).toLocaleString()} total rows on HF
          </span>
        )}
      </div>
      <div className="text-muted-foreground">{info.format_explanation}</div>

      {info.columns?.length > 0 && (
        <div className="text-muted-foreground">
          Columns: <code>{info.columns.join(", ")}</code>
        </div>
      )}

      {splits.length > 1 && (
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground">Config / Split:</span>
          <select
            value={currentKey}
            onChange={(e) => {
              const [c, s] = e.target.value.split(":::");
              onChangeSplit(c, s);
            }}
            className="h-7 rounded border border-input bg-background px-2 text-[11px]"
          >
            {splits.map((sp) => (
              <option key={`${sp.config}:::${sp.split}`} value={`${sp.config}:::${sp.split}`}>
                {sp.config} / {sp.split}
              </option>
            ))}
          </select>
        </div>
      )}

      {info.sample_rows?.length > 0 && (
        <div className="space-y-1.5">
          <div className="font-medium text-muted-foreground">Sample Rows from Hugging Face:</div>
          {info.sample_rows.slice(0, 2).map((r: any, idx: number) => (
            <pre
              key={idx}
              className="max-h-28 overflow-y-auto rounded bg-zinc-900 p-2 font-mono text-[10px] text-zinc-200 whitespace-pre-wrap"
            >
              {JSON.stringify(r, null, 2)}
            </pre>
          ))}
        </div>
      )}

      <Button
        size="sm"
        className="w-full h-7 text-xs"
        disabled={pulling}
        onClick={() => onPull(info.selectedConfig, info.selectedSplit)}
      >
        <Download className="h-3 w-3" />
        {pulling
          ? "Pulling..."
          : `Confirm Pull (${Number(maxRows).toLocaleString()} rows from ${info.selectedConfig}/${info.selectedSplit})`}
      </Button>
    </div>
  );
}
