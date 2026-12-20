"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  CheckCircle2,
  Download,
  Eye,
  FolderUp,
  Search,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { formatDatasetDisplay, formatMetricName } from "@/lib/format";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const CATEGORIES = [
  { id: "featured", label: "Popular" },
  { id: "chat", label: "Chat / SFT" },
  { id: "coding", label: "Coding & Tools" },
  { id: "math_reasoning", label: "Math & Logic" },
  { id: "preference_dpo", label: "Preference (DPO)" },
  { id: "science_medical", label: "Medical & Science" },
  { id: "pretrain_text", label: "Raw Text" },
];

export default function DatasetsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [tab, setTab] = useState<"mine" | "hf" | "upload">("mine");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [hfResults, setHfResults] = useState<any[]>([]);
  const [category, setCategory] = useState("featured");
  const [hfQuery, setHfQuery] = useState("");
  const [maxRows, setMaxRows] = useState("300");

  const [inspectedDs, setInspectedDs] = useState<any>(null);
  const [hfPreview, setHfPreview] = useState<any>(null);

  const [localPath, setLocalPath] = useState("");
  const [uploadName, setUploadName] = useState("my-local-dataset");

  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const loadLocalDatasets = async () => {
    const res = await apiFetch("/api/datasets");
    setDatasets(res);
  };

  const loadHfCatalog = async (cat: string, q: string) => {
    const params = new URLSearchParams({ limit: "16" });
    if (q.trim()) params.set("q", q.trim());
    else params.set("category", cat);
    const res = await apiFetch(`/api/datasets/search-hf?${params.toString()}`);
    setHfResults(res);
  };

  useEffect(() => {
    loadLocalDatasets().catch(() => {});
  }, []);

  useEffect(() => {
    if (tab === "hf") {
      loadHfCatalog(category, hfQuery).catch(() => {});
    }
  }, [tab, category]);

  const handleInspectLocal = async (dsId: string) => {
    if (inspectedDs?.dataset?.id === dsId) {
      setInspectedDs(null);
      return;
    }
    const res = await apiFetch(`/api/datasets/${dsId}`);
    setInspectedDs(res);
  };

  const handleConvertFormat = async (dsId: string, fmt: string) => {
    setBusy(true);
    try {
      const created = await apiFetch(`/api/datasets/${dsId}/convert`, {
        method: "POST",
        body: JSON.stringify({ target_format: fmt }),
      });
      setMsg(`Converted to ${fmt}: "${created.name}".`);
      await loadLocalDatasets();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleHealDataset = async (dsId: string) => {
    setBusy(true);
    try {
      const healed = await apiFetch("/api/specializer/heal-dataset", {
        method: "POST",
        body: JSON.stringify({ dataset_id: dsId }),
      });
      setMsg(`Schema Doctor created "${healed.name}" with normalized labels & group-disjoint splits.`);
      await loadLocalDatasets();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleImportHf = async (repoId: string) => {
    setBusy(true);
    setMsg("");
    try {
      const ds = await apiFetch("/api/datasets/import-hf", {
        method: "POST",
        body: JSON.stringify({
          repo_id: repoId,
          max_rows: parseInt(maxRows, 10) || 300,
        }),
      });
      setMsg(`Imported "${ds.name}" (${ds.train_rows} train / ${ds.val_rows} held-out val rows).`);
      await loadLocalDatasets();
      setTab("mine");
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePreviewHf = async (repoId: string) => {
    setBusy(true);
    try {
      const info = await apiFetch(`/api/datasets/inspect-hf?repo_id=${encodeURIComponent(repoId)}`);
      setHfPreview(info);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleImportLocalPath = async () => {
    if (!localPath.trim()) return;
    setBusy(true);
    try {
      const ds = await apiFetch("/api/datasets/import-local", {
        method: "POST",
        body: JSON.stringify({ path: localPath.trim(), name: uploadName }),
      });
      setMsg(`Imported local dataset "${ds.name}" (${ds.row_count} clean rows).`);
      await loadLocalDatasets();
      setTab("mine");
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    setBusy(true);
    try {
      const fd = new FormData();
      Array.from(e.target.files).forEach((f) => fd.append("files", f));
      fd.append("name", uploadName || "uploaded-dataset");
      const res = await fetch("http://127.0.0.1:8333/api/datasets/upload", {
        method: "POST",
        body: fd,
      });
      if (!res.ok) throw new Error(await res.text());
      await loadLocalDatasets();
      setMsg("Uploaded & validated files successfully.");
      setTab("mine");
    } catch (err: any) {
      setMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* HEADER + 3-WAY SEGMENTED SWITCHER */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-foreground">Datasets</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            Group-disjoint train/validation splits, PII scans, and n-gram benchmark contamination checks run automatically.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-border bg-card p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setTab("mine")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "mine"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            My Datasets ({datasets.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("hf")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "hf"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            Import from Hugging Face
          </button>
          <button
            type="button"
            onClick={() => setTab("upload")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "upload"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            Upload Local Files
          </button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm font-medium shadow-sm">
          {msg}
        </div>
      )}

      {/* TAB 1: MY DATASETS TABLE */}
      {tab === "mine" && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle>Validated Datasets Ready for Training</CardTitle>
            <CardDescription>
              Inspect rows or convert schemas inline, or click <strong>Select</strong> to move to Step 3 (Train).
            </CardDescription>
          </CardHeader>
          <CardContent className="p-0">
            {datasets.length === 0 ? (
              <div className="p-10 text-center space-y-3">
                <p className="text-sm text-muted-foreground">No datasets imported yet.</p>
                <Button onClick={() => setTab("hf")}>Browse Hugging Face Datasets →</Button>
              </div>
            ) : (
              <div className="overflow-x-auto border-t border-border">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-border bg-muted/40 text-left text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                      <th className="px-6 py-3">Dataset</th>
                      <th className="px-4 py-3">Train / Held-Out Split</th>
                      <th className="px-4 py-3">Schema</th>
                      <th className="px-4 py-3">Hygiene &amp; Eval Metric</th>
                      <th className="px-6 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {datasets.map((d) => {
                      let vrep: any = {};
                      try {
                        vrep = JSON.parse(d.validation_report_json || "{}");
                      } catch {
                        vrep = {};
                      }
                      const spec = vrep.specializer;
                      const isSelected = selection.datasetId === d.id;
                      const disp = formatDatasetDisplay(d);

                      return (
                        <tr
                          key={d.id}
                          className={
                            isSelected
                              ? "bg-muted/60"
                              : "hover:bg-muted/30 transition-colors"
                          }
                        >
                          <td className="px-6 py-3.5">
                            <div className="font-semibold text-foreground">{disp.title}</div>
                            <div className="text-xs text-muted-foreground font-mono">
                              {disp.source}
                            </div>
                          </td>
                          <td className="px-4 py-3.5 font-mono text-xs font-semibold whitespace-nowrap">
                            {d.train_rows} train · {d.val_rows} val
                          </td>
                          <td className="px-4 py-3.5">
                            <Badge variant="outline">{d.format}</Badge>
                          </td>
                          <td className="px-4 py-3.5">
                            {d.contamination_blocked && !d.contamination_override ? (
                              <Badge variant="destructive" className="gap-1">
                                <ShieldAlert className="h-3 w-3" /> Benchmark Leak (
                                {(d.contamination_max_overlap * 100).toFixed(1)}%)
                              </Badge>
                            ) : (
                              <div className="flex flex-wrap gap-1.5">
                                <Badge variant="success">
                                  <CheckCircle2 className="h-3 w-3 mr-1" /> Leak-Free
                                </Badge>
                                {spec?.recommended_metric && (
                                  <Badge variant="secondary">
                                    {formatMetricName(spec.recommended_metric)}
                                  </Badge>
                                )}
                              </div>
                            )}
                          </td>
                          <td className="px-6 py-3.5 text-right">
                            <div className="inline-flex items-center gap-2">
                              <Button
                                size="sm"
                                variant="outline"
                                onClick={() => handleInspectLocal(d.id)}
                              >
                                <Eye className="h-3.5 w-3.5" />
                                {inspectedDs?.dataset?.id === d.id ? "Close" : "Inspect"}
                              </Button>
                              <Button
                                size="sm"
                                onClick={() => {
                                  setSelection({ datasetId: d.id, datasetName: d.name });
                                  router.push("/recipes");
                                }}
                              >
                                Select <ArrowRight className="h-3.5 w-3.5" />
                              </Button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {/* CLEAN INLINE INSPECTOR DRAWER */}
            {inspectedDs && (
              <div className="border-t border-border bg-muted/35 p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h4 className="font-semibold text-sm text-foreground">
                      Previewing: {formatDatasetDisplay(inspectedDs.dataset).title}
                    </h4>
                    <p className="text-xs text-muted-foreground">
                      Duplicates removed: {inspectedDs.dataset.duplicate_count} · PII flagged:{" "}
                      {inspectedDs.dataset.pii_flagged_count}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-xs font-semibold text-muted-foreground mr-1">
                      Convert schema:
                    </span>
                    {["chatml", "alpaca", "preference", "grpo", "raw_text"].map((fmt) => (
                      <Button
                        key={fmt}
                        size="sm"
                        variant="outline"
                        disabled={busy}
                        onClick={() => handleConvertFormat(inspectedDs.dataset.id, fmt)}
                      >
                        {fmt}
                      </Button>
                    ))}
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={busy}
                      onClick={() => handleHealDataset(inspectedDs.dataset.id)}
                    >
                      <Wrench className="h-3.5 w-3.5" /> Schema Doctor
                    </Button>
                  </div>
                </div>

                <pre className="max-h-60 overflow-auto rounded-xl border border-border bg-card p-4 font-mono text-xs text-foreground">
                  {JSON.stringify(inspectedDs.preview, null, 2)}
                </pre>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* TAB 2: IMPORT FROM HUGGING FACE */}
      {tab === "hf" && (
        <Card>
          <CardHeader className="pb-4 space-y-3">
            <CardTitle>Search or Paste Any Hugging Face Dataset</CardTitle>
            <div className="flex flex-wrap gap-2">
              <Input
                className="flex-1 min-w-[260px]"
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && loadHfCatalog(category, hfQuery)}
                placeholder="Search datasets or paste https://huggingface.co/datasets/org/name ..."
              />
              <Input
                className="w-28"
                value={maxRows}
                onChange={(e) => setMaxRows(e.target.value)}
                title="Max rows to stream"
                placeholder="Rows"
              />
              <Button
                variant="secondary"
                onClick={() => loadHfCatalog(category, hfQuery)}
                disabled={busy}
              >
                <Search className="h-4 w-4" /> Search
              </Button>
              {hfQuery.includes("/") && (
                <Button onClick={() => handleImportHf(hfQuery)} disabled={busy}>
                  <Download className="h-4 w-4" /> Direct Import
                </Button>
              )}
            </div>

            <div className="flex flex-wrap gap-1.5">
              {CATEGORIES.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => {
                    setHfQuery("");
                    setCategory(c.id);
                  }}
                  className={`rounded-lg border px-3 py-1 text-xs font-semibold transition-colors ${
                    category === c.id && !hfQuery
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
            {hfPreview && (
              <div className="border-t border-b border-border bg-muted/35 p-5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm">
                    Preview: {hfPreview.repo_id} (split: {hfPreview.recommended_split})
                  </span>
                  <div className="flex gap-2">
                    <Button
                      size="sm"
                      onClick={() => handleImportHf(hfPreview.repo_id)}
                      disabled={busy}
                    >
                      Import {maxRows} Rows
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setHfPreview(null)}>
                      Close
                    </Button>
                  </div>
                </div>
                <pre className="max-h-48 overflow-auto rounded-lg border border-border bg-card p-3 font-mono text-xs">
                  {JSON.stringify(hfPreview.sample_rows?.slice(0, 2), null, 2)}
                </pre>
              </div>
            )}

            <div className="divide-y divide-border border-t border-border">
              {hfResults.map((item) => (
                <div
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-3 px-6 py-3.5 hover:bg-muted/30"
                >
                  <div className="min-w-0 max-w-xl">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm">{item.id}</span>
                      <Badge variant="secondary">{item.recommended_for}</Badge>
                    </div>
                    {item.description && (
                      <p className="text-xs text-muted-foreground truncate mt-0.5">
                        {item.description}
                      </p>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => handlePreviewHf(item.id)}
                      disabled={busy}
                    >
                      Preview
                    </Button>
                    <Button
                      size="sm"
                      onClick={() => handleImportHf(item.id)}
                      disabled={busy}
                    >
                      <Download className="h-3.5 w-3.5" /> Import
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* TAB 3: UPLOAD LOCAL FILES */}
      {tab === "upload" && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FolderUp className="h-4 w-4" />
              Import Local Files or Folder (.jsonl, .csv, .txt, .md, .pdf)
            </CardTitle>
            <CardDescription>
              Extracts clean text from PDFs, Markdown, and CSVs, deduplicates records, flags PII, and builds group-disjoint splits.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="space-y-1.5 max-w-md">
              <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Dataset Name
              </label>
              <Input
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                placeholder="my-domain-dataset"
              />
            </div>

            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-border bg-muted/35 p-4 space-y-2">
                <div className="text-sm font-semibold">Option A — Choose Files From Finder</div>
                <input
                  type="file"
                  multiple
                  accept=".jsonl,.json,.csv,.txt,.md,.pdf"
                  onChange={handleUploadFiles}
                  className="block w-full text-sm"
                />
              </div>

              <div className="rounded-xl border border-border bg-muted/35 p-4 space-y-2">
                <div className="text-sm font-semibold">Option B — Local Folder or File Path</div>
                <div className="flex gap-2">
                  <Input
                    value={localPath}
                    onChange={(e) => setLocalPath(e.target.value)}
                    placeholder="~/Documents/my-data"
                  />
                  <Button onClick={handleImportLocalPath} disabled={busy}>
                    Import
                  </Button>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
