"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  Blend,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  Filter,
  FolderUp,
  Loader2,
  Search,
  ShieldAlert,
  Sparkles,
  Wand2,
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
  { id: "psychology_strategy", label: "Psychology & Strategy" },
  { id: "featured", label: "Popular" },
  { id: "preference_dpo", label: "Preference (DPO)" },
  { id: "chat", label: "Chat / SFT" },
  { id: "coding", label: "Coding & Tools" },
  { id: "math_reasoning", label: "Math & Logic" },
  { id: "science_medical", label: "Medical & Science" },
];

export default function DatasetsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [tab, setTab] = useState<"synthesize" | "mine" | "hf" | "upload">("synthesize");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);

  // Custom Skill Synthesizer state
  const [blueprints, setBlueprints] = useState<any[]>([]);
  const [teachers, setTeachers] = useState<any[]>([]);
  const [activeBpId, setActiveBpId] = useState<string>("behavioral_strategist");
  const [synthName, setSynthName] = useState<string>("Behavioral Analyst & Strategist");
  const [targetFormat, setTargetFormat] = useState<"chatml" | "preference">("chatml");
  const [persona, setPersona] = useState<string>("");
  const [lenses, setLenses] = useState<string>("");
  const [responseStructure, setResponseStructure] = useState<string>("");
  const [antiPatterns, setAntiPatterns] = useState<string>("");
  const [domains, setDomains] = useState<string[]>([]);
  const [teacherId, setTeacherId] = useState<string>("");
  const [numExamples, setNumExamples] = useState<string>("16");
  const [showGrounding, setShowGrounding] = useState<boolean>(false);
  const [sourceNotes, setSourceNotes] = useState<string>("");
  const [sourceDatasetId, setSourceDatasetId] = useState<string>("");
  const [previewRows, setPreviewRows] = useState<any[]>([]);
  const [previewing, setPreviewing] = useState<boolean>(false);

  // Anti-Forgetting Blender state
  const [showBlender, setShowBlender] = useState<boolean>(false);
  const [blendPrimaryId, setBlendPrimaryId] = useState<string>("");
  const [blendAnchorId, setBlendAnchorId] = useState<string>("");
  const [blendRatio, setBlendRatio] = useState<string>("0.8");

  // HF Miner state
  const [hfResults, setHfResults] = useState<any[]>([]);
  const [category, setCategory] = useState("psychology_strategy");
  const [hfQuery, setHfQuery] = useState("");
  const [hfKeywords, setHfKeywords] = useState("");
  const [maxRows, setMaxRows] = useState("300");
  const [hfPreview, setHfPreview] = useState<any>(null);

  // Local Inspector & Upload state
  const [inspectedDs, setInspectedDs] = useState<any>(null);
  const [localPath, setLocalPath] = useState("");
  const [uploadName, setUploadName] = useState("my-domain-notes");

  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const applyBlueprint = (bp: any) => {
    setActiveBpId(bp.id);
    setSynthName(bp.id === "custom" ? "My Custom Specialist" : bp.title);
    setPersona(bp.persona || "");
    setLenses(bp.lenses || "");
    setResponseStructure(bp.response_structure || "");
    setAntiPatterns(bp.anti_patterns || "");
    setDomains(bp.domains || []);
    setPreviewRows([]);
  };

  const loadCore = async () => {
    const [dsRes, jbRes] = await Promise.all([
      apiFetch("/api/datasets"),
      apiFetch("/api/jobs"),
    ]);
    setDatasets(dsRes);
    setJobs(jbRes);

    if (!blendPrimaryId && dsRes.length > 0) {
      const synth = dsRes.find((d: any) => d.source_type === "synthetic") || dsRes[0];
      setBlendPrimaryId(synth.id);
    }
    if (!blendAnchorId && dsRes.length > 1) {
      const anchor =
        dsRes.find((d: any) => /ultrachat|alpaca/i.test(d.name)) || dsRes[dsRes.length - 1];
      setBlendAnchorId(anchor.id);
    }
  };

  useEffect(() => {
    loadCore().catch(() => {});
    apiFetch("/api/datasets/blueprints")
      .then((res) => {
        const bps = res.blueprints || [];
        const tchs = res.teachers || [];
        setBlueprints(bps);
        setTeachers(tchs);
        if (bps.length > 0) applyBlueprint(bps[0]);
        if (tchs.length > 0) setTeacherId(tchs[0].id);
      })
      .catch(() => {});

    const timer = setInterval(() => loadCore().catch(() => {}), 2000);
    return () => clearInterval(timer);
  }, []);

  const loadHfCatalog = async (cat: string, q: string) => {
    const params = new URLSearchParams({ limit: "16" });
    if (q.trim()) params.set("q", q.trim());
    else params.set("category", cat);
    const res = await apiFetch(`/api/datasets/search-hf?${params.toString()}`);
    setHfResults(res);
  };

  useEffect(() => {
    if (tab === "hf") {
      loadHfCatalog(category, hfQuery).catch(() => {});
    }
  }, [tab, category]);

  const activeSynthJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.job_type === "synthesize_dataset" &&
          (j.status === "running" || j.status === "queued")
      ),
    [jobs]
  );

  const latestCompletedSynth = useMemo(() => {
    const done = jobs.find(
      (j) => j.job_type === "synthesize_dataset" && j.status === "completed"
    );
    if (!done) return null;
    try {
      return { job: done, meta: JSON.parse(done.latest_metrics_json || "{}") };
    } catch {
      return null;
    }
  }, [jobs]);

  const handlePreviewSynthesis = async () => {
    setPreviewing(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/datasets/synthesize/preview", {
        method: "POST",
        body: JSON.stringify({
          name: synthName,
          teacher_id: teacherId,
          target_format: targetFormat,
          count: teacherId.startsWith("builtin:") ? 2 : 1,
          persona,
          lenses,
          response_structure: responseStructure,
          anti_patterns: antiPatterns,
          domains,
          source_notes: sourceNotes,
          source_dataset_id: sourceDatasetId || null,
        }),
      });
      setPreviewRows(res.examples || []);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setPreviewing(false);
    }
  };

  const handleLaunchSynthesis = async () => {
    setBusy(true);
    setMsg("");
    try {
      const suffix = targetFormat === "preference" ? " (DPO Pairs)" : " (SFT)";
      const cleanTitle = synthName.endsWith(")") ? synthName : `${synthName}${suffix}`;
      await apiFetch("/api/datasets/synthesize", {
        method: "POST",
        body: JSON.stringify({
          name: cleanTitle,
          teacher_id: teacherId,
          target_format: targetFormat,
          num_examples: parseInt(numExamples, 10) || 16,
          persona,
          lenses,
          response_structure: responseStructure,
          anti_patterns: antiPatterns,
          domains,
          source_notes: sourceNotes,
          source_dataset_id: sourceDatasetId || null,
        }),
      });
      setMsg(
        `Synthesizing "${cleanTitle}" in the background—each scenario is validated and split group-disjoint automatically.`
      );
      await loadCore();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleBlendDatasets = async () => {
    if (!blendPrimaryId || !blendAnchorId) return;
    setBusy(true);
    setMsg("");
    try {
      const created = await apiFetch("/api/datasets/blend", {
        method: "POST",
        body: JSON.stringify({
          specialist_dataset_id: blendPrimaryId,
          anchor_dataset_id: blendAnchorId,
          specialist_ratio: parseFloat(blendRatio) || 0.8,
          max_total_rows: 250,
          target_format: "chatml",
        }),
      });
      setMsg(
        `Created anti-forgetting mix "${created.name}" (${created.train_rows} train / ${created.val_rows} val rows).`
      );
      setShowBlender(false);
      await loadCore();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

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
      await loadCore();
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
      await loadCore();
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
      const kws = hfKeywords
        .split(",")
        .map((k) => k.trim())
        .filter(Boolean);
      const ds = await apiFetch("/api/datasets/import-hf", {
        method: "POST",
        body: JSON.stringify({
          repo_id: repoId,
          max_rows: parseInt(maxRows, 10) || 300,
          filter_keywords: kws.length > 0 ? kws : null,
        }),
      });
      setMsg(`Imported "${ds.name}" (${ds.train_rows} train / ${ds.val_rows} held-out val rows).`);
      await loadCore();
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
      setMsg(`Imported local files "${ds.name}" (${ds.row_count} passages). Tip: Use 'Build Custom Skill' to distill raw notes into SFT/DPO pairs.`);
      await loadCore();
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
      await loadCore();
      setMsg("Uploaded & validated files. You can also ground Custom Skill Synthesis on these notes!");
      setTab("mine");
    } catch (err: any) {
      setMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* HEADER + 4-MODE STUDIO SWITCHER */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-foreground">Dataset Studio</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            Synthesize bespoke specialist skills with a Teacher LLM, distill your own notes, or mine &amp; blend Hugging Face corpora.
          </p>
        </div>

        <div className="inline-flex flex-wrap rounded-xl border border-border bg-card p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setTab("synthesize")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === "synthesize"
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" /> Build Custom Skill
          </button>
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
            Mine Hugging Face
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
            Upload Docs / Notes
          </button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm font-medium shadow-sm">
          {msg}
        </div>
      )}

      {/* LIVE BACKGROUND SYNTHESIS PROGRESS */}
      {activeSynthJob && (
        <Card className="border-indigo-500/35">
          <CardContent className="p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
              <div className="flex items-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin text-indigo-600 dark:text-indigo-400" />
                <span className="font-semibold">{activeSynthJob.name}</span>
                <Badge variant="secondary">
                  {activeSynthJob.current_step} / {activeSynthJob.total_steps} examples
                </Badge>
              </div>
              <span className="font-mono text-xs font-semibold">
                {Math.round((activeSynthJob.progress || 0.05) * 100)}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
              <div
                className="h-full bg-indigo-600 dark:bg-indigo-400 transition-all duration-500"
                style={{
                  width: `${Math.max(Math.round((activeSynthJob.progress || 0.05) * 100), 6)}%`,
                }}
              />
            </div>
          </CardContent>
        </Card>
      )}

      {/* TAB 1: BUILD CUSTOM SKILL (TEACHER-DRIVEN SPECIALIST ARCHITECT) */}
      {tab === "synthesize" && (
        <div className="space-y-5">
          {/* STARTER BLUEPRINT SELECTOR PILLS */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Starter Specialist Blueprints (Click to Load &amp; Customize)
              </span>
              {latestCompletedSynth?.meta?.created_dataset_id && !activeSynthJob && (
                <button
                  type="button"
                  onClick={() => setTab("mine")}
                  className="text-xs font-semibold text-emerald-700 dark:text-emerald-300 hover:underline"
                >
                  ✓ Latest synthesized: {latestCompletedSynth.meta.created_dataset_name} →
                </button>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              {blueprints.map((bp) => {
                const active = activeBpId === bp.id;
                return (
                  <button
                    key={bp.id}
                    type="button"
                    onClick={() => applyBlueprint(bp)}
                    className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-left text-xs font-semibold transition-all ${
                      active
                        ? "border-primary bg-primary text-primary-foreground shadow-sm"
                        : "border-border bg-card text-foreground hover:bg-muted/60"
                    }`}
                  >
                    <span>{bp.title}</span>
                    {active && <Check className="h-3.5 w-3.5" />}
                  </button>
                );
              })}
            </div>
          </div>

          <Card>
            <CardHeader className="pb-4">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <CardTitle>Define the Specialist Brain You Want to Bake Into Weights</CardTitle>
                  <CardDescription>
                    Generic Hugging Face datasets teach polite chatbot clichés. Define your exact analytical lenses, hooks, and response structure—a Teacher LLM generates diverse scenarios and trains a fast model to think this way natively.
                  </CardDescription>
                </div>

                {/* SFT vs DPO MODE TOGGLE */}
                <div className="inline-flex rounded-xl border border-border bg-muted/40 p-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => setTargetFormat("chatml")}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                      targetFormat === "chatml"
                        ? "bg-card text-foreground shadow-sm"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    SFT · Teach Structure
                  </button>
                  <button
                    type="button"
                    onClick={() => setTargetFormat("preference")}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                      targetFormat === "preference"
                        ? "bg-card text-foreground shadow-sm"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    DPO · Chosen vs. Generic AI
                  </button>
                </div>
              </div>
            </CardHeader>

            <CardContent className="space-y-5">
              <div className="grid gap-4 md:grid-cols-2">
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    Dataset Name
                  </label>
                  <Input
                    value={synthName}
                    onChange={(e) => setSynthName(e.target.value)}
                    placeholder="e.g. Behavioral Analyst & Strategist"
                  />
                </div>

                <div className="space-y-1.5">
                  <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    Teacher Model (Generates the Training Data)
                  </label>
                  <select
                    value={teacherId}
                    onChange={(e) => setTeacherId(e.target.value)}
                    className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-xs font-semibold truncate"
                  >
                    {teachers.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.label} ({t.cost.split("·")[0].trim()})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                <div className="space-y-4">
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                      1. Specialist Identity &amp; Voice
                    </label>
                    <textarea
                      rows={3}
                      value={persona}
                      onChange={(e) => setPersona(e.target.value)}
                      placeholder="Who is this model? e.g. An elite behavioral profiler, subtext decoder, and negotiation strategist..."
                      className="w-full rounded-lg border border-input bg-card px-3 py-2 text-xs leading-relaxed text-foreground shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                      2. Psychological Hooks, Signals &amp; Mental Models
                    </label>
                    <textarea
                      rows={4}
                      value={lenses}
                      onChange={(e) => setLenses(e.target.value)}
                      placeholder="Micro-linguistic tells, status/autonomy triggers, loss aversion, calibrated questions, second-order incentives..."
                      className="w-full rounded-lg border border-input bg-card px-3 py-2 text-xs leading-relaxed text-foreground shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    />
                  </div>
                </div>

                <div className="space-y-4">
                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                      3. Required Response Architecture (How It Answers)
                    </label>
                    <textarea
                      rows={4}
                      value={responseStructure}
                      onChange={(e) => setResponseStructure(e.target.value)}
                      placeholder="1. Subtext & Signal Read -> 2. Core Psychological Driver -> 3. Psychological Hook & Verbatim Move"
                      className="w-full rounded-lg border border-input bg-card px-3 py-2 text-xs leading-relaxed text-foreground shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                      4. Anti-Patterns to Strip Out {targetFormat === "preference" && "(Used as DPO Rejected Answers)"}
                    </label>
                    <textarea
                      rows={3}
                      value={antiPatterns}
                      onChange={(e) => setAntiPatterns(e.target.value)}
                      placeholder="Vague 'communicate openly' platitudes, generic empathy fluff, moralizing lectures..."
                      className="w-full rounded-lg border border-input bg-card px-3 py-2 text-xs leading-relaxed text-foreground shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    />
                  </div>
                </div>
              </div>

              {/* COLLAPSIBLE SOURCE-MATERIAL DISTILLATION */}
              <div className="rounded-xl border border-border bg-muted/30">
                <button
                  type="button"
                  onClick={() => setShowGrounding((v) => !v)}
                  className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-semibold text-foreground"
                >
                  <span>
                    Optional: Ground in Your Own Notes, Frameworks, Transcripts, or Uploaded PDFs
                  </span>
                  {showGrounding ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>
                {showGrounding && (
                  <div className="grid gap-4 border-t border-border bg-card p-4 rounded-b-xl md:grid-cols-3">
                    <div className="md:col-span-2 space-y-1.5">
                      <label className="text-xs font-semibold text-muted-foreground">
                        Paste Proprietary Frameworks, Case Notes, or Book Excerpts
                      </label>
                      <textarea
                        rows={4}
                        value={sourceNotes}
                        onChange={(e) => setSourceNotes(e.target.value)}
                        placeholder="Paste raw frameworks, psychological principles, or real dialogue transcripts—the Teacher turns each paragraph into applied Scenario → Analysis training examples..."
                        className="w-full rounded-lg border border-input bg-card px-3 py-2 text-xs text-foreground"
                      />
                    </div>
                    <div className="space-y-1.5">
                      <label className="text-xs font-semibold text-muted-foreground">
                        Or Distill an Uploaded Document Dataset
                      </label>
                      <select
                        value={sourceDatasetId}
                        onChange={(e) => setSourceDatasetId(e.target.value)}
                        className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-xs font-medium"
                      >
                        <option value="">None (Generate from Blueprint)</option>
                        {datasets.map((d) => (
                          <option key={d.id} value={d.id}>
                            {formatDatasetDisplay(d).title} ({d.row_count} rows)
                          </option>
                        ))}
                      </select>
                      <p className="text-[11px] text-muted-foreground leading-relaxed pt-1">
                        Uploading a PDF or Markdown file normally gives raw text. Selecting it here converts every chunk into structured SFT or DPO training pairs.
                      </p>
                    </div>
                  </div>
                )}
              </div>

              {/* ACTION BAR */}
              <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border pt-4">
                <div className="flex items-center gap-2.5">
                  <label className="text-xs font-semibold text-muted-foreground">
                    Examples to Generate:
                  </label>
                  <select
                    value={numExamples}
                    onChange={(e) => setNumExamples(e.target.value)}
                    className="h-9 rounded-lg border border-input bg-card px-2.5 text-xs font-semibold"
                  >
                    <option value="12">12 examples (Fast Smoke · ~1 min)</option>
                    <option value="24">24 examples (Starter Pack · ~2 min)</option>
                    <option value="48">48 examples (Solid LoRA Specialization)</option>
                    <option value="100">100 examples (Deep Domain Run)</option>
                  </select>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <Button
                    variant="outline"
                    onClick={handlePreviewSynthesis}
                    disabled={previewing || !persona.trim()}
                  >
                    {previewing ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" /> Generating Sample...
                      </>
                    ) : (
                      <>
                        <Eye className="h-4 w-4" /> Preview Live Sample
                      </>
                    )}
                  </Button>

                  <Button
                    onClick={handleLaunchSynthesis}
                    disabled={busy || Boolean(activeSynthJob) || !persona.trim()}
                  >
                    <Wand2 className="h-4 w-4" />
                    {activeSynthJob ? "Synthesizing..." : "Synthesize Training Dataset"}
                  </Button>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* LIVE SAMPLE PREVIEW CARDS */}
          {previewRows.length > 0 && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle>Sample Synthesized Training Pairs</CardTitle>
                <CardDescription>
                  Inspect how your blueprint reads subtext and frames psychological hooks before generating the full dataset.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {previewRows.map((ex, idx) => (
                  <div
                    key={idx}
                    className="rounded-xl border border-border bg-muted/25 p-4 space-y-3 text-xs"
                  >
                    <div>
                      <span className="font-bold uppercase tracking-wider text-muted-foreground">
                        Scenario #{idx + 1} (User Prompt)
                      </span>
                      <p className="mt-1 text-sm font-medium text-foreground">{ex.scenario}</p>
                    </div>

                    <div className={`grid gap-3 ${ex.rejected ? "lg:grid-cols-2" : ""}`}>
                      <div className="rounded-lg border border-emerald-600/30 bg-emerald-500/[0.06] p-3.5 space-y-1">
                        <div className="font-bold text-emerald-800 dark:text-emerald-300">
                          ✓ Specialist Target (Chosen)
                        </div>
                        <div className="whitespace-pre-wrap leading-relaxed text-foreground">
                          {ex.chosen}
                        </div>
                      </div>

                      {ex.rejected && (
                        <div className="rounded-lg border border-rose-600/25 bg-rose-500/[0.05] p-3.5 space-y-1">
                          <div className="font-bold text-rose-800 dark:text-rose-300">
                            ✕ Generic Chatbot Fluff (DPO Rejected)
                          </div>
                          <div className="whitespace-pre-wrap leading-relaxed text-muted-foreground">
                            {ex.rejected}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </div>
      )}

      {/* TAB 2: MY DATASETS + ANTI-FORGETTING REPLAY BLENDER */}
      {tab === "mine" && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle>Validated Datasets Ready for Training</CardTitle>
                  <CardDescription>
                    Synthesized specialist sets and imported corpora, pre-split group-disjoint with zero train/val leakage.
                  </CardDescription>
                </div>

                {datasets.length >= 2 && (
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setShowBlender((v) => !v)}
                  >
                    <Blend className="h-3.5 w-3.5" />
                    {showBlender ? "Hide Replay Blender" : "Blend Specialist + General Mix"}
                  </Button>
                )}
              </div>
            </CardHeader>

            {showBlender && (
              <div className="border-t border-border bg-muted/35 px-6 py-4 space-y-3">
                <div className="text-xs text-muted-foreground">
                  <strong className="text-foreground">Anti-Forgetting Replay Mix:</strong> Blending ~80% of your custom specialist dataset with ~20% general instruction rows prevents LoRA fine-tuning from narrowing general fluency.
                </div>
                <div className="grid gap-3 md:grid-cols-4 items-end">
                  <div>
                    <label className="text-[11px] font-semibold uppercase text-muted-foreground">
                      Primary Specialist Dataset
                    </label>
                    <select
                      value={blendPrimaryId}
                      onChange={(e) => setBlendPrimaryId(e.target.value)}
                      className="mt-1 flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-xs font-medium"
                    >
                      {datasets.map((d) => (
                        <option key={d.id} value={d.id}>
                          {formatDatasetDisplay(d).title} ({d.row_count})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="text-[11px] font-semibold uppercase text-muted-foreground">
                      General Fluency Anchor
                    </label>
                    <select
                      value={blendAnchorId}
                      onChange={(e) => setBlendAnchorId(e.target.value)}
                      className="mt-1 flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-xs font-medium"
                    >
                      {datasets.map((d) => (
                        <option key={d.id} value={d.id}>
                          {formatDatasetDisplay(d).title} ({d.row_count})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="text-[11px] font-semibold uppercase text-muted-foreground">
                      Mix Ratio
                    </label>
                    <select
                      value={blendRatio}
                      onChange={(e) => setBlendRatio(e.target.value)}
                      className="mt-1 flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-xs font-medium"
                    >
                      <option value="0.8">80% Specialist / 20% General</option>
                      <option value="0.7">70% Specialist / 30% General</option>
                      <option value="0.9">90% Specialist / 10% General</option>
                      <option value="0.5">50% / 50% Balanced</option>
                    </select>
                  </div>

                  <Button size="sm" className="h-9" onClick={handleBlendDatasets} disabled={busy}>
                    Create Blended Dataset
                  </Button>
                </div>
              </div>
            )}

            <CardContent className="p-0">
              {datasets.length === 0 ? (
                <div className="p-10 text-center space-y-3">
                  <p className="text-sm text-muted-foreground">No datasets yet.</p>
                  <Button onClick={() => setTab("synthesize")}>
                    Build Your First Custom Skill Dataset →
                  </Button>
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
                        const isSynthetic = d.source_type === "synthetic";

                        return (
                          <tr
                            key={d.id}
                            className={
                              isSelected ? "bg-muted/60" : "hover:bg-muted/30 transition-colors"
                            }
                          >
                            <td className="px-6 py-3.5">
                              <div className="flex items-center gap-2 flex-wrap">
                                <span className="font-semibold text-foreground">{disp.title}</span>
                                {isSynthetic && (
                                  <Badge variant="secondary" className="gap-1">
                                    <Sparkles className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
                                    Custom Skill
                                  </Badge>
                                )}
                              </div>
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

                  <pre className="max-h-60 overflow-auto rounded-xl border border-border bg-card p-4 font-mono text-xs text-foreground whitespace-pre-wrap">
                    {JSON.stringify(inspectedDs.preview, null, 2)}
                  </pre>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* TAB 3: MINE HUGGING FACE BY TOPIC + KEYWORD FILTER */}
      {tab === "hf" && (
        <Card>
          <CardHeader className="pb-4 space-y-3">
            <div>
              <CardTitle>Mine Domain Slices from Hugging Face</CardTitle>
              <CardDescription>
                Filter large public datasets down to only the rows matching your target keywords (e.g.{" "}
                <code>negotiation, persuasion, cognitive bias, subtext</code>).
              </CardDescription>
            </div>
            <div className="flex flex-wrap gap-2">
              <Input
                className="flex-1 min-w-[240px]"
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && loadHfCatalog(category, hfQuery)}
                placeholder="Search datasets (e.g. persuasion, psychology, negotiation) or paste HF URL..."
              />
              <Input
                className="w-64"
                value={hfKeywords}
                onChange={(e) => setHfKeywords(e.target.value)}
                placeholder="Row filter keywords (comma-sep)"
                title="Only keep rows containing at least one of these keywords"
              />
              <Input
                className="w-24"
                value={maxRows}
                onChange={(e) => setMaxRows(e.target.value)}
                title="Max matching rows to import"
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
                  <Filter className="h-4 w-4" /> Mine &amp; Import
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
                <pre className="max-h-48 overflow-auto rounded-lg border border-border bg-card p-3 font-mono text-xs whitespace-pre-wrap">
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
                      <Download className="h-3.5 w-3.5" />{" "}
                      {hfKeywords.trim() ? "Mine Slice" : "Import"}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* TAB 4: UPLOAD DOCS / NOTES */}
      {tab === "upload" && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FolderUp className="h-4 w-4" />
              Import Books, Transcripts, Notes or JSONL (.pdf, .md, .txt, .csv, .jsonl)
            </CardTitle>
            <CardDescription>
              Import existing training files directly, or upload raw PDFs/notes and convert them into structured Scenario → Strategist pairs on the <strong>Build Custom Skill</strong> tab.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="space-y-1.5 max-w-md">
              <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Dataset / Source Corpus Name
              </label>
              <Input
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                placeholder="behavioral-frameworks-notes"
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
                    placeholder="~/Documents/strategy-notes"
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
