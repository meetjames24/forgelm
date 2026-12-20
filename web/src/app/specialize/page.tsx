"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Loader2,
  PackageOpen,
  Play,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export default function SpecializePage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [datasets, setDatasets] = useState<any[]>([]);
  const [versions, setVersions] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);

  const [datasetId, setDatasetId] = useState<string>(selection.datasetId || "");
  const [baseVersionId, setBaseVersionId] = useState<string>(selection.versionId || "");
  const [goal, setGoal] = useState<string>(
    "Respond accurately and concisely on this domain task without overfitting."
  );
  const [runMode, setRunMode] = useState<"apo_and_sft" | "apo_only">("apo_and_sft");

  const [eda, setEda] = useState<any>(null);
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [healing, setHealing] = useState<boolean>(false);
  const [launching, setLaunching] = useState<boolean>(false);
  const [msg, setMsg] = useState<string>("");

  const reload = async () => {
    const [dsList, mvList, jbList] = await Promise.all([
      apiFetch("/api/datasets"),
      apiFetch("/api/model-versions"),
      apiFetch("/api/jobs"),
    ]);
    setDatasets(dsList);
    setVersions(mvList);
    setJobs(jbList);

    if (!datasetId && dsList.length > 0) {
      setDatasetId(dsList[0].id);
    }
    if (!baseVersionId && mvList.length > 0) {
      const base =
        mvList.find((v: any) => v.stage === "base" && v.params_b <= 1.0) ||
        mvList.find((v: any) => v.stage === "base") ||
        mvList[0];
      setBaseVersionId(base.id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
    const timer = setInterval(() => reload().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, []);

  const runAnalysis = async (dsOverride?: string, mvOverride?: string) => {
    const targetDs = dsOverride || datasetId;
    const targetMv = mvOverride || baseVersionId;
    if (!targetDs) return;
    setAnalyzing(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/specializer/analyze", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: targetDs,
          goal,
          base_version_id: targetMv || null,
        }),
      });
      setEda(res);
      if (res.strategy?.mode === "apo_only") {
        setRunMode("apo_only");
      } else {
        setRunMode("apo_and_sft");
      }
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setAnalyzing(false);
    }
  };

  useEffect(() => {
    if (datasetId && baseVersionId && !eda) {
      runAnalysis(datasetId, baseVersionId).catch(() => {});
    }
  }, [datasetId, baseVersionId]);

  const handleHealSchema = async () => {
    if (!datasetId) return;
    setHealing(true);
    setMsg("");
    try {
      const healed = await apiFetch("/api/specializer/heal-dataset", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: datasetId,
          balance_minority: (eda?.specializer_profile?.imbalance_ratio || 1) >= 3.0,
        }),
      });
      setDatasetId(healed.id);
      setMsg(`Schema Doctor created cleaned dataset "${healed.name}" with group-disjoint splits.`);
      await reload();
      await runAnalysis(healed.id, baseVersionId);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setHealing(false);
    }
  };

  const handleLaunchAutopilot = async () => {
    if (!datasetId || !baseVersionId) return;
    setLaunching(true);
    setMsg("");
    try {
      await apiFetch("/api/specializer/run", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: datasetId,
          base_version_id: baseVersionId,
          goal,
          run_sft: runMode === "apo_and_sft",
          sft_steps: 20,
          max_eval_samples: 8,
        }),
      });
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setLaunching(false);
    }
  };

  const latestSpecJob = useMemo(
    () => jobs.find((j) => j.job_type === "specialize"),
    [jobs]
  );

  const specMeta = useMemo(() => {
    if (!latestSpecJob) return null;
    try {
      return JSON.parse(latestSpecJob.latest_metrics_json || "{}");
    } catch {
      return null;
    }
  }, [latestSpecJob]);

  const isSpecRunning =
    latestSpecJob && (latestSpecJob.status === "running" || latestSpecJob.status === "queued");
  const auditReport = specMeta?.audit;
  const baseCandidates = versions.filter((v) => v.stage !== "quant");
  const specProfile = eda?.specializer_profile;
  const hazards: any[] = specProfile?.schema_hazards || [];

  return (
    <div className="space-y-6">
      {/* FOCUSED PAGE HEADER */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-primary">
            <Sparkles className="h-3.5 w-3.5" /> Guided Model Specializer
          </div>
          <h1 className="mt-1 text-2xl font-extrabold tracking-tight">
            Specialize an AI Model on Your Data
          </h1>
          <p className="mt-1 text-sm text-muted-foreground max-w-2xl">
            Checks your dataset for leakage and skew, tests Prompt Optimization first, runs LoRA fine-tuning, and verifies real held-out gains with an independent Auditor.
          </p>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-primary/40 bg-primary/10 px-4 py-3 text-sm font-medium text-foreground">
          {msg}
        </div>
      )}

      {/* STEP 1: SINGLE CLEAN INPUT CARD */}
      <Card>
        <CardHeader className="pb-4">
          <CardTitle>1. Choose Your Data, Base Model &amp; Goal</CardTitle>
          <CardDescription>
            Pick an imported dataset and a local base model to inspect data hygiene and recommended adaptation strategy.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-sm">
                <label className="font-semibold">Dataset</label>
                <Link href="/datasets" className="text-xs font-semibold text-primary hover:underline">
                  + Import Dataset
                </Link>
              </div>
              <select
                value={datasetId}
                onChange={(e) => {
                  setDatasetId(e.target.value);
                  runAnalysis(e.target.value, baseVersionId);
                }}
                className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.train_rows} train / {d.val_rows} val · {d.format})
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-sm">
                <label className="font-semibold">Base Model (On This Mac)</label>
                <Link href="/models" className="text-xs font-semibold text-primary hover:underline">
                  + Pull Model
                </Link>
              </div>
              <select
                value={baseVersionId}
                onChange={(e) => {
                  setBaseVersionId(e.target.value);
                  runAnalysis(datasetId, e.target.value);
                }}
                className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
              >
                {baseCandidates.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name} ({v.quant_format})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="text-sm font-semibold">Plain-English Task Goal</label>
            <div className="flex flex-wrap gap-2">
              <Input
                className="flex-1 min-w-[260px]"
                value={goal}
                onChange={(e) => setGoal(e.target.value)}
                placeholder="e.g. Extract structured clinical answers accurately without hallucinating"
              />
              <Button
                variant="secondary"
                onClick={() => runAnalysis()}
                disabled={analyzing || !datasetId}
              >
                {analyzing ? "Analyzing..." : "Refresh Analysis"}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* STEP 2: DATA HYGIENE SAFEGUARDS & LAUNCH */}
      {eda && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>2. Automated Safeguards &amp; Strategy</CardTitle>
                <CardDescription>
                  Pre-training checks on <strong>{eda.dataset_name}</strong> ({eda.train_rows} train /{" "}
                  {eda.val_rows} held-out validation rows)
                </CardDescription>
              </div>
              <Badge variant={eda.split_audit?.leak_free ? "success" : "warning"}>
                {eda.split_audit?.leak_free ? "Split Leak-Free" : "Overlap Detected"}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="grid gap-3.5 md:grid-cols-3">
              <div className="rounded-xl border border-border bg-muted/40 p-4 space-y-1">
                <div className="text-xs font-bold uppercase tracking-wide text-muted-foreground">
                  Leakage Check
                </div>
                <div className="text-sm font-bold text-foreground">
                  {eda.split_audit?.leak_free
                    ? "Zero Train/Val Overlap"
                    : `${eda.split_audit?.exact_row_overlap} Overlaps Found`}
                </div>
                <p className="text-xs text-muted-foreground">
                  Group-disjoint partitioning keeps related documents and entities in a single split.
                </p>
              </div>

              <div className="rounded-xl border border-border bg-muted/40 p-4 space-y-1">
                <div className="text-xs font-bold uppercase tracking-wide text-muted-foreground">
                  Locked Task Metric
                </div>
                <div className="text-sm font-bold text-foreground uppercase">
                  {specProfile?.recommended_metric?.replace(/_/g, " ") || "Token F1"}
                </div>
                <p className="text-xs text-muted-foreground">
                  {specProfile?.metric_reason}
                </p>
              </div>

              <div className="rounded-xl border border-border bg-muted/40 p-4 space-y-1">
                <div className="text-xs font-bold uppercase tracking-wide text-muted-foreground">
                  Context Window Fit
                </div>
                <div className="text-sm font-bold text-foreground">
                  Max {eda.token_stats?.max_tokens || 0} / {eda.model_context_length} tokens
                </div>
                <p className="text-xs text-muted-foreground">
                  {eda.context_exceeded
                    ? "Outliers exceed model context—run Schema Doctor below."
                    : "95th percentile fits cleanly without silent truncation."}
                </p>
              </div>
            </div>

            {hazards.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-600/40 bg-amber-500/15 p-4">
                <div className="space-y-1 text-sm text-amber-950 dark:text-amber-100 max-w-2xl">
                  <div className="font-bold flex items-center gap-1.5">
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                    Schema Doctor Found {hazards.length} Improvable Formatting Issue(s)
                  </div>
                  {hazards.map((h, i) => (
                    <div key={i} className="text-xs">
                      • {h.message}
                    </div>
                  ))}
                </div>
                <Button size="sm" variant="outline" onClick={handleHealSchema} disabled={healing}>
                  <Wrench className="h-3.5 w-3.5" />
                  {healing ? "Healing..." : "Auto-Heal Dataset"}
                </Button>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-border bg-muted/30 p-4">
              <div className="space-y-1.5">
                <div className="text-sm font-bold">{eda.strategy?.label}</div>
                <div className="flex flex-wrap gap-4 text-sm">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="radio"
                      checked={runMode === "apo_only"}
                      onChange={() => setRunMode("apo_only")}
                    />
                    <span>Prompt Optimization Only (~25s · $0)</span>
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="radio"
                      checked={runMode === "apo_and_sft"}
                      onChange={() => setRunMode("apo_and_sft")}
                    />
                    <span>Prompt Optimization + LoRA Fine-Tune (~2–3 min)</span>
                  </label>
                </div>
              </div>

              <Button
                size="lg"
                onClick={handleLaunchAutopilot}
                disabled={launching || Boolean(isSpecRunning)}
              >
                {isSpecRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Running Autopilot...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" /> Run Specializer &amp; Auditor
                  </>
                )}
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* LIVE PROGRESS OR INDEPENDENT AUDITOR VERDICT */}
      {latestSpecJob && (
        <Card className="border-2 border-primary/40">
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck className="h-5 w-5 text-primary" />
                3. Independent Auditor Verdict
              </CardTitle>
              <Badge
                variant={
                  latestSpecJob.status === "completed"
                    ? auditReport?.verdict === "HARD_VETO"
                      ? "destructive"
                      : "success"
                    : latestSpecJob.status === "failed"
                    ? "destructive"
                    : "default"
                }
              >
                {isSpecRunning
                  ? `Step ${latestSpecJob.current_step}/${latestSpecJob.total_steps}`
                  : auditReport?.verdict?.replace(/_/g, " ") || latestSpecJob.status}
              </Badge>
            </div>
            <CardDescription>
              {specMeta?.stage_label || latestSpecJob.name}
            </CardDescription>
          </CardHeader>

          <CardContent className="space-y-4">
            {isSpecRunning && (
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-secondary">
                <div
                  className="h-full bg-primary transition-all duration-500"
                  style={{
                    width: `${Math.max(Math.round((latestSpecJob.progress || 0.1) * 100), 10)}%`,
                  }}
                />
              </div>
            )}

            {auditReport && (
              <>
                <div className="grid gap-3 sm:grid-cols-3">
                  <div className="rounded-xl border border-border bg-muted/40 p-4">
                    <div className="text-xs font-semibold text-muted-foreground">
                      1. Untuned Base Model
                    </div>
                    <div className="mt-1 text-2xl font-extrabold font-mono">
                      {auditReport.scores?.zero_shot_baseline ?? 0}%
                    </div>
                    <div className="text-xs text-muted-foreground uppercase">
                      Held-Out {auditReport.metric}
                    </div>
                  </div>

                  <div className="rounded-xl border border-border bg-muted/40 p-4">
                    <div className="text-xs font-semibold text-muted-foreground">
                      2. Prompt-Optimized (APO)
                    </div>
                    <div className="mt-1 text-2xl font-extrabold font-mono">
                      {auditReport.scores?.apo_prompt_optimized !== null &&
                      auditReport.scores?.apo_prompt_optimized !== undefined
                        ? `${auditReport.scores.apo_prompt_optimized}%`
                        : "—"}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      Few-shot + constraints ($0)
                    </div>
                  </div>

                  <div className="rounded-xl border border-primary/40 bg-primary/10 p-4">
                    <div className="text-xs font-semibold text-primary">
                      3. LoRA Fine-Tuned Weights
                    </div>
                    <div className="mt-1 text-2xl font-extrabold font-mono">
                      {auditReport.scores?.lora_fine_tuned !== null &&
                      auditReport.scores?.lora_fine_tuned !== undefined
                        ? `${auditReport.scores.lora_fine_tuned}%`
                        : "Skipped (APO mode)"}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      Winner: <strong>{auditReport.winner?.mode?.replace(/_/g, " ")}</strong>
                    </div>
                  </div>
                </div>

                <div className="space-y-2 rounded-xl border border-border bg-muted/25 p-4">
                  <div className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
                    Verified Execution Receipts
                  </div>
                  <div className="grid gap-2 md:grid-cols-2">
                    {(auditReport.checks || []).map((chk: any, idx: number) => (
                      <div key={idx} className="flex items-start gap-2 text-xs">
                        {chk.passed ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                        ) : (
                          <AlertTriangle className="h-4 w-4 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                        )}
                        <div>
                          <span className="font-bold">{chk.check}:</span>{" "}
                          <span className="text-muted-foreground">{chk.detail}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <span className="text-xs text-muted-foreground">
                    Certified Winner Version: <code>{auditReport.winner?.version_id}</code>
                  </span>
                  <div className="flex gap-2">
                    <Button
                      variant="outline"
                      onClick={() => {
                        setSelection({ versionId: auditReport.winner?.version_id });
                        router.push("/evals");
                      }}
                    >
                      View Full Scorecard
                    </Button>
                    <Button
                      onClick={() => {
                        setSelection({ versionId: auditReport.winner?.version_id });
                        router.push("/exports");
                      }}
                    >
                      <PackageOpen className="h-4 w-4" /> Distribute Winner <ArrowRight className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
              </>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
