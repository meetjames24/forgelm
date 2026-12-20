"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  Check,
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
import {
  formatDatasetDisplay,
  formatMetricName,
  formatModelDisplay,
  formatParams,
} from "@/lib/format";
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
      const preferredDs =
        dsList.find((d: any) => /alpaca|ultrachat/i.test(d.name)) ||
        dsList.find((d: any) => d.format === "chatml" || d.format === "alpaca") ||
        dsList[0];
      setDatasetId(preferredDs.id);
    }
    if (!baseVersionId && mvList.length > 0) {
      const base =
        mvList.find((v: any) => v.stage === "base" && !/nvfp4/i.test(v.name) && v.params_b >= 0.1 && v.params_b <= 4.5) ||
        mvList.find((v: any) => v.stage === "base" && !/nvfp4/i.test(v.name)) ||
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
      setRunMode(res.strategy?.mode === "apo_only" ? "apo_only" : "apo_and_sft");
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

  const baseCandidates = useMemo(() => {
    return versions
      .filter((v) => v.stage === "base" || v.stage === "pretrain")
      .filter((v) => !/nvfp4/i.test(v.name))
      .sort((a, b) => (a.params_b || 0) - (b.params_b || 0));
  }, [versions]);

  const orderedDatasets = useMemo(() => {
    return [...datasets].sort((a, b) => {
      const aInst = a.format === "chatml" || a.format === "alpaca" ? 1 : 0;
      const bInst = b.format === "chatml" || b.format === "alpaca" ? 1 : 0;
      if (aInst !== bInst) return bInst - aInst;
      return (b.train_rows || 0) - (a.train_rows || 0);
    });
  }, [datasets]);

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
  const specProfile = eda?.specializer_profile;
  const hazards: any[] = specProfile?.schema_hazards || [];

  return (
    <div className="space-y-6">
      {/* HEADER */}
      <div>
        <div className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/25 bg-indigo-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:text-indigo-300">
          <Sparkles className="h-3 w-3" /> Guided Model Specializer
        </div>
        <h1 className="mt-2 text-2xl font-bold tracking-tight text-foreground">
          Specialize a Model on Your Data
        </h1>
        <p className="mt-0.5 text-sm text-muted-foreground max-w-2xl">
          Audits train/val splits for leakage, tests zero-cost Prompt Optimization first, runs LoRA fine-tuning, and verifies held-out gains with an independent Auditor.
        </p>
      </div>

      {msg && (
        <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm font-medium shadow-sm">
          {msg}
        </div>
      )}

      {/* STEP 1: CLEAN SELECTION TILES */}
      <Card>
        <CardHeader className="pb-4">
          <CardTitle>1. Select Base Model, Dataset &amp; Goal</CardTitle>
          <CardDescription>
            Click a local model and an imported dataset to run automated pre-training diagnostics.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="grid gap-5 lg:grid-cols-2">
            {/* BASE MODEL TILES */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  Base Model (On This Mac)
                </label>
                <Link href="/models" className="text-xs font-semibold text-foreground hover:underline">
                  + Pull Model
                </Link>
              </div>
              <div className="space-y-2">
                {baseCandidates.map((v) => {
                  const active = baseVersionId === v.id;
                  const disp = formatModelDisplay(v.name, {
                    modelId: v.model_id,
                    stage: v.stage,
                    quantFormat: v.quant_format,
                  });
                  return (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => {
                        setBaseVersionId(v.id);
                        runAnalysis(datasetId, v.id);
                      }}
                      className={`flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
                        active
                          ? "border-primary bg-muted/60 ring-1 ring-primary"
                          : "border-border bg-card hover:bg-muted/35"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-semibold text-foreground truncate">
                          {disp.title}
                        </div>
                        <div className="text-xs text-muted-foreground truncate">
                          {disp.subtitle}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <Badge variant="secondary">{formatParams(v.params_b)}</Badge>
                        <Badge variant="outline">{disp.formatLabel}</Badge>
                        {active && (
                          <span className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                            <Check className="h-3 w-3" />
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* DATASET TILES */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  Training Dataset
                </label>
                <Link href="/datasets" className="text-xs font-semibold text-foreground hover:underline">
                  + Import Dataset
                </Link>
              </div>
              <div className="space-y-2 max-h-[224px] overflow-y-auto pr-0.5">
                {orderedDatasets.map((d) => {
                  const active = datasetId === d.id;
                  const disp = formatDatasetDisplay(d);
                  return (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => {
                        setDatasetId(d.id);
                        runAnalysis(d.id, baseVersionId);
                      }}
                      className={`flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
                        active
                          ? "border-primary bg-muted/60 ring-1 ring-primary"
                          : "border-border bg-card hover:bg-muted/35"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-semibold text-foreground truncate">
                          {disp.title}
                        </div>
                        <div className="text-xs text-muted-foreground truncate">
                          {d.train_rows} train / {d.val_rows} val rows · {disp.source}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <Badge variant="outline">{d.format}</Badge>
                        {active && (
                          <span className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                            <Check className="h-3 w-3" />
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="space-y-1.5 border-t border-border pt-4">
            <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Task Objective
            </label>
            <div className="flex flex-wrap gap-2">
              <Input
                className="flex-1 min-w-[260px]"
                value={goal}
                onChange={(e) => setGoal(e.target.value)}
                placeholder="e.g. Answer clinical or domain questions concisely without hallucinating"
              />
              <Button
                variant="secondary"
                onClick={() => runAnalysis()}
                disabled={analyzing || !datasetId}
              >
                {analyzing ? "Analyzing..." : "Re-Analyze"}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* STEP 2: SAFEGUARDS & RUNNER */}
      {eda && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>2. Data Hygiene Safeguards &amp; Launch</CardTitle>
                <CardDescription>
                  Automated diagnostics on{" "}
                  <strong>{formatDatasetDisplay({ name: eda.dataset_name }).title}</strong> ({eda.train_rows} train /{" "}
                  {eda.val_rows} held-out validation rows)
                </CardDescription>
              </div>
              <Badge variant={eda.split_audit?.leak_free ? "success" : "warning"}>
                {eda.split_audit?.leak_free ? "✓ Zero Split Leakage" : "Overlap Detected"}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3.5 md:grid-cols-3">
              <div className="rounded-xl border border-border bg-muted/35 p-4 space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Split Integrity
                </div>
                <div className="text-base font-bold text-foreground">
                  {eda.split_audit?.leak_free
                    ? "0 Leaked Entities"
                    : `${eda.split_audit?.exact_row_overlap} Overlaps`}
                </div>
                <p className="text-xs text-muted-foreground">
                  Group-disjoint split isolates documents &amp; stems to one partition.
                </p>
              </div>

              <div className="rounded-xl border border-border bg-muted/35 p-4 space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Locked Eval Metric
                </div>
                <div className="text-base font-bold text-foreground">
                  {formatMetricName(specProfile?.recommended_metric)}
                </div>
                <p className="text-xs text-muted-foreground line-clamp-2">
                  {specProfile?.metric_reason}
                </p>
              </div>

              <div className="rounded-xl border border-border bg-muted/35 p-4 space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Context Budget
                </div>
                <div className="text-base font-bold text-foreground">
                  {eda.token_stats?.max_tokens || 0} / {eda.model_context_length} tok
                </div>
                <p className="text-xs text-muted-foreground">
                  {eda.context_exceeded
                    ? "Outliers exceed context window—run Schema Doctor."
                    : "All examples fit cleanly without truncation."}
                </p>
              </div>
            </div>

            {hazards.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-600/30 bg-amber-500/10 p-4">
                <div className="space-y-1 text-sm text-amber-950 dark:text-amber-100 max-w-2xl">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                    Schema Doctor detected {hazards.length} improvable formatting pattern(s)
                  </div>
                  {hazards.map((h, i) => (
                    <div key={i} className="text-xs opacity-90">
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
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setRunMode("apo_only")}
                  className={`rounded-lg border px-3.5 py-2 text-left text-xs transition-all ${
                    runMode === "apo_only"
                      ? "border-primary bg-card font-semibold ring-1 ring-primary"
                      : "border-border bg-card/60 text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <div>Prompt Optimization Only</div>
                  <div className="text-[11px] text-muted-foreground font-normal">~25 sec · Free</div>
                </button>

                <button
                  type="button"
                  onClick={() => setRunMode("apo_and_sft")}
                  className={`rounded-lg border px-3.5 py-2 text-left text-xs transition-all ${
                    runMode === "apo_and_sft"
                      ? "border-primary bg-card font-semibold ring-1 ring-primary"
                      : "border-border bg-card/60 text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <div>Prompt Optimization + LoRA Fine-Tune</div>
                  <div className="text-[11px] text-muted-foreground font-normal">
                    ~2 min · Full baseline comparison
                  </div>
                </button>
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

      {/* STEP 3: INDEPENDENT AUDITOR VERDICT */}
      {latestSpecJob && (
        <Card>
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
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
                  ? `Running Step ${latestSpecJob.current_step}/${latestSpecJob.total_steps}`
                  : auditReport?.verdict?.replace(/_/g, " ") || latestSpecJob.status}
              </Badge>
            </div>
            <CardDescription>{specMeta?.stage_label || latestSpecJob.name}</CardDescription>
          </CardHeader>

          <CardContent className="space-y-4">
            {isSpecRunning && (
              <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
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
                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <div className="text-xs font-medium text-muted-foreground">
                      1. Untuned Base Model
                    </div>
                    <div className="mt-1 text-2xl font-bold font-mono">
                      {auditReport.scores?.zero_shot_baseline ?? 0}%
                    </div>
                    <div className="text-[11px] text-muted-foreground">
                      Held-out {formatMetricName(auditReport.metric)}
                    </div>
                  </div>

                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <div className="text-xs font-medium text-muted-foreground">
                      2. Prompt-Optimized (APO)
                    </div>
                    <div className="mt-1 text-2xl font-bold font-mono">
                      {auditReport.scores?.apo_prompt_optimized !== null &&
                      auditReport.scores?.apo_prompt_optimized !== undefined
                        ? `${auditReport.scores.apo_prompt_optimized}%`
                        : "—"}
                    </div>
                    <div className="text-[11px] text-muted-foreground">
                      Few-shot + output constraints
                    </div>
                  </div>

                  <div className="rounded-xl border border-emerald-600/30 bg-emerald-500/[0.08] p-4">
                    <div className="text-xs font-semibold text-emerald-800 dark:text-emerald-300">
                      3. LoRA Fine-Tuned Weights
                    </div>
                    <div className="mt-1 text-2xl font-bold font-mono">
                      {auditReport.scores?.lora_fine_tuned !== null &&
                      auditReport.scores?.lora_fine_tuned !== undefined
                        ? `${auditReport.scores.lora_fine_tuned}%`
                        : "APO Mode"}
                    </div>
                    <div className="text-[11px] text-muted-foreground">
                      Selected Winner:{" "}
                      <strong className="text-foreground">
                        {auditReport.winner?.mode?.replace(/_/g, " ")}
                      </strong>
                    </div>
                  </div>
                </div>

                <div className="space-y-2 rounded-xl border border-border bg-muted/25 p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Cryptographic Execution Receipts
                  </div>
                  <div className="grid gap-2 md:grid-cols-2">
                    {(auditReport.checks || []).map((chk: any, idx: number) => (
                      <div key={idx} className="flex items-start gap-2 text-xs">
                        {chk.passed ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                        ) : (
                          <AlertTriangle className="h-4 w-4 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                        )}
                        <div>
                          <span className="font-semibold text-foreground">{chk.check}:</span>{" "}
                          <span className="text-muted-foreground">{chk.detail}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <span className="text-xs text-muted-foreground">
                    Certified Winner Checkpoint: <code>{auditReport.winner?.version_id}</code>
                  </span>
                  <div className="flex gap-2">
                    <Button
                      variant="outline"
                      onClick={() => {
                        setSelection({ versionId: auditReport.winner?.version_id });
                        router.push("/evals");
                      }}
                    >
                      Open Scorecard
                    </Button>
                    <Button
                      onClick={() => {
                        setSelection({ versionId: auditReport.winner?.version_id });
                        router.push("/exports");
                      }}
                    >
                      <PackageOpen className="h-4 w-4" /> Distribute Winner{" "}
                      <ArrowRight className="h-4 w-4" />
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
