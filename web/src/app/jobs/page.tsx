"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  BarChart3,
  CheckCircle2,
  ExternalLink,
  GitBranch,
  PackageOpen,
  RotateCcw,
  Send,
  ShieldAlert,
  Square,
  Swords,
  Trash2,
} from "lucide-react";
import { WS_BASE, apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

function MiniLineChart({
  data,
  field,
  label,
  color,
}: {
  data: any[];
  field: string;
  label: string;
  color: string;
}) {
  const pts = data
    .filter((d) => typeof d[field] === "number" && !Number.isNaN(d[field]))
    .map((d) => ({ x: Number(d.step || 0), y: Number(d[field]) }));
  if (pts.length === 0) {
    return (
      <div className="rounded-lg border border-border bg-muted/40 p-3 text-xs text-muted-foreground">
        {label}: waiting for first step...
      </div>
    );
  }
  const minX = Math.min(...pts.map((p) => p.x));
  const maxX = Math.max(...pts.map((p) => p.x), minX + 1);
  const minY = Math.min(...pts.map((p) => p.y));
  const maxY = Math.max(...pts.map((p) => p.y), minY + 1e-6);

  const poly = pts
    .map((p) => {
      const sx = ((p.x - minX) / (maxX - minX)) * 260 + 10;
      const sy = 75 - ((p.y - minY) / (maxY - minY)) * 60;
      return `${sx.toFixed(1)},${sy.toFixed(1)}`;
    })
    .join(" ");

  const latest = pts[pts.length - 1].y;

  return (
    <div className="rounded-lg border border-border bg-muted/40 p-3">
      <div className="flex items-center justify-between text-xs mb-1">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono font-semibold">{latest}</span>
      </div>
      <svg viewBox="0 0 280 85" className="w-full h-20">
        <polyline fill="none" stroke={color} strokeWidth="2" points={poly} />
      </svg>
    </div>
  );
}

const JOB_FILTERS = [
  { id: "train", label: "Training Runs" },
  { id: "pull", label: "Model Downloads" },
  { id: "eval", label: "Benchmarks" },
  { id: "surgery", label: "Compiles & Merges" },
  { id: "all", label: "All Tasks" },
];

export default function JobsPage() {
  const router = useRouter();
  const { setSelection } = useWorkflow();

  const [jobs, setJobs] = useState<any[]>([]);
  const [jobFilter, setJobFilter] = useState<string>("train");
  const [selected, setSelected] = useState<any>(null);
  const [metrics, setMetrics] = useState<any[]>([]);
  const [logs, setLogs] = useState<string>("");
  const [checkpoints, setCheckpoints] = useState<any[]>([]);

  const [quickPrompt, setQuickPrompt] = useState<string>(
    "Explain what you do best in two clear sentences."
  );
  const [quickReply, setQuickReply] = useState<string>("");
  const [testingChat, setTestingChat] = useState<boolean>(false);
  const [msg, setMsg] = useState("");

  const selectJob = async (job: any) => {
    setSelected(job);
    setQuickReply("");
    setMetrics(JSON.parse(job.metrics_history_json || "[]"));
    if (job.output_version_id) {
      setSelection({ versionId: job.output_version_id, versionName: job.name });
    }
    const [detail, ckpts] = await Promise.all([
      apiFetch(`/api/jobs/${job.id}`),
      apiFetch(`/api/jobs/${job.id}/checkpoints`),
    ]);
    setLogs(detail.log_tail || "");
    setCheckpoints(ckpts || []);
  };

  const reloadJobs = async () => {
    const list = await apiFetch("/api/jobs");
    setJobs(list);
    if (!selected && list.length > 0) {
      const firstTrain = list.find((j: any) => j.job_type === "train") || list[0];
      selectJob(firstTrain);
    } else if (selected) {
      const updated = list.find((x: any) => x.id === selected.id);
      if (updated) {
        setSelected(updated);
      }
    }
  };

  useEffect(() => {
    reloadJobs().catch(() => {});
    const timer = setInterval(() => reloadJobs().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!selected) return;
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(`${WS_BASE}/ws/jobs/${selected.id}`);
      ws.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        if (data.metrics) setMetrics(data.metrics);
        if (data.log_append) setLogs((prev) => prev + data.log_append);
        setSelected((prev: any) =>
          prev && prev.id === data.job_id
            ? {
                ...prev,
                status: data.status,
                progress: data.progress,
                current_step: data.current_step,
                total_steps: data.total_steps,
              }
            : prev
        );
      };
    } catch {
      // ignore ws errors
    }
    return () => {
      if (ws) ws.close();
    };
  }, [selected?.id]);

  const filteredJobs = useMemo(() => {
    return jobs.filter((j) => {
      if (jobFilter === "all") return true;
      if (jobFilter === "train")
        return j.job_type === "train" || j.job_type === "specialize" || j.job_type === "cloud_smoke";
      if (jobFilter === "surgery") return j.job_type === "quantize" || j.job_type === "merge";
      return j.job_type === jobFilter;
    });
  }, [jobs, jobFilter]);

  const handleCancel = async (id: string) => {
    await apiFetch(`/api/jobs/${id}/cancel`, { method: "POST" });
    setMsg(`Stopped/dismissed job ${id}`);
    await reloadJobs();
  };

  const handleResume = async (id: string) => {
    const res = await apiFetch(`/api/jobs/${id}/resume`, { method: "POST" });
    setMsg(`Resumed from checkpoint as job ${res.id}`);
    await reloadJobs();
    selectJob(res);
  };

  const handleConfirmCloud = async (job: any) => {
    try {
      const res = await apiFetch(`/api/cloud/jobs/${job.id}/confirm`, {
        method: "POST",
        body: JSON.stringify({ confirm_token: job.confirm_token }),
      });
      setMsg(`Confirmed cloud launch for ${res.id}`);
      await reloadJobs();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const runInlineQuickTest = async (versionId: string) => {
    if (!quickPrompt.trim()) return;
    setTestingChat(true);
    try {
      const res = await apiFetch(`/api/model-versions/${versionId}/generate`, {
        method: "POST",
        body: JSON.stringify({ prompt: quickPrompt, max_tokens: 96 }),
      });
      setQuickReply(res.response || "(empty response)");
    } catch (e: any) {
      setQuickReply(`Error: ${e.message}`);
    } finally {
      setTestingChat(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Training Runs &amp; Background Tasks</h1>
          <p className="text-sm text-muted-foreground">
            Watch live training curves, then test, benchmark, or compile your finished model in one click
          </p>
        </div>
        <a
          href="http://127.0.0.1:5001"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 text-xs text-primary hover:underline"
        >
          Open MLflow History (:5001) <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </div>

      {msg && (
        <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-2 text-xs">
          {msg}
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-1">
          <CardHeader className="pb-3 space-y-2">
            <CardTitle className="text-base">Task List ({filteredJobs.length})</CardTitle>
            <div className="flex flex-wrap gap-1">
              {JOB_FILTERS.map((f) => (
                <button
                  key={f.id}
                  onClick={() => setJobFilter(f.id)}
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                    jobFilter === f.id
                      ? "bg-primary text-primary-foreground"
                      : "bg-secondary text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </CardHeader>
          <CardContent className="space-y-2 max-h-[70vh] overflow-y-auto">
            {filteredJobs.map((j) => (
              <div
                key={j.id}
                onClick={() => selectJob(j)}
                className={`cursor-pointer rounded-lg border p-3 text-xs transition-colors ${
                  selected?.id === j.id
                    ? "border-primary bg-primary/10"
                    : "border-border hover:bg-accent"
                }`}
              >
                <div className="flex items-center justify-between gap-2 font-medium">
                  <span className="truncate">{j.name}</span>
                  <Badge
                    variant={
                      j.status === "completed"
                        ? "success"
                        : j.status === "failed"
                        ? "destructive"
                        : j.status === "awaiting_confirm"
                        ? "warning"
                        : "default"
                    }
                  >
                    {j.status}
                  </Badge>
                </div>
                <div className="mt-1 text-muted-foreground">
                  Engine: <strong>{j.engine}</strong> · Step {j.current_step}/{j.total_steps}
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded bg-secondary">
                  <div
                    className="h-full bg-primary transition-all"
                    style={{
                      width: `${
                        j.status === "completed"
                          ? 100
                          : (j.progress || 0) <= 1 && (j.progress || 0) > 0
                          ? Math.round((j.progress || 0) * 100)
                          : Math.min(Math.round(j.progress || 0), 100)
                      }%`,
                    }}
                  />
                </div>
              </div>
            ))}
          </CardContent>
        </Card>

        <div className="xl:col-span-2 space-y-4">
          {selected ? (
            <Card>
              <CardHeader className="pb-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle className="text-base">{selected.name}</CardTitle>
                    <CardDescription className="flex flex-wrap items-center gap-2 mt-1">
                      <span>Engine: {selected.engine}</span>
                      <span>· Hardware: {selected.compute_target}</span>
                      { selected.parent_version_id && (
                        <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-300 font-medium">
                          <GitBranch className="h-3 w-3" /> Fine-tuned from base ({selected.parent_version_id})
                        </span>
                      )}
                    </CardDescription>
                  </div>
                  <div className="flex gap-2">
                    {selected.status === "running" && (
                      <Button
                        size="sm"
                        variant="destructive"
                        onClick={() => handleCancel(selected.id)}
                      >
                        <Square className="h-3.5 w-3.5" /> Stop Run
                      </Button>
                    )}
                    {checkpoints.length > 0 && selected.status !== "running" && (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => handleResume(selected.id)}
                      >
                        <RotateCcw className="h-3.5 w-3.5" /> Resume From Checkpoint
                      </Button>
                    )}
                  </div>
                </div>
              </CardHeader>

              <CardContent className="space-y-4">
                {/* CRYSTAL-CLEAR POST-TRAINING "WHAT TO DO NEXT" GUIDE */}
                {selected.status === "completed" && selected.output_version_id && (
                  <div className="rounded-xl border border-emerald-600/40 bg-emerald-500/10 p-4 space-y-3 text-xs">
                    <div className="flex items-center gap-2 text-sm font-bold text-emerald-800 dark:text-emerald-200">
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                      Model Ready! Here Is How to Test, Benchmark &amp; Use It:
                    </div>

                    {/* Step 1: Instant Inline Quick Prompt Test */}
                    <div className="rounded-lg border border-border bg-card p-3 space-y-2">
                      <div className="font-semibold text-foreground">
                        1. Quick Sanity Check — Send a Test Prompt Right Now:
                      </div>
                      <div className="flex gap-2">
                        <Input
                          value={quickPrompt}
                          onChange={(e) => setQuickPrompt(e.target.value)}
                          placeholder="Ask your trained model anything..."
                        />
                        <Button
                          size="sm"
                          disabled={testingChat}
                          onClick={() => runInlineQuickTest(selected.output_version_id)}
                        >
                          <Send className="h-3.5 w-3.5" />
                          {testingChat ? "Generating..." : "Test Model"}
                        </Button>
                      </div>
                      {quickReply && (
                        <div className="rounded border border-border bg-muted/50 p-2.5 text-foreground whitespace-pre-wrap">
                          {quickReply}
                        </div>
                      )}
                    </div>

                    {/* Steps 2, 3, 4: Automated Benchmarks, Blind A/B Arena, & Compile for LM Studio */}
                    <div className="grid gap-2.5 md:grid-cols-3">
                      <div className="rounded-lg border border-border bg-card p-3 flex flex-col justify-between space-y-2">
                        <div>
                          <div className="font-semibold text-foreground">2. Score &amp; Save Scorecard</div>
                          <p className="text-[11px] text-muted-foreground mt-0.5">
                            Run Leaderboard v2 (MMLU-Pro, GPQA, MATH), HumanEval coding &amp; BFCL tool use and save to its permanent scorecard.
                          </p>
                        </div>
                        <Button
                          size="sm"
                          className="w-full"
                          onClick={() => {
                            setSelection({
                              versionId: selected.output_version_id,
                              versionName: selected.name,
                            });
                            router.push("/evals");
                          }}
                        >
                          <BarChart3 className="h-3.5 w-3.5" /> Open Scorecard &amp; Evals
                        </Button>
                      </div>

                      <div className="rounded-lg border border-border bg-card p-3 flex flex-col justify-between space-y-2">
                        <div>
                          <div className="font-semibold text-foreground">3. Blind A/B Chat Test</div>
                          <p className="text-[11px] text-muted-foreground mt-0.5">
                            Chat side-by-side against the original base model without labels to judge quality.
                          </p>
                        </div>
                        <Button
                          size="sm"
                          variant="secondary"
                          className="w-full"
                          onClick={() => {
                            setSelection({
                              versionId: selected.output_version_id,
                              versionName: selected.name,
                            });
                            router.push("/arena");
                          }}
                        >
                          <Swords className="h-3.5 w-3.5" /> Blind Chat Test
                        </Button>
                      </div>

                      <div className="rounded-lg border border-border bg-card p-3 flex flex-col justify-between space-y-2">
                        <div>
                          <div className="font-semibold text-foreground">4. Distribution Pipeline</div>
                          <p className="text-[11px] text-muted-foreground mt-0.5">
                            Batch-build GGUF &amp; MLX, package SHA-256 release bundle, and ship to LM Studio, Ollama &amp; HF.
                          </p>
                        </div>
                        <Button
                          size="sm"
                          variant="secondary"
                          className="w-full"
                          onClick={() => {
                            setSelection({
                              versionId: selected.output_version_id,
                              versionName: selected.name,
                            });
                            router.push("/exports");
                          }}
                        >
                          <PackageOpen className="h-3.5 w-3.5" /> Compile &amp; LM Studio
                        </Button>
                      </div>
                    </div>
                  </div>
                )}

                {selected.status === "awaiting_confirm" && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-600/40 bg-amber-500/15 p-3 text-xs text-amber-950 dark:text-amber-100">
                    <div className="flex items-center gap-2">
                      <ShieldAlert className="h-4 w-4 shrink-0" />
                      <span>
                        Staged Cloud GPU Job ($0 spent so far): <strong>{selected.gpu_type}</strong> · Est{" "}
                        <strong>{selected.estimated_hours?.toFixed(2)}h</strong> · Est{" "}
                        <strong>${selected.estimated_cost_usd?.toFixed(2)}</strong>
                      </span>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => handleCancel(selected.id)}
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Dismiss
                      </Button>
                      <Button size="sm" onClick={() => handleConfirmCloud(selected)}>
                        Approve &amp; Rent GPU
                      </Button>
                    </div>
                  </div>
                )}

                {selected.job_type === "train" && (
                  <div className="grid gap-3 md:grid-cols-3">
                    <MiniLineChart
                      data={metrics}
                      field="loss"
                      label="Training Loss (should trend down)"
                      color="#34d399"
                    />
                    <MiniLineChart
                      data={metrics}
                      field="lr"
                      label="Learning Rate Schedule"
                      color="#60a5fa"
                    />
                    <MiniLineChart
                      data={metrics}
                      field="grad_norm"
                      label="Gradient Norm (stability)"
                      color="#f59e0b"
                    />
                  </div>
                )}

                {checkpoints.length > 0 && (
                  <div className="text-xs space-y-1">
                    <div className="font-medium text-muted-foreground">
                      Saved Checkpoints on Disk ({checkpoints.length})
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {checkpoints.map((c) => (
                        <Badge key={c.name} variant="outline">
                          {c.name} ({(c.size_bytes / (1024 * 1024)).toFixed(1)} MiB)
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}

                <div>
                  <div className="text-xs font-medium text-muted-foreground mb-1">
                    Console Log
                  </div>
                  <pre className="max-h-64 overflow-y-auto rounded-lg border border-border bg-muted/50 p-3 font-mono text-xs text-foreground whitespace-pre-wrap">
                    {logs || "Waiting for log output..."}
                  </pre>
                </div>
              </CardContent>
            </Card>
          ) : (
            <Card>
              <CardContent className="pt-6 text-sm text-muted-foreground">
                No runs yet. Configure a training recipe on the Recipes tab to launch your first model.
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
