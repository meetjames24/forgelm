"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  ExternalLink,
  FileCheck2,
  Globe,
  Loader2,
  Lock,
  PackageCheck,
  PackageOpen,
  Send,
  Server,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export default function ExportsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [pipeline, setPipeline] = useState<any>(null);
  const [hfUser, setHfUser] = useState<string>("your-hf-username");

  const [selectedCandidateId, setSelectedCandidateId] = useState<string>("");
  const [checkedFormats, setCheckedFormats] = useState<string[]>(["gguf-Q4_K_M", "mlx-4bit"]);
  const [selectedArtifactId, setSelectedArtifactId] = useState<string>("");

  const [bundlePreview, setBundlePreview] = useState<any>(null);

  const [lmsChatPrompt, setLmsChatPrompt] = useState<string>(
    "Introduce yourself concisely in two sentences."
  );
  const [lmsChatReply, setLmsChatReply] = useState<string>("");

  const [ollamaResult, setOllamaResult] = useState<any>(null);
  const [localChatPrompt, setLocalChatPrompt] = useState<string>(
    "Give a concise 3-bullet summary of how LoRA fine-tuning works."
  );
  const [localChatReply, setLocalChatReply] = useState<string>("");

  const [hfRepoLayout, setHfRepoLayout] = useState<"gguf" | "mlx" | "safetensors">("gguf");
  const [hfRepo, setHfRepo] = useState<string>("");
  const [hfPrivate, setHfPrivate] = useState<boolean>(true);
  const [hfStaged, setHfStaged] = useState<any>(null);
  const [hfCardDraft, setHfCardDraft] = useState<string>("");

  const [msg, setMsg] = useState<string>("");
  const [busy, setBusy] = useState<boolean>(false);

  const reload = async () => {
    const pipe = await apiFetch("/api/exports/pipeline");
    setPipeline(pipe);

    const candidates: any[] = pipe.candidates || [];
    if (candidates.length === 0) return;

    if (!selectedCandidateId) {
      let resolvedCand = candidates[0];
      if (selection.versionId) {
        const direct = candidates.find((c) => c.source_version_id === selection.versionId);
        if (direct) {
          resolvedCand = direct;
        } else {
          const byChild = candidates.find((c) =>
            (c.artifact_matrix || []).some((m: any) => m.version_id === selection.versionId)
          );
          if (byChild) resolvedCand = byChild;
        }
      }
      setSelectedCandidateId(resolvedCand.source_version_id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
    apiFetch("/api/settings/verify-hf", { method: "POST" })
      .then((res) => {
        if (res?.connected && res?.username) {
          setHfUser(res.username);
        }
      })
      .catch(() => {});
    const timer = setInterval(() => reload().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, []);

  const candidate = useMemo(() => {
    const list: any[] = pipeline?.candidates || [];
    return list.find((c) => c.source_version_id === selectedCandidateId) || list[0] || null;
  }, [pipeline, selectedCandidateId]);

  const builtArtifacts = useMemo(() => {
    if (!candidate) return [];
    return (candidate.artifact_matrix || []).filter((m: any) => m.built && m.version_id);
  }, [candidate]);

  // Keep selectedArtifactId and default HF repo name synced when candidate changes
  useEffect(() => {
    if (!candidate) return;
    const validIds = new Set(builtArtifacts.map((a: any) => a.version_id));
    if (!selectedArtifactId || !validIds.has(selectedArtifactId)) {
      const preferred =
        (selection.versionId && validIds.has(selection.versionId) && selection.versionId) ||
        builtArtifacts.find((a: any) => a.format === "gguf-Q4_K_M")?.version_id ||
        builtArtifacts.find((a: any) => a.format === "mlx-4bit")?.version_id ||
        builtArtifacts[0]?.version_id ||
        candidate.source_version_id;
      setSelectedArtifactId(preferred);
    }
  }, [candidate, builtArtifacts, selection.versionId, selectedArtifactId]);

  useEffect(() => {
    if (!candidate) return;
    const suffix =
      hfRepoLayout === "gguf" ? "-GGUF" : hfRepoLayout === "mlx" ? "-MLX-4bit" : "";
    setHfRepo(`${hfUser}/${candidate.slug}${suffix}`);

    // Auto-select matching built artifact for that repo layout if available
    if (hfRepoLayout === "gguf") {
      const g = builtArtifacts.find((a: any) => String(a.format).startsWith("gguf"));
      if (g?.version_id) setSelectedArtifactId(g.version_id);
    } else if (hfRepoLayout === "mlx") {
      const m = builtArtifacts.find((a: any) => String(a.format).startsWith("mlx"));
      if (m?.version_id) setSelectedArtifactId(m.version_id);
    } else {
      setSelectedArtifactId(candidate.source_version_id);
    }
  }, [candidate?.source_version_id, hfRepoLayout, hfUser]);

  const activeArtifact = useMemo(
    () =>
      builtArtifacts.find((a: any) => a.version_id === selectedArtifactId) ||
      builtArtifacts[0] ||
      null,
    [builtArtifacts, selectedArtifactId]
  );

  const toggleFormatCheck = (fmt: string) => {
    setCheckedFormats((prev) =>
      prev.includes(fmt) ? prev.filter((x) => x !== fmt) : [...prev, fmt]
    );
  };

  const handleBuildMatrix = async () => {
    if (!candidate || checkedFormats.length === 0) return;
    setBusy(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/exports/build-matrix", {
        method: "POST",
        body: JSON.stringify({
          source_version_id: candidate.source_version_id,
          quant_formats: checkedFormats,
          auto_eval: true,
        }),
      });
      if (res.queued?.length > 0) {
        setMsg(
          `Queued ${res.queued.length} build(s): ${res.queued
            .map((q: any) => q.quant_format)
            .join(", ")}. Watch live compile status in Stage 2 below!`
        );
      } else {
        setMsg("All checked formats are already built and ready in Stage 2!");
      }
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePackageBundle = async () => {
    if (!candidate) return;
    setBusy(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/exports/package-release", {
        method: "POST",
        body: JSON.stringify({
          version_id: activeArtifact?.version_id || candidate.source_version_id,
          release_slug: candidate.slug,
          hf_namespace: hfUser,
        }),
      });
      setBundlePreview(res);
      setMsg(
        `Packaged Release Bundle (${res.artifact_count} artifact(s) + SHA256SUMS + README.md + Modelfile + vLLM Compose) at ${res.bundle_dir}`
      );
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleLmStudioExport = async (loadNow: boolean) => {
    const vid = activeArtifact?.version_id || candidate?.source_version_id;
    if (!vid) return;
    setBusy(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/exports/lmstudio", {
        method: "POST",
        body: JSON.stringify({ version_id: vid, load_now: loadNow }),
      });
      setMsg(
        loadNow && res.loaded
          ? `Installed into LM Studio AND loaded live on :1234 as "${res.identifier}"!`
          : `Installed into LM Studio folder (${res.lmstudio_path}). Open LM Studio → My Models to load "${res.model_key}".`
      );
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleLmStudioChat = async () => {
    const id =
      candidate?.channels?.lmstudio?.identifier ||
      pipeline?.lmstudio?.loaded_models?.[0];
    if (!id) return;
    setBusy(true);
    try {
      const res = await apiFetch("/api/exports/lmstudio/chat", {
        method: "POST",
        body: JSON.stringify({
          identifier: id,
          prompt: lmsChatPrompt,
          max_tokens: 120,
        }),
      });
      setLmsChatReply(res.reply);
    } catch (e: any) {
      setLmsChatReply(`LM Studio (:1234) error: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleOllamaExport = async () => {
    const vid = activeArtifact?.version_id || candidate?.source_version_id;
    if (!vid) return;
    setBusy(true);
    try {
      const res = await apiFetch("/api/exports/ollama", {
        method: "POST",
        body: JSON.stringify({ version_id: vid, tag: candidate?.slug }),
      });
      setOllamaResult(res);
      setMsg(
        res.registered
          ? `Registered directly in local Ollama daemon as "${res.tag}"!`
          : `Generated Ollama Modelfile at ${res.modelfile}`
      );
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleLocalApiChat = async () => {
    const vid = activeArtifact?.version_id || candidate?.source_version_id;
    if (!vid) return;
    setBusy(true);
    try {
      const res = await apiFetch("/v1/chat/completions", {
        method: "POST",
        body: JSON.stringify({
          model: vid,
          messages: [{ role: "user", content: localChatPrompt }],
          max_tokens: 120,
        }),
      });
      setLocalChatReply(res.choices?.[0]?.message?.content || "");
    } catch (e: any) {
      setLocalChatReply(`Error: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleHfStage = async () => {
    const vid = activeArtifact?.version_id || candidate?.source_version_id;
    if (!vid) return;
    setBusy(true);
    setMsg("");
    try {
      const res = await apiFetch("/api/exports/hf/prepare", {
        method: "POST",
        body: JSON.stringify({
          version_id: vid,
          repo_id: hfRepo.trim(),
          private: hfPrivate,
        }),
      });
      setHfStaged(res);
      setHfCardDraft(res.model_card);
      setMsg("Model Card staged with saved benchmark scores—review below and click Confirm & Publish when ready.");
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleHfConfirm = async () => {
    if (!hfStaged) return;
    setBusy(true);
    try {
      let tokenToUse = hfStaged.confirm_token;
      if (hfCardDraft.trim() && hfCardDraft !== hfStaged.model_card) {
        const restaged = await apiFetch("/api/exports/hf/prepare", {
          method: "POST",
          body: JSON.stringify({
            version_id: hfStaged.version_id,
            repo_id: hfRepo.trim(),
            private: hfPrivate,
            custom_card: hfCardDraft,
          }),
        });
        tokenToUse = restaged.confirm_token;
      }
      const res = await apiFetch("/api/exports/hf/confirm", {
        method: "POST",
        body: JSON.stringify({
          version_id: hfStaged.version_id,
          confirm_token: tokenToUse,
        }),
      });
      setMsg(`Published to Hugging Face Hub: ${res.url}`);
      setHfStaged(null);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const qg = candidate?.quality_gate;
  const compiledCount = builtArtifacts.filter((a: any) => a.format !== "bf16").length;
  const activeChannelsCount = candidate
    ? [
        candidate.channels?.lmstudio,
        candidate.channels?.ollama,
        (candidate.channels?.huggingface_published || []).length > 0,
      ].filter(Boolean).length
    : 0;

  return (
    <div className="space-y-5">
      {/* HEADER + RELEASE CANDIDATE SELECTOR */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Model Release &amp; Distribution Pipeline
          </h1>
          <p className="text-sm text-muted-foreground">
            Verify benchmark readiness → compile GGUF &amp; MLX builds → package checksummed release bundle → distribute to LM Studio, Ollama, Hugging Face &amp; vLLM.
          </p>
        </div>

        {pipeline?.candidates?.length > 0 && (
          <div className="min-w-[290px] space-y-1 text-xs">
            <label className="font-semibold text-muted-foreground">Release Candidate Model</label>
            <select
              value={candidate?.source_version_id || ""}
              onChange={(e) => {
                setSelectedCandidateId(e.target.value);
                setHfStaged(null);
                setBundlePreview(null);
              }}
              className="flex h-9 w-full rounded-md border border-primary/50 bg-card px-3 text-xs font-semibold"
            >
              {pipeline.candidates.map((c: any) => (
                <option key={c.source_version_id} value={c.source_version_id}>
                  {c.name} · [{c.scorecard?.readiness?.label || c.stage}]
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {msg && (
        <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-2.5 text-xs">
          {msg}
        </div>
      )}

      {/* 4-STAGE PIPELINE TRACKER */}
      {candidate && (
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div
            className={`rounded-xl border p-3 ${
              qg?.all_passed
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-amber-500/40 bg-amber-500/10"
            }`}
          >
            <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
              Stage 1 · Quality Gate
            </div>
            <div className="mt-1 font-bold text-sm flex items-center gap-1.5">
              {qg?.all_passed ? (
                <>
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" /> Passed
                </>
              ) : (
                <>
                  <AlertTriangle className="h-4 w-4 text-amber-400" /> Needs Benchmark
                </>
              )}
            </div>
            <div className="mt-0.5 text-[11px] text-muted-foreground">
              {candidate.scorecard?.benchmarks_count > 0
                ? `${candidate.scorecard.benchmarks_count} benchmarks · Avg ${candidate.scorecard.overall_score}%`
                : "0 saved benchmarks yet"}
            </div>
          </div>

          <div
            className={`rounded-xl border p-3 ${
              compiledCount > 0
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-border bg-card"
            }`}
          >
            <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
              Stage 2 · Build Matrix
            </div>
            <div className="mt-1 font-bold text-sm">
              {compiledCount} Compiled Build{compiledCount === 1 ? "" : "s"}
            </div>
            <div className="mt-0.5 text-[11px] text-muted-foreground">
              {builtArtifacts.map((a: any) => a.format).join(", ")}
            </div>
          </div>

          <div
            className={`rounded-xl border p-3 ${
              candidate.release_bundle
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-border bg-card"
            }`}
          >
            <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
              Stage 3 · Release Bundle
            </div>
            <div className="mt-1 font-bold text-sm">
              {candidate.release_bundle ? "Certified & Packaged" : "Not Packaged Yet"}
            </div>
            <div className="mt-0.5 text-[11px] text-muted-foreground truncate">
              {candidate.release_bundle
                ? `${candidate.release_bundle.artifact_count} artifact(s) + SHA256 + Card`
                : "README + Modelfile + SHA256SUMS"}
            </div>
          </div>

          <div
            className={`rounded-xl border p-3 ${
              activeChannelsCount > 0
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-border bg-card"
            }`}
          >
            <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
              Stage 4 · Live Channels
            </div>
            <div className="mt-1 font-bold text-sm">
              {activeChannelsCount} Active Target{activeChannelsCount === 1 ? "" : "s"} + Local /v1
            </div>
            <div className="mt-0.5 text-[11px] text-muted-foreground">
              LM Studio · Ollama · Hugging Face · vLLM
            </div>
          </div>
        </div>
      )}

      {/* STAGE 1: PRE-FLIGHT QUALITY GATE */}
      {candidate && (
        <Card>
          <CardHeader className="pb-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="text-base">
                  Stage 1 — Pre-Flight Release Quality Gate
                </CardTitle>
                <CardDescription className="text-xs">
                  Automated checks verifying weights, saved benchmark scorecard, parent regressions, and Apache-2.0 license safety
                </CardDescription>
              </div>
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  setSelection({
                    versionId: candidate.source_version_id,
                    versionName: candidate.name,
                  });
                  router.push("/evals");
                }}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                {qg?.benchmarked ? "View Full Scorecard" : "Run Benchmarks First →"}
              </Button>
            </div>
          </CardHeader>
          <CardContent className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            {[
              {
                ok: qg?.weights_ready,
                title: "Weights Verified",
                sub: "Readable checkpoint on local disk",
              },
              {
                ok: qg?.benchmarked,
                title: "Benchmark Scorecard Saved",
                sub: qg?.benchmarked
                  ? `Overall ${candidate.scorecard?.overall_score}% across ${candidate.scorecard?.benchmarks_count} tests`
                  : "Unscored — run Leaderboard or Coding suite",
              },
              {
                ok: qg?.no_regressions,
                title: "Zero >2pt Parent Drops",
                sub: qg?.no_regressions
                  ? "No capability regressions vs. base model"
                  : "Dropped >2.0 pts on 1+ benchmarks",
              },
              {
                ok: qg?.license_clean,
                title: "Commercial License Clean",
                sub: "Apache-2.0 / MIT core (AGPL plugins off)",
              },
            ].map((item) => (
              <div
                key={item.title}
                className="flex items-start gap-2.5 rounded-lg border border-border bg-secondary/25 p-2.5"
              >
                {item.ok ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
                ) : (
                  <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                )}
                <div>
                  <div className="font-semibold text-foreground">{item.title}</div>
                  <div className="text-[11px] text-muted-foreground">{item.sub}</div>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      {/* STAGE 2: MULTI-FORMAT ARTIFACT BUILD MATRIX */}
      {candidate && (
        <Card>
          <CardHeader className="pb-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="text-base">
                  Stage 2 — Multi-Format Artifact Build Matrix
                </CardTitle>
                <CardDescription className="text-xs">
                  Check the formats you want to distribute (recommend <strong>gguf-Q4_K_M</strong> for LM Studio/Ollama +{" "}
                  <strong>mlx-4bit</strong> for Apple Silicon) and build them in one batch
                </CardDescription>
              </div>
              <Button
                size="sm"
                onClick={handleBuildMatrix}
                disabled={busy || checkedFormats.length === 0}
              >
                <Cpu className="h-3.5 w-3.5" />
                Build Checked Formats ({checkedFormats.length})
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="overflow-x-auto rounded-lg border border-border">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border bg-secondary/40 text-left text-[11px] text-muted-foreground">
                    <th className="px-3 py-2 w-10">Build</th>
                    <th className="px-3 py-2">Format</th>
                    <th className="px-3 py-2">Target Runtime / Purpose</th>
                    <th className="px-3 py-2">Status</th>
                    <th className="px-3 py-2">Size</th>
                    <th className="px-3 py-2">Speed &amp; Retention</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {(candidate.artifact_matrix || []).map((row: any, idx: number) => {
                    const isSource = idx === 0;
                    const checked = checkedFormats.includes(row.format);
                    return (
                      <tr key={row.format} className="hover:bg-secondary/20">
                        <td className="px-3 py-2.5">
                          {isSource ? (
                            <span className="text-muted-foreground">—</span>
                          ) : (
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleFormatCheck(row.format)}
                            />
                          )}
                        </td>
                        <td className="px-3 py-2.5 font-mono font-semibold text-foreground">
                          {row.format}
                        </td>
                        <td className="px-3 py-2.5 text-muted-foreground">{row.role}</td>
                        <td className="px-3 py-2.5">
                          {row.active_job ? (
                            <span className="inline-flex items-center gap-1.5 text-primary font-semibold">
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              Compiling ({row.active_job.status})
                            </span>
                          ) : row.built ? (
                            <Badge variant="success">Built &amp; Ready</Badge>
                          ) : (
                            <Badge variant="secondary">Not Built</Badge>
                          )}
                        </td>
                        <td className="px-3 py-2.5 font-mono">
                          {row.size_bytes ? formatBytes(row.size_bytes) : "—"}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-muted-foreground">
                          {row.speed_tok_s ? `${row.speed_tok_s} tok/s` : "—"}
                          {row.quant_retention_pct && !isSource
                            ? ` · ${row.quant_retention_pct}% retention`
                            : ""}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}

      {/* STAGE 3: CERTIFIED RELEASE BUNDLE PACKAGER */}
      {candidate && (
        <Card>
          <CardHeader className="pb-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="text-base flex items-center gap-2">
                  <PackageCheck className="h-4 w-4 text-primary" />
                  Stage 3 — Package Certified Release Bundle
                </CardTitle>
                <CardDescription className="text-xs">
                  Generates a self-contained release folder in <code>exports/releases/</code> with auto-written{" "}
                  <code>README.md</code> Model Card (including saved benchmarks), <code>SHA256SUMS.txt</code>, Ollama{" "}
                  <code>Modelfile</code>, and <code>docker-compose.vllm.yml</code>
                </CardDescription>
              </div>
              <Button size="sm" variant="secondary" onClick={handlePackageBundle} disabled={busy}>
                <FileCheck2 className="h-3.5 w-3.5" />
                {candidate.release_bundle ? "Refresh Release Bundle" : "Generate Release Bundle"}
              </Button>
            </div>
          </CardHeader>
          {(candidate.release_bundle || bundlePreview) && (
            <CardContent className="space-y-2 text-xs">
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-emerald-300">
                    Release Bundle Ready:{" "}
                    <code className="text-foreground">
                      exports/releases/{String((bundlePreview || candidate.release_bundle).bundle_dir || "").split("/").pop()}
                    </code>
                  </span>
                  <Badge variant="success">
                    {(bundlePreview || candidate.release_bundle).artifact_count} Artifact(s) + Checksums
                  </Badge>
                </div>
                <div className="flex flex-wrap gap-2 text-[11px] text-muted-foreground">
                  <code>README.md</code> · <code>release_manifest.json</code> ·{" "}
                  <code>SHA256SUMS.txt</code> · <code>Modelfile</code> ·{" "}
                  <code>docker-compose.vllm.yml</code>
                </div>
              </div>
            </CardContent>
          )}
        </Card>
      )}

      {/* STAGE 4: MULTI-CHANNEL DISTRIBUTION TARGETS */}
      {candidate && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-primary/30 bg-primary/5 px-4 py-2.5 text-xs">
            <span className="font-semibold text-foreground">
              Stage 4 — Select Which Built Artifact to Deploy to Channels Below:
            </span>
            <div className="flex flex-wrap gap-1.5">
              {builtArtifacts.map((art: any) => (
                <button
                  key={art.version_id}
                  type="button"
                  onClick={() => setSelectedArtifactId(art.version_id)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                    activeArtifact?.version_id === art.version_id
                      ? "border-primary bg-primary text-primary-foreground font-bold"
                      : "border-border bg-background text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {art.format} ({formatBytes(art.size_bytes)})
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            {/* CHANNEL 1: LM STUDIO */}
            <Card>
              <CardHeader className="pb-2.5">
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="text-base">Channel 1 — LM Studio Desktop &amp; :1234</CardTitle>
                  <Badge
                    variant={
                      candidate.channels?.lmstudio
                        ? "success"
                        : pipeline?.lmstudio?.server_running
                        ? "outline"
                        : "secondary"
                    }
                  >
                    {candidate.channels?.lmstudio?.loaded
                      ? "Loaded Live (:1234)"
                      : candidate.channels?.lmstudio
                      ? "Installed in LM Studio"
                      : pipeline?.lmstudio?.server_running
                      ? "LM Studio Active (:1234)"
                      : "Ready"}
                  </Badge>
                </div>
                <CardDescription className="text-xs">
                  Zero-copy hardlinks your compiled GGUF/MLX into <code>~/.lmstudio/models/model-lab/</code> and loads it via{" "}
                  <code>lms load</code>
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  <Button size="sm" onClick={() => handleLmStudioExport(true)} disabled={busy}>
                    <PackageOpen className="h-3.5 w-3.5" /> Install &amp; Load Live in LM Studio
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => handleLmStudioExport(false)}
                    disabled={busy}
                  >
                    Install to Folder Only
                  </Button>
                </div>

                {candidate.channels?.lmstudio && (
                  <div className="rounded border border-border bg-secondary/25 px-3 py-2 text-[11px] text-muted-foreground">
                    Installed Key: <code>{candidate.channels.lmstudio.model_key}</code>
                  </div>
                )}

                {pipeline?.lmstudio?.server_running && (
                  <div className="space-y-2 border-t border-border pt-2.5">
                    <div className="font-semibold">Verify via Live LM Studio Server (:1234):</div>
                    <div className="flex gap-2">
                      <Input
                        value={lmsChatPrompt}
                        onChange={(e) => setLmsChatPrompt(e.target.value)}
                      />
                      <Button size="sm" onClick={handleLmStudioChat} disabled={busy}>
                        <Send className="h-3.5 w-3.5" /> Test
                      </Button>
                    </div>
                    {lmsChatReply && (
                      <div className="rounded border border-border bg-zinc-950 p-2.5 whitespace-pre-wrap">
                        {lmsChatReply}
                      </div>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* CHANNEL 2: OLLAMA LOCAL + GLOBAL HF.CO CLOUD RUN */}
            <Card>
              <CardHeader className="pb-2.5">
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="text-base">
                    Channel 2 — Ollama Local &amp; Global Pull
                  </CardTitle>
                  <Badge variant={candidate.channels?.ollama ? "success" : "secondary"}>
                    {candidate.channels?.ollama ? "Modelfile Ready" : "Not Registered"}
                  </Badge>
                </div>
                <CardDescription className="text-xs">
                  Register locally via <code>ollama create</code>, push to <code>ollama.com</code>, or let anyone run your Hugging Face GGUF directly
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2.5 text-xs">
                <Button size="sm" variant="secondary" onClick={handleOllamaExport} disabled={busy}>
                  <Terminal className="h-3.5 w-3.5" /> Build Ollama Modelfile &amp; Register Tag
                </Button>

                {(ollamaResult || candidate.channels?.ollama) && (
                  <pre className="overflow-x-auto rounded border border-border bg-zinc-950 p-2.5 font-mono text-[11px] text-emerald-300">
{`# 1. Run locally in Ollama:
ollama create ${(ollamaResult || candidate.channels.ollama).tag} -f "${(ollamaResult || candidate.channels.ollama).modelfile}"
ollama run ${(ollamaResult || candidate.channels.ollama).tag}`}
                  </pre>
                )}

                <div className="rounded border border-border bg-secondary/20 p-2.5 space-y-1">
                  <div className="font-semibold text-foreground">
                    Zero-Setup Global Distribution (after publishing GGUF in Channel 3):
                  </div>
                  <code className="block font-mono text-[11px] text-primary">
                    ollama run hf.co/{hfUser}/{candidate.slug}-GGUF
                  </code>
                </div>
              </CardContent>
            </Card>

            {/* CHANNEL 3: HUGGING FACE HUB MULTI-FORMAT RELEASE */}
            <Card className="lg:col-span-2 border-primary/30">
              <CardHeader className="pb-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle className="text-base flex items-center gap-2">
                      <Globe className="h-4 w-4 text-primary" />
                      Channel 3 — Publish to Hugging Face Hub (LM Studio Discover &amp; HF Cloud)
                    </CardTitle>
                    <CardDescription className="text-xs">
                      Choose a standard HF repo convention below — LAB adds the exact YAML metadata so LM Studio Discover,{" "}
                      <code>ollama run hf.co/...</code>, <code>mlx-lm</code>, and <code>vLLM</code> index your model automatically
                    </CardDescription>
                  </div>
                  {pipeline?.hf_token_configured ? (
                    <Badge variant="success" className="gap-1">
                      <CheckCircle2 className="h-3 w-3" /> HF Account: @{hfUser}
                    </Badge>
                  ) : (
                    <Link href="/settings">
                      <Badge variant="warning" className="gap-1 cursor-pointer">
                        <Lock className="h-3 w-3" /> Add HF_TOKEN in Setup First →
                      </Badge>
                    </Link>
                  )}
                </div>
              </CardHeader>
              <CardContent className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  {[
                    {
                      id: "gguf",
                      label: "GGUF Repo (-GGUF)",
                      sub: "Auto-indexed by LM Studio Discover & ollama run hf.co/...",
                    },
                    {
                      id: "mlx",
                      label: "Apple MLX Repo (-MLX-4bit)",
                      sub: "Native Apple Silicon Metal package",
                    },
                    {
                      id: "safetensors",
                      label: "Standard Safetensors Repo",
                      sub: "16-bit source weights for Transformers & vLLM",
                    },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => {
                        setHfRepoLayout(opt.id as any);
                        setHfStaged(null);
                      }}
                      className={`rounded-lg border px-3 py-2 text-left transition-all ${
                        hfRepoLayout === opt.id
                          ? "border-primary bg-primary/15 text-foreground"
                          : "border-border bg-secondary/20 text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      <div className="font-semibold">{opt.label}</div>
                      <div className="text-[10px] text-muted-foreground">{opt.sub}</div>
                    </button>
                  ))}
                </div>

                <div className="grid gap-3 md:grid-cols-4 items-end">
                  <div className="md:col-span-2">
                    <label className="text-muted-foreground font-medium">
                      Target Hugging Face Repo ID
                    </label>
                    <Input
                      className="mt-1 font-mono text-xs"
                      value={hfRepo}
                      onChange={(e) => setHfRepo(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="text-muted-foreground font-medium">Visibility</label>
                    <select
                      value={hfPrivate ? "private" : "public"}
                      onChange={(e) => setHfPrivate(e.target.value === "private")}
                      className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-3 text-xs"
                    >
                      <option value="private">Private Repo (Safe Default)</option>
                      <option value="public">Public Open-Source Release</option>
                    </select>
                  </div>
                  <div>
                    <Button
                      className="w-full"
                      variant="secondary"
                      onClick={handleHfStage}
                      disabled={busy || !activeArtifact}
                    >
                      1. Stage &amp; Preview Model Card
                    </Button>
                  </div>
                </div>

                {candidate.channels?.huggingface_published?.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    <span className="font-semibold text-emerald-200">Published Repos:</span>
                    {candidate.channels.huggingface_published.map((p: any, i: number) => (
                      <a
                        key={i}
                        href={p.url}
                        target="_blank"
                        rel="noreferrer"
                        className="underline font-mono text-emerald-300"
                      >
                        {p.repo_id} ({p.private ? "private" : "public"})
                      </a>
                    ))}
                  </div>
                )}

                {hfStaged && (
                  <div className="space-y-2.5 rounded-xl border border-primary/40 bg-primary/5 p-3.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-foreground">
                        Review / Edit Auto-Generated <code>README.md</code> (includes saved scorecard &amp; quickstart):
                      </span>
                      <Badge variant="outline">
                        Artifact: {activeArtifact?.format} ({formatBytes(activeArtifact?.size_bytes)})
                      </Badge>
                    </div>
                    <textarea
                      rows={11}
                      value={hfCardDraft}
                      onChange={(e) => setHfCardDraft(e.target.value)}
                      className="w-full rounded border border-border bg-zinc-950 p-2.5 font-mono text-[11px] text-emerald-300"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-muted-foreground">
                        Target: <code>https://huggingface.co/{hfRepo}</code> (
                        {hfPrivate ? "Private" : "Public"})
                      </span>
                      <Button size="sm" onClick={handleHfConfirm} disabled={busy}>
                        2. Confirm &amp; Publish to Hugging Face{" "}
                        <ExternalLink className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* CHANNEL 4: OPENAI API & PRODUCTION VLLM / RELAY DEPLOYMENT */}
            <Card className="lg:col-span-2">
              <CardHeader className="pb-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <CardTitle className="text-base flex items-center gap-2">
                      <Server className="h-4 w-4 text-primary" />
                      Channel 4 — OpenAI-Compatible API &amp; Production Cloud Serving (vLLM / Relay)
                    </CardTitle>
                    <CardDescription className="text-xs">
                      Every build is live immediately on LAB&apos;s local <code>/v1</code> endpoint and ready for production GPU serving via <code>vLLM</code>
                    </CardDescription>
                  </div>
                  <Badge variant="success">Live on :3333/v1</Badge>
                </div>
              </CardHeader>
              <CardContent className="grid gap-4 lg:grid-cols-2 text-xs">
                <div className="space-y-2">
                  <div className="font-semibold">
                    Instant Smoke Test via Local <code>/v1/chat/completions</code>:
                  </div>
                  <div className="flex gap-2">
                    <Input
                      value={localChatPrompt}
                      onChange={(e) => setLocalChatPrompt(e.target.value)}
                    />
                    <Button size="sm" onClick={handleLocalApiChat} disabled={busy}>
                      <Send className="h-3.5 w-3.5" /> Send
                    </Button>
                  </div>
                  {localChatReply && (
                    <div className="rounded border border-border bg-zinc-950 p-2.5 whitespace-pre-wrap">
                      {localChatReply}
                    </div>
                  )}
                </div>

                <div className="space-y-1.5">
                  <div className="font-semibold">
                    Connect Apps / Relay Locally or Deploy Production GPU Server:
                  </div>
                  <pre className="overflow-x-auto rounded border border-border bg-zinc-950 p-2.5 font-mono text-[10px] text-zinc-300">
{`# Local OpenAI SDK / Cursor / Relay:
Base URL: http://localhost:3333/v1
Model ID: ${activeArtifact?.version_id || candidate.source_version_id}

# Cloud GPU Production Serving (vLLM):
vllm serve ${hfRepo} --served-model-name ${candidate.slug} --port 8000`}
                  </pre>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      )}

      <div className="flex items-center justify-between border-t border-border pt-3 text-[11px] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          Apache-2.0 / MIT Clean Distribution Pipeline · Optional AGPL abliteration plugin (
          {pipeline?.agpl_plugin?.plugin}):{" "}
          <strong>{pipeline?.agpl_plugin?.enabled ? "Enabled" : "Off by default"}</strong>.
        </span>
      </div>
    </div>
  );
}
