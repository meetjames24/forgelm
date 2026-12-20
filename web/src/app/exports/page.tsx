"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  ExternalLink,
  FileCheck2,
  Globe,
  Loader2,
  Lock,
  PackageOpen,
  Send,
  Terminal,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "—";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export default function ExportsPage() {
  const { selection } = useWorkflow();

  const [stepTab, setStepTab] = useState<"compile" | "local" | "publish">("compile");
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
    "Give a concise 3-bullet summary of how LoRA fine-tuning saves memory."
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
      let resolved = candidates[0];
      if (selection.versionId) {
        const direct = candidates.find((c) => c.source_version_id === selection.versionId);
        const byChild = candidates.find((c) =>
          (c.artifact_matrix || []).some((m: any) => m.version_id === selection.versionId)
        );
        resolved = direct || byChild || candidates[0];
      }
      setSelectedCandidateId(resolved.source_version_id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
    apiFetch("/api/settings/verify-hf", { method: "POST" })
      .then((res) => {
        if (res?.connected && res?.username) setHfUser(res.username);
      })
      .catch(() => {});
    const timer = setInterval(() => reload().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, []);

  const candidate = useMemo(() => {
    const list: any[] = pipeline?.candidates || [];
    return list.find((c) => c.source_version_id === selectedCandidateId) || list[0] || null;
  }, [pipeline, selectedCandidateId]);

  const builtArtifacts = useMemo(
    () => (candidate?.artifact_matrix || []).filter((m: any) => m.built && m.version_id),
    [candidate]
  );

  useEffect(() => {
    if (!candidate) return;
    const validIds = new Set(builtArtifacts.map((a: any) => a.version_id));
    if (!selectedArtifactId || !validIds.has(selectedArtifactId)) {
      const preferred =
        builtArtifacts.find((a: any) => a.format === "gguf-Q4_K_M")?.version_id ||
        builtArtifacts.find((a: any) => a.format === "mlx-4bit")?.version_id ||
        builtArtifacts[0]?.version_id ||
        candidate.source_version_id;
      setSelectedArtifactId(preferred);
    }
  }, [candidate, builtArtifacts, selectedArtifactId]);

  useEffect(() => {
    if (!candidate) return;
    const suffix =
      hfRepoLayout === "gguf" ? "-GGUF" : hfRepoLayout === "mlx" ? "-MLX-4bit" : "";
    setHfRepo(`${hfUser}/${candidate.slug}${suffix}`);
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
      setMsg(
        res.queued?.length > 0
          ? `Compiling ${res.queued.map((q: any) => q.quant_format).join(", ")}...`
          : "Selected formats are already compiled and ready!"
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
    try {
      const res = await apiFetch("/api/exports/lmstudio", {
        method: "POST",
        body: JSON.stringify({ version_id: vid, load_now: loadNow }),
      });
      setMsg(
        loadNow && res.loaded
          ? `Loaded live in LM Studio (:1234) as "${res.identifier}".`
          : `Installed to LM Studio as "${res.model_key}".`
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
      candidate?.channels?.lmstudio?.identifier || pipeline?.lmstudio?.loaded_models?.[0];
    if (!id) return;
    setBusy(true);
    try {
      const res = await apiFetch("/api/exports/lmstudio/chat", {
        method: "POST",
        body: JSON.stringify({ identifier: id, prompt: lmsChatPrompt, max_tokens: 120 }),
      });
      setLmsChatReply(res.reply);
    } catch (e: any) {
      setLmsChatReply(`Error: ${e.message}`);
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
      setMsg(`Ollama Modelfile ready for tag "${res.tag}".`);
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

  const handlePackageBundle = async () => {
    if (!candidate) return;
    setBusy(true);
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
      setMsg(`Certified Release Bundle generated (${res.artifact_count} artifact(s) + SHA256SUMS).`);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleHfStage = async () => {
    const vid = activeArtifact?.version_id || candidate?.source_version_id;
    if (!vid) return;
    setBusy(true);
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
      setMsg(`Published to Hugging Face: ${res.url}`);
      setHfStaged(null);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const qg = candidate?.quality_gate;

  return (
    <div className="space-y-6">
      {/* HEADER + MODEL PICKER */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight">5. Distribute Model</h1>
          <p className="text-sm text-muted-foreground">
            Compile to GGUF/MLX, run locally in LM Studio or Ollama, and publish a certified release.
          </p>
        </div>

        {pipeline?.candidates?.length > 0 && (
          <div className="min-w-[280px] space-y-1">
            <label className="text-xs font-bold uppercase text-muted-foreground">
              Release Candidate
            </label>
            <select
              value={candidate?.source_version_id || ""}
              onChange={(e) => {
                setSelectedCandidateId(e.target.value);
                setHfStaged(null);
                setBundlePreview(null);
              }}
              className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-semibold"
            >
              {pipeline.candidates.map((c: any) => (
                <option key={c.source_version_id} value={c.source_version_id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* 3-STEP WIZARD TABS (SHOWS ONLY 1 CLEAN VIEW AT A TIME) */}
      <div className="grid grid-cols-3 gap-2 rounded-xl border border-border bg-card p-1.5 shadow-sm">
        {[
          { id: "compile", label: "Step 1 · Compile GGUF & MLX" },
          { id: "local", label: "Step 2 · Run Locally (LM Studio / Ollama)" },
          { id: "publish", label: "Step 3 · Package & Publish (Hugging Face)" },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setStepTab(t.id as any)}
            className={`rounded-lg px-4 py-2.5 text-sm font-bold transition-colors ${
              stepTab === t.id
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {msg && (
        <div className="rounded-xl border border-primary/40 bg-primary/10 px-4 py-3 text-sm font-medium">
          {msg}
        </div>
      )}

      {/* STEP 1 VIEW: QUALITY GATE + BUILD MATRIX */}
      {candidate && stepTab === "compile" && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <CardTitle>Compile Formats for {candidate.name}</CardTitle>
                <CardDescription>
                  Check <strong>gguf-Q4_K_M</strong> for LM Studio &amp; Ollama and{" "}
                  <strong>mlx-4bit</strong> for native Apple Silicon speed.
                </CardDescription>
              </div>
              <Badge variant={qg?.all_passed ? "success" : "warning"}>
                {qg?.all_passed
                  ? `Quality Gate Passed (${candidate.scorecard?.overall_score}% avg)`
                  : qg?.benchmarked
                  ? "Regression Warning (>2pt drop)"
                  : "Unscored — Benchmark Recommended"}
              </Badge>
            </div>
          </CardHeader>

          <CardContent className="space-y-5">
            <div className="overflow-x-auto rounded-xl border border-border">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border bg-muted/50 text-left text-xs font-bold uppercase text-muted-foreground">
                    <th className="px-4 py-3 w-12">Select</th>
                    <th className="px-4 py-3">Format</th>
                    <th className="px-4 py-3">Best For</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3">Size &amp; Speed</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {(candidate.artifact_matrix || []).map((row: any, idx: number) => (
                    <tr key={row.format} className="hover:bg-muted/30">
                      <td className="px-4 py-3">
                        {idx === 0 ? (
                          "—"
                        ) : (
                          <input
                            type="checkbox"
                            checked={checkedFormats.includes(row.format)}
                            onChange={() => toggleFormatCheck(row.format)}
                          />
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono font-bold">{row.format}</td>
                      <td className="px-4 py-3 text-muted-foreground">{row.role}</td>
                      <td className="px-4 py-3">
                        {row.active_job ? (
                          <span className="inline-flex items-center gap-1.5 font-semibold text-primary">
                            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Compiling
                          </span>
                        ) : row.built ? (
                          <Badge variant="success">Built</Badge>
                        ) : (
                          <Badge variant="secondary">Not Built</Badge>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs">
                        {row.size_bytes ? formatBytes(row.size_bytes) : "—"}
                        {row.speed_tok_s ? ` · ${row.speed_tok_s} tok/s` : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <Button onClick={handleBuildMatrix} disabled={busy || checkedFormats.length === 0}>
                <Cpu className="h-4 w-4" /> Compile Checked Formats ({checkedFormats.length})
              </Button>
              <Button variant="secondary" onClick={() => setStepTab("local")}>
                Next: Run Locally <ArrowRight className="h-4 w-4" />
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* STEP 2 VIEW: LOCAL DEPLOYMENT (LM STUDIO, OLLAMA & OPENAI /V1) */}
      {candidate && stepTab === "local" && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-card px-5 py-3.5">
            <span className="text-sm font-bold">Artifact to Deploy:</span>
            <div className="flex flex-wrap gap-2">
              {builtArtifacts.map((art: any) => (
                <button
                  key={art.version_id}
                  type="button"
                  onClick={() => setSelectedArtifactId(art.version_id)}
                  className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-bold transition-colors ${
                    activeArtifact?.version_id === art.version_id
                      ? "border-primary bg-primary text-primary-foreground"
                      : "border-border bg-muted/30 text-foreground"
                  }`}
                >
                  {art.format} ({formatBytes(art.size_bytes)})
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-5 md:grid-cols-2">
            <Card>
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between">
                  <CardTitle>LM Studio</CardTitle>
                  <Badge variant={pipeline?.lmstudio?.server_running ? "success" : "secondary"}>
                    {pipeline?.lmstudio?.server_running ? "Active (:1234)" : "Installed"}
                  </Badge>
                </div>
                <CardDescription>
                  Zero-copy installs into <code>~/.lmstudio/models/</code> and loads into memory.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="flex flex-wrap gap-2">
                  <Button onClick={() => handleLmStudioExport(true)} disabled={busy}>
                    <PackageOpen className="h-4 w-4" /> Install &amp; Load Live
                  </Button>
                  <Button variant="outline" onClick={() => handleLmStudioExport(false)} disabled={busy}>
                    Copy Only
                  </Button>
                </div>

                {pipeline?.lmstudio?.server_running && (
                  <div className="space-y-2 border-t border-border pt-3">
                    <div className="text-xs font-bold uppercase text-muted-foreground">
                      Test LM Studio (:1234)
                    </div>
                    <div className="flex gap-2">
                      <Input
                        value={lmsChatPrompt}
                        onChange={(e) => setLmsChatPrompt(e.target.value)}
                      />
                      <Button onClick={handleLmStudioChat} disabled={busy}>
                        <Send className="h-4 w-4" />
                      </Button>
                    </div>
                    {lmsChatReply && (
                      <div className="rounded-lg border border-border bg-muted/40 p-3 text-sm whitespace-pre-wrap">
                        {lmsChatReply}
                      </div>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle>Ollama &amp; Local OpenAI API</CardTitle>
                <CardDescription>
                  Test immediately via ForgeLM&apos;s <code>/v1</code> server or register in Ollama.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2">
                  <div className="flex gap-2">
                    <Input
                      value={localChatPrompt}
                      onChange={(e) => setLocalChatPrompt(e.target.value)}
                    />
                    <Button onClick={handleLocalApiChat} disabled={busy}>
                      <Send className="h-4 w-4" /> Chat
                    </Button>
                  </div>
                  {localChatReply && (
                    <div className="rounded-lg border border-border bg-muted/40 p-3 text-sm whitespace-pre-wrap">
                      {localChatReply}
                    </div>
                  )}
                </div>

                <div className="space-y-2 border-t border-border pt-3">
                  <Button size="sm" variant="secondary" onClick={handleOllamaExport} disabled={busy}>
                    <Terminal className="h-3.5 w-3.5" /> Generate Ollama Modelfile
                  </Button>
                  {(ollamaResult || candidate.channels?.ollama) && (
                    <pre className="overflow-x-auto rounded-lg border border-border bg-muted/50 p-3 font-mono text-xs text-foreground">
{`ollama create ${(ollamaResult || candidate.channels.ollama).tag} -f "${(ollamaResult || candidate.channels.ollama).modelfile}"
ollama run ${(ollamaResult || candidate.channels.ollama).tag}`}
                    </pre>
                  )}
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      )}

      {/* STEP 3 VIEW: PACKAGE BUNDLE & PUBLISH TO HUGGING FACE */}
      {candidate && stepTab === "publish" && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <Globe className="h-5 w-5 text-primary" />
                  Package Release Bundle &amp; Publish to Hugging Face
                </CardTitle>
                <CardDescription>
                  Generates a checksummed release folder and uploads to Hugging Face only after you review and confirm.
                </CardDescription>
              </div>
              {pipeline?.hf_token_configured ? (
                <Badge variant="success">HF Connected (@{hfUser})</Badge>
              ) : (
                <Link href="/settings">
                  <Badge variant="warning" className="cursor-pointer gap-1">
                    <Lock className="h-3 w-3" /> Add HF_TOKEN in Setup →
                  </Badge>
                </Link>
              )}
            </div>
          </CardHeader>

          <CardContent className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-muted/30 p-4">
              <div className="text-sm">
                <div className="font-bold">Certified Release Bundle</div>
                <div className="text-xs text-muted-foreground">
                  {candidate.release_bundle || bundlePreview
                    ? `Ready: exports/releases/${String(
                        (bundlePreview || candidate.release_bundle).bundle_dir || ""
                      )
                        .split("/")
                        .pop()}`
                    : "Includes README.md Model Card, SHA256SUMS.txt, Modelfile & docker-compose.vllm.yml"}
                </div>
              </div>
              <Button variant="secondary" onClick={handlePackageBundle} disabled={busy}>
                <FileCheck2 className="h-4 w-4" />
                {candidate.release_bundle ? "Refresh Bundle" : "Build Release Bundle"}
              </Button>
            </div>

            <div className="grid gap-4 md:grid-cols-4 items-end">
              <div>
                <label className="text-xs font-bold uppercase text-muted-foreground">
                  Repo Preset
                </label>
                <select
                  value={hfRepoLayout}
                  onChange={(e) => {
                    setHfRepoLayout(e.target.value as any);
                    setHfStaged(null);
                  }}
                  className="mt-1 flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  <option value="gguf">GGUF (-GGUF · LM Studio &amp; Ollama)</option>
                  <option value="mlx">Apple MLX (-MLX-4bit)</option>
                  <option value="safetensors">Safetensors (vLLM / Transformers)</option>
                </select>
              </div>

              <div className="md:col-span-2">
                <label className="text-xs font-bold uppercase text-muted-foreground">
                  Target Hugging Face Repo
                </label>
                <Input
                  className="mt-1 font-mono"
                  value={hfRepo}
                  onChange={(e) => setHfRepo(e.target.value)}
                />
              </div>

              <div>
                <label className="text-xs font-bold uppercase text-muted-foreground">
                  Visibility
                </label>
                <select
                  value={hfPrivate ? "private" : "public"}
                  onChange={(e) => setHfPrivate(e.target.value === "private")}
                  className="mt-1 flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  <option value="private">Private (Safe Default)</option>
                  <option value="public">Public Release</option>
                </select>
              </div>
            </div>

            <div className="flex items-center justify-between">
              <span className="text-xs text-muted-foreground">
                Global Ollama pull command once published: <code>ollama run hf.co/{hfRepo}</code>
              </span>
              <Button variant="secondary" onClick={handleHfStage} disabled={busy}>
                1. Preview Model Card
              </Button>
            </div>

            {hfStaged && (
              <div className="space-y-3 rounded-xl border-2 border-primary/40 bg-muted/25 p-4">
                <div className="text-sm font-bold">
                  Review / Edit <code>README.md</code> Model Card Before Publishing:
                </div>
                <textarea
                  rows={10}
                  value={hfCardDraft}
                  onChange={(e) => setHfCardDraft(e.target.value)}
                  className="w-full rounded-lg border border-input bg-card p-3 font-mono text-xs text-foreground"
                />
                <div className="flex items-center justify-between">
                  <span className="text-xs text-muted-foreground">
                    Uploading to <code>https://huggingface.co/{hfRepo}</code>
                  </span>
                  <Button onClick={handleHfConfirm} disabled={busy}>
                    2. Confirm &amp; Publish <ExternalLink className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
