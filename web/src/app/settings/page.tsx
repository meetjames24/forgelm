"use client";

import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  ExternalLink,
  Globe,
  HardDrive,
  ShieldCheck,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export default function SettingsPage() {
  const [tab, setTab] = useState<"local" | "hf" | "cloud">("local");
  const [cfg, setCfg] = useState<any>(null);
  const [guide, setGuide] = useState<any>(null);

  const [budget, setBudget] = useState("25");
  const [autostop, setAutostop] = useState("10");
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [hfVerify, setHfVerify] = useState<any>(null);

  const [cloudProviderKey, setCloudProviderKey] = useState("RUNPOD_API_KEY");
  const [cloudTokenInput, setCloudTokenInput] = useState("");
  const [dryModel, setDryModel] = useState("meta-models/Muse-Glimmer-1.5-30B");
  const [dryParams, setDryParams] = useState("30");
  const [dryResult, setDryResult] = useState<any>(null);
  const [msg, setMsg] = useState("");

  const reload = async () => {
    const [s, g] = await Promise.all([
      apiFetch("/api/settings"),
      apiFetch("/api/setup-guide"),
    ]);
    setCfg(s);
    setGuide(g);
    setBudget(String(s.settings?.monthly_budget_usd ?? 25));
    setAutostop(String(s.settings?.skypilot_autostop_minutes ?? 10));
  };

  useEffect(() => {
    reload().catch(() => {});
  }, []);

  const testHfConnection = async () => {
    const res = await apiFetch("/api/settings/verify-hf", { method: "POST" });
    setHfVerify(res);
  };

  const saveKey = async (keyName: string, val: string, after?: () => Promise<void>) => {
    if (!val.trim()) return;
    try {
      await apiFetch("/api/settings/secrets", {
        method: "POST",
        body: JSON.stringify({ key: keyName, value: val.trim() }),
      });
      setMsg(`Saved ${keyName} securely in macOS Keychain.`);
      await reload();
      if (after) await after();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const saveGuardrails = async () => {
    await apiFetch("/api/settings", {
      method: "PATCH",
      body: JSON.stringify({
        monthly_budget_usd: parseFloat(budget) || 25,
        skypilot_autostop_minutes: parseInt(autostop, 10) || 10,
      }),
    });
    setMsg("Updated monthly cloud spending cap & auto-shutdown timer.");
    await reload();
  };

  const runDryRun = async () => {
    const res = await apiFetch("/api/cloud/dry-run", {
      method: "POST",
      body: JSON.stringify({
        model_id: dryModel,
        params_b: parseFloat(dryParams) || 30.0,
        sub_method: "qlora",
        spot: true,
      }),
    });
    setDryResult(res);
  };

  const hfSecret = (guide?.secrets || cfg?.secrets || []).find(
    (s: any) => s.key === "HF_TOKEN"
  );
  const lms = guide?.companions?.lmstudio;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight">Setup &amp; Connections</h1>
          <p className="text-sm text-muted-foreground">
            Local training, benchmarking, and GGUF/LM Studio deployment work with <strong>zero API keys</strong>.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-border bg-card p-1 shadow-sm">
          {[
            { id: "local", label: "Local Engines ($0)" },
            { id: "hf", label: "Hugging Face Token" },
            { id: "cloud", label: "Cloud GPUs & Budget" },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id as any)}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition-colors ${
                tab === t.id
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-primary/40 bg-primary/10 px-4 py-3 text-sm font-medium">
          {msg}
        </div>
      )}

      {/* TAB 1: LOCAL ENGINES */}
      {tab === "local" && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex items-center justify-between">
              <CardTitle className="flex items-center gap-2">
                <HardDrive className="h-5 w-5 text-primary" />
                Local Apple Silicon Stack
              </CardTitle>
              <Badge variant="success">Ready · Zero Keys Required</Badge>
            </div>
            <CardDescription>
              Runs 100% locally on your Mac ({guide?.local_stack?.free_disk_gb ?? "—"} GB free disk).
            </CardDescription>
          </CardHeader>
          <CardContent className="divide-y divide-border text-sm">
            <div className="flex items-center justify-between py-3">
              <span className="font-medium">Apple Silicon Training (mlx-tune &amp; LitGPT)</span>
              <Badge variant="success">Ready (trains up to ~8B in 4-bit QLoRA)</Badge>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="font-medium">Benchmark &amp; Specializer Auditor (lm-eval)</span>
              <Badge variant="success">Ready</Badge>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="font-medium">GGUF &amp; Merge Compiler (llama.cpp + mergekit)</span>
              <Badge variant={guide?.local_stack?.gguf_compiler_ready ? "success" : "warning"}>
                {guide?.local_stack?.gguf_compiler_ready ? "Ready" : "Checking Docker"}
              </Badge>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="font-medium">LM Studio Companion</span>
              <Badge variant={lms?.server_running ? "success" : "secondary"}>
                {lms?.server_running
                  ? `Active (:1234 · ${lms.loaded_models?.length || 0} loaded)`
                  : lms?.cli_installed
                  ? "Installed"
                  : "Not installed"}
              </Badge>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="font-medium">MLflow Local Experiment Tracker</span>
              <a
                href="http://127.0.0.1:5001"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-semibold text-primary hover:underline"
              >
                Open :5001 <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          </CardContent>
        </Card>
      )}

      {/* TAB 2: HUGGING FACE TOKEN */}
      {tab === "hf" && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex items-center justify-between">
              <CardTitle className="flex items-center gap-2">
                <Globe className="h-5 w-5 text-primary" />
                Hugging Face Account (HF_TOKEN)
              </CardTitle>
              <Badge variant={hfSecret?.configured ? "success" : "secondary"}>
                {hfSecret?.configured ? `Saved (${hfSecret.masked})` : "Optional"}
              </Badge>
            </div>
            <CardDescription>
              Public models download without a token. Add one only for gated models (Llama / MedGemma) or publishing your trained models.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            <div className="flex flex-wrap gap-2">
              <Input
                type="password"
                className="flex-1 min-w-[260px]"
                placeholder="Paste hf_... token (stored encrypted in macOS Keychain)"
                value={hfTokenInput}
                onChange={(e) => setHfTokenInput(e.target.value)}
              />
              <Button
                onClick={async () => {
                  await saveKey("HF_TOKEN", hfTokenInput, testHfConnection);
                  setHfTokenInput("");
                }}
              >
                Save &amp; Verify
              </Button>
              {hfSecret?.configured && (
                <Button variant="outline" onClick={testHfConnection}>
                  Verify Token
                </Button>
              )}
            </div>

            <div>
              <a
                href="https://huggingface.co/settings/tokens"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-semibold text-primary hover:underline"
              >
                Create a token at huggingface.co/settings/tokens <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>

            {hfVerify && (
              <div
                className={`rounded-xl border p-3.5 text-sm font-medium ${
                  hfVerify.connected
                    ? "border-emerald-600/40 bg-emerald-500/15 text-emerald-900 dark:text-emerald-100"
                    : "border-red-600/40 bg-red-500/15 text-red-900 dark:text-red-100"
                }`}
              >
                {hfVerify.connected ? (
                  <span>
                    <CheckCircle2 className="inline h-4 w-4 mr-1.5" />
                    Connected as <strong>@{hfVerify.username}</strong> (permission: {hfVerify.role})
                  </span>
                ) : (
                  <span>Connection failed: {hfVerify.reason}</span>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* TAB 3: CLOUD GPUS & BUDGET */}
      {tab === "cloud" && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex items-center justify-between">
              <CardTitle className="flex items-center gap-2">
                <Cloud className="h-5 w-5 text-primary" />
                Cloud GPUs &amp; Monthly Budget Cap
              </CardTitle>
              <Badge variant={guide?.cloud_gpus?.configured ? "success" : "secondary"}>
                {guide?.cloud_gpus?.configured
                  ? `Connected (${guide.cloud_gpus.connected_providers.join(", ")})`
                  : "Optional (12B–70B+ Models)"}
              </Badge>
            </div>
            <CardDescription>
              Rent spot GPUs via SkyPilot when training models larger than 8B. Every cloud launch requires explicit approval.
            </CardDescription>
          </CardHeader>

          <CardContent className="space-y-5 text-sm">
            <div className="flex flex-wrap gap-2">
              <select
                value={cloudProviderKey}
                onChange={(e) => setCloudProviderKey(e.target.value)}
                className="h-10 rounded-lg border border-input bg-card px-3 text-sm font-medium"
              >
                <option value="RUNPOD_API_KEY">RunPod</option>
                <option value="LAMBDA_API_KEY">Lambda Cloud</option>
                <option value="VAST_API_KEY">Vast.ai</option>
              </select>
              <Input
                type="password"
                className="flex-1 min-w-[220px]"
                placeholder="Paste provider API key..."
                value={cloudTokenInput}
                onChange={(e) => setCloudTokenInput(e.target.value)}
              />
              <Button
                onClick={async () => {
                  await saveKey(cloudProviderKey, cloudTokenInput);
                  setCloudTokenInput("");
                }}
              >
                Save Key
              </Button>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 border-t border-border pt-4">
              <div className="space-y-1.5">
                <label className="font-semibold">Hard Monthly Spend Limit ($ USD)</label>
                <Input value={budget} onChange={(e) => setBudget(e.target.value)} />
              </div>
              <div className="space-y-1.5">
                <label className="font-semibold">Auto-Stop Idle Cluster After (minutes)</label>
                <Input value={autostop} onChange={(e) => setAutostop(e.target.value)} />
              </div>
            </div>

            <Button variant="secondary" onClick={saveGuardrails}>
              <ShieldCheck className="h-4 w-4" /> Save Budget Guardrails
            </Button>

            <div className="space-y-3 border-t border-border pt-4">
              <div className="font-bold">Cloud GPU Cost Simulator ($0.00 Dry-Run)</div>
              <div className="flex flex-wrap gap-2">
                <Input
                  className="flex-1 min-w-[240px]"
                  value={dryModel}
                  onChange={(e) => setDryModel(e.target.value)}
                />
                <Input
                  className="w-24"
                  value={dryParams}
                  onChange={(e) => setDryParams(e.target.value)}
                  title="Billion parameters"
                />
                <Button variant="outline" onClick={runDryRun}>
                  Estimate Cost
                </Button>
              </div>
              {dryResult && (
                <div className="rounded-xl border border-primary/40 bg-primary/10 p-4 text-sm space-y-1">
                  <div className="font-bold">
                    Recommended GPU: {dryResult.gpu?.label} ({dryResult.gpu?.sku}) · $
                    {dryResult.hourly_rate_usd}/hr spot
                  </div>
                  <div className="text-muted-foreground">
                    Estimated Runtime: <strong>{dryResult.estimated_hours} hrs</strong> · Total:{" "}
                    <strong>${dryResult.estimated_usd}</strong> · Remaining Cap:{" "}
                    <strong>${dryResult.budget?.remaining_usd}</strong>
                  </div>
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
