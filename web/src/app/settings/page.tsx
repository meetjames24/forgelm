"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Cloud,
  Cpu,
  ExternalLink,
  Globe,
  HardDrive,
  KeyRound,
  PackageOpen,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export default function SettingsPage() {
  const [guide, setGuide] = useState<any>(null);
  const [cfg, setCfg] = useState<any>(null);
  const [ledger, setLedger] = useState<any[]>([]);

  const [hfTokenInput, setHfTokenInput] = useState<string>("");
  const [hfVerify, setHfVerify] = useState<any>(null);

  const [cloudProviderKey, setCloudProviderKey] = useState<string>("RUNPOD_API_KEY");
  const [cloudTokenInput, setCloudTokenInput] = useState<string>("");

  const [extraKeyName, setExtraKeyName] = useState<string>("WANDB_API_KEY");
  const [extraKeyInput, setExtraKeyInput] = useState<string>("");

  const [budget, setBudget] = useState<string>("25");
  const [autostop, setAutostop] = useState<string>("10");

  const [dryModel, setDryModel] = useState<string>("meta-models/Muse-Glimmer-1.5-30B");
  const [dryParams, setDryParams] = useState<string>("30.0");
  const [dryResult, setDryResult] = useState<any>(null);

  const [msg, setMsg] = useState<string>("");

  const reload = async () => {
    const [g, c, l] = await Promise.all([
      apiFetch("/api/setup-guide"),
      apiFetch("/api/settings"),
      apiFetch("/api/cost-ledger"),
    ]);
    setGuide(g);
    setCfg(c);
    setLedger(l);
    setBudget(String(c.settings?.monthly_budget_usd ?? 25));
    setAutostop(String(c.settings?.skypilot_autostop_minutes ?? 10));
  };

  useEffect(() => {
    reload().catch(() => {});
  }, []);

  const saveKey = async (key: string, value: string, afterSave?: () => Promise<void>) => {
    if (!value.trim()) return;
    await apiFetch("/api/settings/secrets", {
      method: "POST",
      body: JSON.stringify({ key, value: value.trim() }),
    });
    setMsg(`Saved ${key} securely in macOS Keychain (never written to git).`);
    if (afterSave) await afterSave();
    await reload();
  };

  const testHfConnection = async () => {
    const res = await apiFetch("/api/settings/verify-hf", { method: "POST" });
    setHfVerify(res);
  };

  const saveGuardrails = async () => {
    await apiFetch("/api/settings", {
      method: "PATCH",
      body: JSON.stringify({
        monthly_budget_usd: parseFloat(budget),
        skypilot_autostop_minutes: parseInt(autostop, 10),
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
    await reload();
  };

  const findSecret = (k: string) =>
    (guide?.secrets || cfg?.secrets || []).find((s: any) => s.key === k);

  const hfSecret = findSecret("HF_TOKEN");
  const lms = guide?.companions?.lmstudio;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          Setup Checklist &amp; How Everything Connects
        </h1>
        <p className="text-sm text-muted-foreground">
          Local training, benchmarking, GGUF compiling, and LM Studio loading work right now with{" "}
          <strong>zero API keys</strong>. Use this guide to see how ForgeLM connects to external services and what is optional.
        </p>
      </div>

      {msg && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-300">
          {msg}
        </div>
      )}

      {/* VISUAL ARCHITECTURE & CONNECTION MAP */}
      <Card className="border-primary/30 bg-primary/5">
        <CardHeader className="pb-3">
          <CardTitle className="text-base">How ForgeLM Connects Everything Together</CardTitle>
          <CardDescription>
            ForgeLM doesn&apos;t lock your weights in a proprietary format—it drives standard open-source engines and hands standard files straight to LM Studio, Ollama, or Hugging Face
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 md:grid-cols-5 text-xs">
            <div className="rounded-xl border border-border bg-card p-3 space-y-1">
              <div className="font-bold text-primary flex items-center justify-between">
                <span>1. Sources</span>
                <ArrowRight className="h-3.5 w-3.5 hidden md:inline" />
              </div>
              <div className="font-medium">Hugging Face &amp; Local Files</div>
              <p className="text-[11px] text-muted-foreground">
                Downloads safetensors weights into <code>~/.cache/huggingface</code> &amp; reads existing models from <code>~/.lmstudio/models</code>.
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-3 space-y-1">
              <div className="font-bold text-primary flex items-center justify-between">
                <span>2. ForgeLM Control</span>
                <ArrowRight className="h-3.5 w-3.5 hidden md:inline" />
              </div>
              <div className="font-medium">UI (:3333) + MLflow (:5001)</div>
              <p className="text-[11px] text-muted-foreground">
                Validates datasets for benchmark leaks, queues jobs in Redis, and records every loss curve locally.
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-3 space-y-1">
              <div className="font-bold text-primary flex items-center justify-between">
                <span>3. Trainers</span>
                <ArrowRight className="h-3.5 w-3.5 hidden md:inline" />
              </div>
              <div className="font-medium">M1 Mac ($0) or Cloud GPU</div>
              <p className="text-[11px] text-muted-foreground">
                Trains ≤8B models free on your M1 via <code>mlx-tune</code> / <code>LitGPT</code>, or rents a GPU via <code>SkyPilot</code> for 12B–70B+ models.
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-3 space-y-1">
              <div className="font-bold text-primary flex items-center justify-between">
                <span>4. Compiler</span>
                <ArrowRight className="h-3.5 w-3.5 hidden md:inline" />
              </div>
              <div className="font-medium">llama.cpp &amp; MLX Quantizer</div>
              <p className="text-[11px] text-muted-foreground">
                Compiles raw 16-bit checkpoints into portable 4/5/8-bit <code>.gguf</code> files or native Apple <code>MLX</code> folders.
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-3 space-y-1">
              <div className="font-bold text-emerald-400">5. Use &amp; Publish</div>
              <div className="font-medium">LM Studio · Ollama · HF Hub</div>
              <p className="text-[11px] text-muted-foreground">
                Loads compiled GGUFs straight into LM Studio (<code>:1234</code>), Ollama, LAB&apos;s <code>/v1</code> API, or your Hugging Face repo.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* 4-PART CLEAR SETUP CHECKLIST */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* CARD 1: LOCAL MAC & COMPANIONS (NO KEYS NEEDED) */}
        <Card>
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <CardTitle className="text-base flex items-center gap-2">
                <HardDrive className="h-4 w-4 text-emerald-400" />
                1. Local Mac Engines &amp; Apps
              </CardTitle>
              <Badge variant="success">Ready Now · No Keys Needed</Badge>
            </div>
            <CardDescription>
              Everything below runs 100% locally on your Apple M1 iMac (16 GB RAM ·{" "}
              {guide?.local_stack?.free_disk_gb ?? "—"} GB free disk)
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <span>Apple Silicon Training (<code>mlx-tune</code> &amp; <code>LitGPT</code>)</span>
              <Badge variant="success">Ready (trains up to ~8B in 4-bit QLoRA)</Badge>
            </div>
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <span>Benchmark Harness (<code>lm-eval</code> &amp; <code>lighteval</code>)</span>
              <Badge variant="success">Ready</Badge>
            </div>
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <span>GGUF &amp; Merge Compiler (<code>llama.cpp</code> + <code>mergekit</code>)</span>
              <Badge variant={guide?.local_stack?.gguf_compiler_ready ? "success" : "warning"}>
                {guide?.local_stack?.gguf_compiler_ready ? "Ready" : "Checking Docker"}
              </Badge>
            </div>
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <span>LM Studio Connection (<code>~/.lmstudio/models</code>)</span>
              <Badge variant={lms?.server_running ? "success" : "secondary"}>
                {lms?.server_running
                  ? `Connected (:1234 · ${lms.loaded_models?.length || 0} loaded)`
                  : lms?.cli_installed
                  ? "Installed (start LM Studio server for live chat)"
                  : "Not installed"}
              </Badge>
            </div>
            <div className="flex items-center justify-between border-b border-border/50 pb-2">
              <span>MLflow Local Experiment Server</span>
              <a
                href="http://127.0.0.1:5001"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-primary hover:underline"
              >
                Running on :5001 <ExternalLink className="h-3 w-3" />
              </a>
            </div>

            {guide && !guide.local_stack?.xcode_license_agreed && (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px] text-amber-200 space-y-1">
                <div className="font-semibold flex items-center gap-1.5">
                  <Terminal className="h-3.5 w-3.5" /> Optional 1-Time macOS Terminal Fix:
                </div>
                <div>
                  <code>./lab up</code> already works, so nothing is blocked—but running{" "}
                  <code>sudo xcodebuild -license accept</code> once in Terminal unlocks macOS&apos;s built-in{" "}
                  <code>make up</code> and <code>git</code> commands.
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* CARD 2: HUGGING FACE TOKEN */}
        <Card>
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <CardTitle className="text-base flex items-center gap-2">
                <Globe className="h-4 w-4 text-primary" />
                2. Hugging Face Account (<code>HF_TOKEN</code>)
              </CardTitle>
              <Badge variant={hfSecret?.configured ? "success" : "warning"}>
                {hfSecret?.configured ? `Saved (${hfSecret.masked})` : "Optional / Recommended"}
              </Badge>
            </div>
            <CardDescription>
              Public models (Gemma 4, Meta Muse Glimmer, Qwen 3.5, SmolLM) download <strong>without</strong> a token. Add one only for gated models (Llama / MedGemma) or publishing your models.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <ol className="list-decimal list-inside space-y-1 text-muted-foreground">
              <li>
                Open{" "}
                <a
                  href="https://huggingface.co/settings/tokens"
                  target="_blank"
                  rel="noreferrer"
                  className="text-primary underline inline-flex items-center gap-1"
                >
                  huggingface.co/settings/tokens <ExternalLink className="h-3 w-3" />
                </a>
              </li>
              <li>
                Create a token (choose <strong>Write</strong> if you want to publish trained models, or <strong>Read</strong> for downloads only).
              </li>
              <li>Paste it below—LAB stores it encrypted in <strong>macOS Keychain</strong>.</li>
            </ol>

            <div className="flex gap-2">
              <Input
                type="password"
                placeholder="hf_..."
                value={hfTokenInput}
                onChange={(e) => setHfTokenInput(e.target.value)}
              />
              <Button
                size="sm"
                onClick={async () => {
                  await saveKey("HF_TOKEN", hfTokenInput, testHfConnection);
                  setHfTokenInput("");
                }}
              >
                Save &amp; Verify
              </Button>
              {hfSecret?.configured && (
                <Button size="sm" variant="outline" onClick={testHfConnection}>
                  Test Token
                </Button>
              )}
            </div>

            {hfVerify && (
              <div
                className={`rounded-lg border p-2.5 ${
                  hfVerify.connected
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                    : "border-red-500/40 bg-red-500/10 text-red-200"
                }`}
              >
                {hfVerify.connected ? (
                  <span>
                    <CheckCircle2 className="inline h-3.5 w-3.5 mr-1 text-emerald-400" />
                    Connected to Hugging Face as <strong>@{hfVerify.username}</strong> (token permission:{" "}
                    <strong>{hfVerify.role}</strong>)
                  </span>
                ) : (
                  <span>Connection failed: {hfVerify.reason}</span>
                )}
              </div>
            )}
          </CardContent>
        </Card>

        {/* CARD 3: CLOUD GPUS & SPENDING CAP */}
        <Card>
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <CardTitle className="text-base flex items-center gap-2">
                <Cloud className="h-4 w-4 text-sky-400" />
                3. Cloud GPU Rental &amp; Budget Guardrail
              </CardTitle>
              <Badge variant={guide?.cloud_gpus?.configured ? "success" : "secondary"}>
                {guide?.cloud_gpus?.configured
                  ? `Connected (${guide.cloud_gpus.connected_providers.join(", ")})`
                  : "Only Needed for >8B Models"}
              </Badge>
            </div>
            <CardDescription>
              Only required when fine-tuning 12B–70B+ models (like Meta&apos;s 30B{" "}
              <code>Muse-Glimmer-1.5-30B</code>) that don&apos;t fit in 16 GB Mac RAM
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="text-muted-foreground">
              Get an API key from{" "}
              <a
                href="https://www.runpod.io/console/user/settings"
                target="_blank"
                rel="noreferrer"
                className="text-primary underline"
              >
                RunPod Settings
              </a>{" "}
              (cheapest spot GPUs: L4 24GB ~$0.29/hr, A40 48GB ~$0.39/hr) or{" "}
              <a
                href="https://cloud.lambdalabs.com/api-keys"
                target="_blank"
                rel="noreferrer"
                className="text-primary underline"
              >
                Lambda Cloud
              </a>
              . LAB never rents a GPU without showing you the exact dollar estimate and asking you to click Approve.
            </div>

            <div className="flex gap-2">
              <select
                value={cloudProviderKey}
                onChange={(e) => setCloudProviderKey(e.target.value)}
                className="h-9 rounded-md border border-input bg-background px-2"
              >
                <option value="RUNPOD_API_KEY">RunPod (RUNPOD_API_KEY)</option>
                <option value="LAMBDA_API_KEY">Lambda (LAMBDA_API_KEY)</option>
                <option value="VAST_API_KEY">Vast.ai (VAST_API_KEY)</option>
              </select>
              <Input
                type="password"
                placeholder="Paste cloud provider API key..."
                value={cloudTokenInput}
                onChange={(e) => setCloudTokenInput(e.target.value)}
              />
              <Button
                size="sm"
                onClick={async () => {
                  await saveKey(cloudProviderKey, cloudTokenInput);
                  setCloudTokenInput("");
                }}
              >
                Save
              </Button>
            </div>

            <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
              <div>
                <label className="text-muted-foreground">Hard Monthly Budget Cap ($ USD)</label>
                <Input className="mt-1" value={budget} onChange={(e) => setBudget(e.target.value)} />
              </div>
              <div>
                <label className="text-muted-foreground">Auto-Destroy Idle GPU After (min)</label>
                <Input className="mt-1" value={autostop} onChange={(e) => setAutostop(e.target.value)} />
              </div>
            </div>
            <Button size="sm" variant="secondary" onClick={saveGuardrails}>
              <ShieldCheck className="h-3.5 w-3.5" /> Save Budget &amp; Auto-Shutdown Rules
            </Button>

            {/* Interactive Cloud Cost Simulator (e.g. Muse Glimmer 30B!) */}
            <div className="space-y-2 border-t border-border pt-3">
              <div className="font-semibold text-foreground">
                Estimate Cloud GPU Cost ($0.00 Dry-Run):
              </div>
              <div className="flex gap-2">
                <Input value={dryModel} onChange={(e) => setDryModel(e.target.value)} />
                <Input
                  className="w-20"
                  value={dryParams}
                  onChange={(e) => setDryParams(e.target.value)}
                  title="Billion parameters"
                />
                <Button size="sm" variant="outline" onClick={runDryRun}>
                  Estimate $
                </Button>
              </div>
              {dryResult && (
                <div className="rounded-lg border border-primary/30 bg-primary/5 p-2.5 space-y-1">
                  <div className="font-semibold text-primary">
                    Best GPU: {dryResult.gpu?.label} ({dryResult.gpu?.sku}) · ${dryResult.hourly_rate_usd}/hr spot
                  </div>
                  <div>
                    Est Runtime: <strong>{dryResult.estimated_hours} hrs</strong> · Est Total:{" "}
                    <strong>${dryResult.estimated_usd}</strong> · Remaining Monthly Cap:{" "}
                    <strong>${dryResult.budget?.remaining_usd}</strong>
                  </div>
                </div>
              )}
            </div>
          </CardContent>
        </Card>

        {/* CARD 4: OPTIONAL EXTRAS */}
        <Card>
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <CardTitle className="text-base flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-muted-foreground" />
                4. Optional Extras (W&amp;B &amp; API Teachers)
              </CardTitle>
              <Badge variant="secondary">100% Optional</Badge>
            </div>
            <CardDescription>
              You do not need any of these for normal workflows—local MLflow and local distillation teachers work without them
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <ul className="list-disc list-inside space-y-1 text-muted-foreground">
              <li>
                <code>WANDB_API_KEY</code>: Mirrors training charts to Weights &amp; Biases cloud (local MLflow at <code>:5001</code> is already active).
              </li>
              <li>
                <code>OPENAI_API_KEY</code> / <code>ANTHROPIC_API_KEY</code>: Only used if you run a Distillation recipe using a remote proprietary API teacher instead of a local open model.
              </li>
            </ul>

            <div className="space-y-1.5">
              {["WANDB_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"].map((k) => {
                const s = findSecret(k);
                return (
                  <div key={k} className="flex items-center justify-between">
                    <span className="font-mono">{k}</span>
                    <Badge variant={s?.configured ? "success" : "secondary"}>
                      {s?.configured ? `Saved (${s.masked})` : "Not set"}
                    </Badge>
                  </div>
                );
              })}
            </div>

            <div className="flex gap-2 pt-1">
              <select
                value={extraKeyName}
                onChange={(e) => setExtraKeyName(e.target.value)}
                className="h-9 rounded-md border border-input bg-background px-2"
              >
                <option value="WANDB_API_KEY">WANDB_API_KEY</option>
                <option value="OPENAI_API_KEY">OPENAI_API_KEY</option>
                <option value="ANTHROPIC_API_KEY">ANTHROPIC_API_KEY</option>
              </select>
              <Input
                type="password"
                placeholder="Optional key..."
                value={extraKeyInput}
                onChange={(e) => setExtraKeyInput(e.target.value)}
              />
              <Button
                size="sm"
                variant="secondary"
                onClick={async () => {
                  await saveKey(extraKeyName, extraKeyInput);
                  setExtraKeyInput("");
                }}
              >
                Save
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

      {ledger.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Cloud Cost Audit Log ({ledger.length} entries)</CardTitle>
          </CardHeader>
          <CardContent className="text-xs space-y-1.5">
            {ledger.slice(0, 8).map((row) => (
              <div key={row.id} className="flex items-center justify-between border-b border-border/40 pb-1">
                <span>
                  {row.gpu_type} ({row.provider}) — {row.notes}
                </span>
                <span className="font-mono">
                  <Badge variant="outline" className="mr-2">
                    {row.status}
                  </Badge>
                  est ${row.estimated_usd.toFixed(4)} / spent ${row.actual_usd.toFixed(4)}
                </span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
