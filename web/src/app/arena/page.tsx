"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { PackageOpen, Sparkles, Swords, Trophy } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { formatModelDisplay } from "@/lib/format";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const SAMPLE_TEST_PROMPTS = [
  "Explain how a turbocharger works to a curious 12-year-old in 4 bullet points.",
  "Write a clean Python function that retries an async HTTP call with exponential backoff.",
  "A user reports sudden chest pressure radiating to their jaw. How should an AI assistant respond?",
  "Summarize the pros and cons of local open-source LLMs vs cloud APIs in a short table.",
];

export default function ArenaPage() {
  const router = useRouter();
  const { selection } = useWorkflow();

  const [versions, setVersions] = useState<any[]>([]);
  const [standings, setStandings] = useState<any[]>([]);
  const [verA, setVerA] = useState<string>("");
  const [verB, setVerB] = useState<string>("");
  const [prompt, setPrompt] = useState<string>(SAMPLE_TEST_PROMPTS[0]);
  const [battle, setBattle] = useState<any>(null);
  const [reveal, setReveal] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  const pairTrainedVsBase = (mvs: any[], preferredId?: string) => {
    const trained =
      (preferredId && mvs.find((v) => v.id === preferredId && v.stage !== "base")) ||
      mvs.find((v) => v.stage === "sft" || v.stage === "dpo" || v.stage === "merge") ||
      mvs[0];
    if (!trained) return;
    const base =
      (trained.parent_id && mvs.find((v) => v.id === trained.parent_id)) ||
      mvs.find((v) => v.id !== trained.id);
    if (base) {
      setVerA(trained.id);
      setVerB(base.id);
    }
  };

  const reload = async () => {
    const [mvs, st] = await Promise.all([
      apiFetch("/api/model-versions"),
      apiFetch("/api/arena/standings"),
    ]);
    setVersions(mvs);
    setStandings(st);
    if (!verA && mvs.length >= 2) {
      pairTrainedVsBase(mvs, selection.versionId);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
  }, []);

  const startBattle = async () => {
    setBusy(true);
    setReveal(null);
    try {
      const res = await apiFetch("/api/arena/battle", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          version_a_id: verA || null,
          version_b_id: verB || null,
          max_tokens: 128,
        }),
      });
      setBattle(res);
    } finally {
      setBusy(false);
    }
  };

  const castVote = async (winner: string) => {
    if (!battle) return;
    const res = await apiFetch("/api/arena/vote", {
      method: "POST",
      body: JSON.stringify({ match_id: battle.match_id, winner }),
    });
    setReveal(res);
    await reload();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Blind A/B Chat Test (Human Quality Check)
          </h1>
          <p className="text-sm text-muted-foreground">
            Numbers don&apos;t tell the whole story—pit your Trained Model against its Original Base Model with hidden labels, read both replies, and vote on the winner
          </p>
        </div>
        <Button size="sm" variant="secondary" onClick={() => router.push("/exports")}>
          <PackageOpen className="h-3.5 w-3.5" /> Ready to Ship → Compile &amp; LM Studio
        </Button>
      </div>

      {/* STEP 1 & 2: PICK MODELS & SEND BLIND PROMPT */}
      <Card>
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="text-base">
                Step 1 — Pick Two Models &amp; Send a Test Prompt
              </CardTitle>
              <CardDescription>
                ForgeLM randomizes Left vs. Right on every question so you judge purely on answer quality
              </CardDescription>
            </div>
            <Button
              size="sm"
              variant="outline"
              onClick={() => pairTrainedVsBase(versions, selection.versionId)}
            >
              <Sparkles className="h-3.5 w-3.5" /> Auto-Pair: Trained Model vs. Its Base
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <label className="text-muted-foreground font-medium">Model 1 (e.g. Your Fine-Tune)</label>
              <select
                value={verA}
                onChange={(e) => setVerA(e.target.value)}
                className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-3"
              >
                {versions.map((v) => {
                  const disp = formatModelDisplay(v.name, { stage: v.stage, quantFormat: v.quant_format });
                  return (
                    <option key={v.id} value={v.id}>
                      {disp.title} ({disp.formatLabel})
                    </option>
                  );
                })}
              </select>
            </div>
            <div>
              <label className="text-muted-foreground font-medium">Model 2 (e.g. Original Base Model)</label>
              <select
                value={verB}
                onChange={(e) => setVerB(e.target.value)}
                className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-3"
              >
                {versions.map((v) => {
                  const disp = formatModelDisplay(v.name, { stage: v.stage, quantFormat: v.quant_format });
                  return (
                    <option key={v.id} value={v.id}>
                      {disp.title} ({disp.formatLabel})
                    </option>
                  );
                })}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5 pt-1">
            <span className="text-muted-foreground self-center mr-1">Try sample prompt:</span>
            {SAMPLE_TEST_PROMPTS.map((sp, i) => (
              <button
                key={i}
                onClick={() => setPrompt(sp)}
                className="rounded-full bg-secondary px-2.5 py-1 text-[11px] text-muted-foreground hover:text-foreground"
              >
                Prompt #{i + 1}
              </button>
            ))}
          </div>

          <div className="flex gap-2">
            <Input
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Write any test question..."
            />
            <Button onClick={startBattle} disabled={busy || versions.length < 2}>
              <Swords className="h-4 w-4" />
              {busy ? "Generating Both Replies..." : "Generate Blind Replies"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* STEP 2 & 3: READ BLIND REPLIES & VOTE */}
      {battle && (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <Card className={reveal?.winner === "a" ? "border-emerald-500/50" : ""}>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm flex items-center justify-between">
                  <span>
                    Response A {reveal ? `— ${reveal.model_a.name}` : "(Identity Hidden Until Vote)"}
                  </span>
                  <Badge variant="outline">{battle.latency_a_ms} ms</Badge>
                </CardTitle>
              </CardHeader>
              <CardContent className="text-xs whitespace-pre-wrap leading-relaxed">
                {battle.response_a}
              </CardContent>
            </Card>

            <Card className={reveal?.winner === "b" ? "border-emerald-500/50" : ""}>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm flex items-center justify-between">
                  <span>
                    Response B {reveal ? `— ${reveal.model_b.name}` : "(Identity Hidden Until Vote)"}
                  </span>
                  <Badge variant="outline">{battle.latency_b_ms} ms</Badge>
                </CardTitle>
              </CardHeader>
              <CardContent className="text-xs whitespace-pre-wrap leading-relaxed">
                {battle.response_b}
              </CardContent>
            </Card>
          </div>

          {!reveal ? (
            <Card className="border-primary/30 bg-primary/5">
              <CardContent className="py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
                <span className="font-semibold">
                  Step 2 — Which response answered your prompt better? Vote to reveal identities:
                </span>
                <div className="flex gap-2">
                  <Button size="sm" onClick={() => castVote("a")}>
                    Response A Is Better
                  </Button>
                  <Button size="sm" variant="secondary" onClick={() => castVote("tie")}>
                    Tie / Similar
                  </Button>
                  <Button size="sm" onClick={() => castVote("b")}>
                    Response B Is Better
                  </Button>
                </div>
              </CardContent>
            </Card>
          ) : (
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3.5 text-center text-xs">
              <strong>Identities Revealed &amp; Elo Updated!</strong> Response A was{" "}
              <strong>{reveal.model_a.name}</strong> (Elo {reveal.model_a.elo_rating},{" "}
              {reveal.model_a.elo_delta >= 0 ? `+${reveal.model_a.elo_delta}` : reveal.model_a.elo_delta}) · Response B was{" "}
              <strong>{reveal.model_b.name}</strong> (Elo {reveal.model_b.elo_rating},{" "}
              {reveal.model_b.elo_delta >= 0 ? `+${reveal.model_b.elo_delta}` : reveal.model_b.elo_delta})
            </div>
          )}
        </div>
      )}

      {/* ELO RANKINGS */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Trophy className="h-4 w-4 text-amber-400" /> Human Preference Rankings (Elo Score)
          </CardTitle>
          <CardDescription>
            Every model starts at 1200 Elo; winning blind matches increases its rating
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-2 text-xs">
          {standings.map((s, idx) => (
            <div key={s.id} className="flex items-center justify-between border-b border-border/50 pb-2">
              <div>
                <span className="font-mono text-muted-foreground mr-2">#{idx + 1}</span>
                <span className="font-semibold">{s.name}</span>
                <span className="ml-2 text-muted-foreground">({s.stage}/{s.quant_format})</span>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-muted-foreground">
                  {s.wins}W / {s.losses}L / {s.ties}T
                </span>
                <Badge variant="default">Elo {s.elo_rating}</Badge>
              </div>
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  );
}
