"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, AlertCircle, Loader2 } from "lucide-react";
import { apiFetch } from "@/lib/api";

/**
 * Slim live-activity banner: renders ONLY when a background job is actively running
 * or awaiting confirmation, so tabs are never cluttered by a repeated global stepper.
 */
export function WorkflowHeader() {
  const [activity, setActivity] = useState<any>(null);

  useEffect(() => {
    let mounted = true;
    const poll = async () => {
      try {
        const res = await apiFetch("/api/activity");
        if (mounted) setActivity(res);
      } catch {
        // ignore
      }
    };
    poll();
    const timer = setInterval(poll, 2000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const activeJobs: any[] = activity?.active_jobs || [];
  const runningJobs = activeJobs.filter(
    (j) => j.status === "running" || j.status === "queued"
  );
  const confirmJobs = activeJobs.filter((j) => j.status === "awaiting_confirm");

  if (runningJobs.length === 0 && confirmJobs.length === 0) {
    return null;
  }

  if (runningJobs.length > 0) {
    return (
      <div className="mb-5 rounded-xl border border-primary/50 bg-primary/10 px-4 py-2.5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-xs">
            <Loader2 className="h-4 w-4 animate-spin text-primary shrink-0" />
            <div>
              <span className="font-bold uppercase tracking-wider text-primary mr-2">
                Running in Background:
              </span>
              <span className="font-medium text-foreground">{runningJobs[0].human}</span>
              {runningJobs.length > 1 && (
                <span className="ml-2 text-muted-foreground">
                  (+{runningJobs.length - 1} queued)
                </span>
              )}
            </div>
          </div>
          <Link
            href="/jobs"
            className="inline-flex items-center gap-1 rounded-md bg-primary px-3 py-1 text-xs font-semibold text-primary-foreground hover:bg-primary/90"
          >
            View Live Progress <ArrowRight className="h-3 w-3" />
          </Link>
        </div>
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-secondary">
          <div
            className="h-full bg-primary transition-all duration-500"
            style={{
              width: `${Math.max(Math.round((runningJobs[0].progress || 0.04) * 100), 4)}%`,
            }}
          />
        </div>
      </div>
    );
  }

  return (
    <div className="mb-5 flex items-center justify-between rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
      <div className="flex items-center gap-2">
        <AlertCircle className="h-4 w-4 text-amber-400 shrink-0" />
        <span>
          {confirmJobs.length} staged cloud GPU job is paused awaiting your budget confirmation ($0.00 spent).
        </span>
      </div>
      <Link href="/jobs" className="font-semibold underline hover:text-white">
        Review or Cancel →
      </Link>
    </div>
  );
}
