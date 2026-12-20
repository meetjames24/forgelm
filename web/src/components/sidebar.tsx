"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Boxes,
  Database,
  Moon,
  PackageOpen,
  Settings,
  Sliders,
  Sparkles,
  Sun,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { apiFetch } from "@/lib/api";

const AUTOPILOT_NAV = [
  {
    href: "/specialize",
    label: "Specialize",
    sub: "Guided Autopilot & Auditor",
    icon: Sparkles,
  },
];

const FOUNDRY_NAV = [
  { href: "/models", label: "1. Models", sub: "Local & Hugging Face", icon: Boxes },
  { href: "/datasets", label: "2. Datasets", sub: "Import & Data Hygiene", icon: Database },
  { href: "/recipes", label: "3. Train", sub: "Recipes & Live Runs", icon: Sliders },
  { href: "/evals", label: "4. Scorecards", sub: "Benchmarks & Arena", icon: BarChart3 },
  { href: "/exports", label: "5. Distribute", sub: "GGUF, LM Studio & HF", icon: PackageOpen },
];

export function Sidebar() {
  const pathname = usePathname();
  const [status, setStatus] = useState<any>(null);
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    const saved = (typeof window !== "undefined" && localStorage.getItem("forgelm-theme")) as
      | "light"
      | "dark"
      | null;
    const initial = saved === "dark" ? "dark" : "light";
    setTheme(initial);
    document.documentElement.classList.toggle("dark", initial === "dark");
  }, []);

  const toggleTheme = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    localStorage.setItem("forgelm-theme", next);
    document.documentElement.classList.toggle("dark", next === "dark");
  };

  useEffect(() => {
    let mounted = true;
    const load = async () => {
      try {
        const s = await apiFetch("/api/status");
        if (mounted) setStatus(s);
      } catch {
        if (mounted) setStatus(null);
      }
    };
    load();
    const timer = setInterval(load, 8000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const servicesUp = status
    ? Object.values(status.services || {}).filter((s: any) => s.status === "up").length
    : 0;
  const servicesTotal = status ? Object.keys(status.services || {}).length : 6;

  const isNavActive = (href: string) => {
    if (pathname === href) return true;
    if (href === "/recipes" && pathname?.startsWith("/jobs")) return true;
    if (href === "/evals" && pathname?.startsWith("/arena")) return true;
    return href !== "/" && Boolean(pathname?.startsWith(href));
  };

  const renderLink = (item: (typeof FOUNDRY_NAV)[number]) => {
    const Icon = item.icon;
    const active = isNavActive(item.href);
    return (
      <Link
        key={item.href}
        href={item.href}
        className={cn(
          "flex items-center gap-3 rounded-lg px-3.5 py-2.5 transition-all",
          active
            ? "bg-primary text-primary-foreground shadow-sm"
            : "text-foreground/85 hover:bg-accent hover:text-foreground"
        )}
      >
        <Icon className="h-4 w-4 shrink-0" />
        <div className="min-w-0">
          <div className="text-sm font-semibold leading-tight">{item.label}</div>
          <div
            className={cn(
              "text-xs truncate",
              active ? "text-primary-foreground/85" : "text-muted-foreground"
            )}
          >
            {item.sub}
          </div>
        </div>
      </Link>
    );
  };

  return (
    <aside className="flex h-screen w-64 shrink-0 flex-col border-r border-border bg-card">
      <div className="flex items-center gap-3 border-b border-border px-5 py-4">
        <img
          src="/logo-mark.png"
          alt="ForgeLM"
          className="h-9 w-9 shrink-0 rounded-xl object-cover shadow-sm"
        />
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="text-base font-extrabold tracking-tight text-foreground">
              ForgeLM
            </span>
            <span className="rounded border border-emerald-600/35 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-emerald-800 dark:text-emerald-200">
              OSS
            </span>
          </div>
          <div className="text-xs text-muted-foreground truncate">
            AI Model Foundry
          </div>
        </div>
      </div>

      <nav className="flex-1 space-y-5 overflow-y-auto p-3.5">
        <div className="space-y-1">
          <div className="px-3 pb-1 text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
            Quick Start
          </div>
          {AUTOPILOT_NAV.map(renderLink)}
        </div>

        <div className="space-y-1">
          <div className="px-3 pb-1 text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
            Manual Foundry
          </div>
          {FOUNDRY_NAV.map(renderLink)}
        </div>
      </nav>

      <div className="space-y-2.5 border-t border-border p-3.5">
        <div className="flex items-center gap-1.5">
          <Link
            href="/settings"
            className={cn(
              "flex flex-1 items-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors",
              pathname?.startsWith("/settings")
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border bg-background text-foreground hover:bg-accent"
            )}
          >
            <Settings className="h-3.5 w-3.5" />
            Setup &amp; Keys
          </Link>

          <button
            type="button"
            onClick={toggleTheme}
            title={theme === "light" ? "Switch to High-Contrast Dark" : "Switch to Daylight Light"}
            className="flex items-center gap-1.5 rounded-lg border border-border bg-background px-2.5 py-2 text-xs font-semibold text-foreground hover:bg-accent"
          >
            {theme === "light" ? (
              <>
                <Moon className="h-3.5 w-3.5" /> Dark
              </>
            ) : (
              <>
                <Sun className="h-3.5 w-3.5" /> Light
              </>
            )}
          </button>
        </div>

        <Link
          href="/jobs"
          className="flex items-center justify-between rounded-lg border border-border bg-background px-3 py-2 text-xs hover:bg-accent"
        >
          <span className="flex items-center gap-1.5 font-medium text-muted-foreground">
            <Activity className="h-3.5 w-3.5 text-primary" />
            Services
          </span>
          <span
            className={cn(
              "font-bold",
              status?.ok
                ? "text-emerald-700 dark:text-emerald-300"
                : "text-amber-700 dark:text-amber-300"
            )}
          >
            {servicesUp}/{servicesTotal} Ready
          </span>
        </Link>
      </div>
    </aside>
  );
}
