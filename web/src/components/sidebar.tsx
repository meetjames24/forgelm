"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Boxes,
  Cpu,
  Database,
  FileCode2,
  PackageOpen,
  Settings,
  Swords,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { apiFetch } from "@/lib/api";

const WORKFLOW_NAV = [
  { href: "/models", label: "Models", sub: "Browse & Pull Weights", icon: Boxes },
  { href: "/datasets", label: "Datasets", sub: "Import & Preview Data", icon: Database },
  { href: "/recipes", label: "Recipes", sub: "Configure Training", icon: FileCode2 },
  { href: "/jobs", label: "Jobs", sub: "Live Training & History", icon: Activity },
];

const VERIFY_SHIP_NAV = [
  { href: "/evals", label: "Scorecards & Evals", sub: "Saved Scores & Readiness", icon: BarChart3 },
  { href: "/arena", label: "Chat Test (Arena)", sub: "Blind A/B Human Test", icon: Swords },
  { href: "/exports", label: "Distribution Pipeline", sub: "Build, Package & Publish", icon: PackageOpen },
];

const SYSTEM_NAV = [
  { href: "/settings", label: "Setup & Connections", sub: "Keys, Guide & Budget", icon: Settings },
];

export function Sidebar() {
  const pathname = usePathname();
  const [status, setStatus] = useState<any>(null);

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
    ? Object.values(status.services || {}).filter((s: any) => s.status === "up")
        .length
    : 0;
  const servicesTotal = status
    ? Object.keys(status.services || {}).length
    : 6;

  const renderGroup = (title: string, items: typeof WORKFLOW_NAV) => (
    <div className="space-y-1">
      <div className="px-3 pt-2 pb-1 text-[10px] font-bold uppercase tracking-wider text-muted-foreground/70">
        {title}
      </div>
      {items.map((item) => {
        const Icon = item.icon;
        const active =
          pathname === item.href ||
          (pathname === "/" && item.href === "/models") ||
          (item.href !== "/" && pathname?.startsWith(item.href));
        return (
          <Link
            key={item.href}
            href={item.href}
            className={cn(
              "flex items-center gap-3 rounded-lg px-3 py-2 transition-colors",
              active
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:bg-accent hover:text-accent-foreground"
            )}
          >
            <Icon className="h-4 w-4 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold leading-tight">{item.label}</div>
              <div
                className={cn(
                  "text-[10px] truncate",
                  active ? "text-primary-foreground/80" : "text-muted-foreground"
                )}
              >
                {item.sub}
              </div>
            </div>
          </Link>
        );
      })}
    </div>
  );

  return (
    <aside className="flex h-screen w-64 shrink-0 flex-col border-r border-border bg-card/60 backdrop-blur">
      <div className="flex items-center gap-3 border-b border-border px-5 py-4">
        <img
          src="/logo-mark.png"
          alt="ForgeLM"
          className="h-9 w-9 shrink-0 rounded-xl object-cover shadow-sm"
        />
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="text-sm font-extrabold tracking-tight text-foreground">
              ForgeLM
            </span>
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-emerald-300">
              OSS
            </span>
          </div>
          <div className="text-[11px] text-muted-foreground truncate">
            Open-Source AI Model Foundry
          </div>
        </div>
      </div>

      <nav className="flex-1 space-y-3 overflow-y-auto p-3">
        {renderGroup("Build & Train", WORKFLOW_NAV)}
        {renderGroup("Test, Compile & Publish", VERIFY_SHIP_NAV)}
        {renderGroup("System", SYSTEM_NAV)}
      </nav>

      <div className="space-y-1.5 border-t border-border p-4 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-muted-foreground">Local Services</span>
          <span
            className={cn(
              "font-semibold",
              status?.ok ? "text-emerald-400" : "text-amber-400"
            )}
          >
            {servicesUp}/{servicesTotal} Ready
          </span>
        </div>
        {status?.hardware && (
          <div className="flex items-center justify-between text-muted-foreground">
            <span>M1 RAM / Free Disk</span>
            <span>
              {status.hardware.ram_total_gb}G · {status.hardware.free_disk_gb}G
            </span>
          </div>
        )}
        {status?.budget && (
          <div className="flex items-center justify-between text-muted-foreground">
            <span>Cloud Budget Left</span>
            <span className="text-emerald-300">
              ${status.budget.remaining_usd.toFixed(2)}
            </span>
          </div>
        )}
      </div>
    </aside>
  );
}
