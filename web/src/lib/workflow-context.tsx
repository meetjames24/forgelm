"use client";

import React, { createContext, useContext, useEffect, useState } from "react";

export interface WorkflowSelection {
  modelId: string;
  datasetId: string;
  datasetName: string;
  recipeId: string;
  recipeName: string;
  versionId: string;
  versionName: string;
}

interface WorkflowContextValue {
  selection: WorkflowSelection;
  setSelection: (patch: Partial<WorkflowSelection>) => void;
}

const DEFAULT_SELECTION: WorkflowSelection = {
  modelId: "HuggingFaceTB/SmolLM2-135M",
  datasetId: "",
  datasetName: "",
  recipeId: "",
  recipeName: "",
  versionId: "",
  versionName: "",
};

const WorkflowContext = createContext<WorkflowContextValue>({
  selection: DEFAULT_SELECTION,
  setSelection: () => {},
});

const STORAGE_KEY = "model_lab_workflow_v1";

export function WorkflowProvider({ children }: { children: React.ReactNode }) {
  const [selection, setSelectionState] = useState<WorkflowSelection>(DEFAULT_SELECTION);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        setSelectionState((prev) => ({ ...prev, ...JSON.parse(raw) }));
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  const setSelection = (patch: Partial<WorkflowSelection>) => {
    setSelectionState((prev) => {
      const next = { ...prev, ...patch };
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  };

  return (
    <WorkflowContext.Provider value={{ selection, setSelection }}>
      {children}
    </WorkflowContext.Provider>
  );
}

export function useWorkflow() {
  return useContext(WorkflowContext);
}
