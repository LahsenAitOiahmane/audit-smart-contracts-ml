"use client";

import { ChangeEvent, CSSProperties, FormEvent, PointerEvent as ReactPointerEvent, KeyboardEvent as ReactKeyboardEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUp, BookOpen, Check, ChevronDown, CircleAlert, CircleCheck,
  Code2, Copy, Download, FileCode2, LoaderCircle, LogOut, Menu,
  Paperclip, PanelRightOpen, PanelRightClose, Plus, Search, Settings2, Sparkles, Trash2, X, UserRound,
} from "lucide-react";
import { Language, languages, translate } from "@/lib/i18n";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

type User = { id: number; username: string; language: Language; avatar: string };
type Triage = "review" | "model_signal_without_static_exposure" | "no_alert" | "not_evaluable";
type Result = {
  triage: Triage; named_functions?: number; reason?: string;
  models?: Record<string, { status: string; decision?: boolean; score_reentrancy?: number; focus?: string; reason?: string; checkpoint_sha256?: string }>;
  selected_models?: string[]; primary_model?: string; disagreement?: boolean; decision_rule?: string;
  smartbert?: { decision: boolean; score_reentrancy: number; highest_scoring_function: string };
  static?: { external_interaction_found: boolean; exposed_functions: { contract: string; function: string; line: number }[];
    interaction_lines?: { contract: string; function: string; line: number; kind: string }[] };
};
type AuditSummary = { id: string; filename: string; created_at: string; result: Result };
type Message = { role: "user" | "assistant"; body: string; created_at: string };
type Audit = AuditSummary & { source_text: string; explanation: string | null; messages: Message[] };
type Example = { filename: string; human_label: string; summary: string; observed_triage: Triage; source: string };
type Phase = "idle" | "analyzing" | "explaining" | "answering";
type ModelName = "own" | "smartbert" | "trustchain";
type AuditJob = { id: string; stage: string; completed: number; total: number; audit_id: string | null; error: string | null };
const modelNames: ModelName[] = ["own", "smartbert", "trustchain"];
const clockNow = () => Date.now();
const modelLabels: Record<ModelName, string> = { own: "Modèle du projet", smartbert: "SmartBERTv2", trustchain: "TrustChainAI" };
const labels: Record<Triage, string> = {
  review: "À examiner", model_signal_without_static_exposure: "Signal incertain",
  no_alert: "Aucune alerte", not_evaluable: "Non analysable",
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      credentials: "same-origin", cache: "no-store", ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch { throw new Error("API indisponible. Vérifiez que FastAPI fonctionne."); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Erreur ${response.status}`);
  return data as T;
}
function score(result: Result) {
  const value = result.primary_model ? result.models?.[result.primary_model]?.score_reentrancy : result.smartbert?.score_reentrancy;
  return value === undefined ? "—" : `${(value * 100).toFixed(1)} %`;
}
function stateText(result: Result, language: Language) {
  const tr = (value: string) => translate(language, value);
  if (result.triage === "review") return tr("Le signal du modèle et l’interaction externe demandent une revue humaine.");
  if (result.triage === "no_alert") return tr("Aucun signal de réentrance retenu dans ce périmètre.");
  if (result.triage === "model_signal_without_static_exposure") return tr("Le modèle signale un risque, sans interaction externe repérée par le filtre.");
  return result.reason || tr("Le code n’a pas pu être évalué.");
}
function Markdown({ text }: { text: string }) {
  return <div className="markdown-body" dir="auto"><ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown></div>;
}
const avatarColors = ["#e7b99a", "#b6c8a4", "#c9b7d9", "#efc77b", "#9ec5c7"];
function Avatar({ avatar, name }: { avatar: string; name: string }) {
  const index = Number(avatar.replace("avatar", "")) - 1;
  if (avatar === "initial" || index < 0 || index > 4) return <span className="profile-avatar">{name.slice(0, 1).toUpperCase()}</span>;
  return <span className="profile-avatar preset-avatar" style={{ background: avatarColors[index] }} aria-label={`Avatar ${index + 1}`}>
    <svg viewBox="0 0 48 48" width="100%" height="100%" aria-hidden="true"><circle cx="24" cy="49" r="20" fill={["#855743", "#4e715a", "#6b5182", "#aa753e", "#3d6974"][index]} /><circle cx="24" cy="21" r="11" fill={["#f8d9bd", "#d9ab89", "#e9c4a8", "#bb7f5b", "#efc3a9"][index]} /><path d={index % 2 ? "M12 19 Q13 3 27 8 Q38 10 36 22 L33 17 Q25 21 16 17Z" : "M13 18 Q14 5 25 6 Q36 8 35 19 Q30 15 24 15 Q18 15 13 18Z"} fill={["#50392e", "#292f2b", "#44364b", "#5b3d24", "#2d4146"][index]} /><circle cx="20" cy="22" r="1" fill="#2a2928" /><circle cx="28" cy="22" r="1" fill="#2a2928" /><path d="M21 27 Q24 29 27 27" fill="none" stroke="#825b4d" strokeWidth="1.2" strokeLinecap="round" /></svg>
  </span>;
}
function Waiting({ kind, language }: { kind: "pdf" | "analysis" | "explanation" | "answer"; language: Language }) {
  const tr = (value: string) => translate(language, value);
  const title = kind === "pdf" ? tr("Lecture du PDF") : kind === "analysis" ? tr("Examen du contrat") : kind === "explanation" ? tr("Rédaction de l’explication") : tr("L’assistant réfléchit");
  const detail = kind === "pdf" ? tr("Extraction du texte Solidity avant vérification") : kind === "analysis" ? tr("Modèles sélectionnés · interactions externes") : kind === "explanation" ? tr("L’assistant prépare l’explication") : tr("L’assistant prépare sa réponse");
  return <div className="thread-entry assistant-entry" role="status" aria-live="polite"><div className="assistant-avatar"><LoaderCircle size={17} className="spin-icon" /></div><div className="thread-content"><div className="entry-author">SC Audit</div><div className="waiting-title">{title}<span className="thinking-dots"><i /><i /><i /></span></div><p className="waiting-detail">{detail}</p></div></div>;
}

function JobProgress({ job, language, selectedModels }: { job: AuditJob | null; language: Language; selectedModels: ModelName[] }) {
  const tr = (text: string) => translate(language, text);
  if (!job) return null;
  const stage = job.stage === "queued" ? tr("En attente") : job.stage === "static" ? tr("Filtre statique") : job.stage === "saving" || job.stage === "fusion" ? tr("Décision et sauvegarde") : modelNames.includes(job.stage as ModelName) ? tr(modelLabels[job.stage as ModelName]) : job.stage;
  const stages = [...selectedModels.map((name) => tr(modelLabels[name])), tr("Filtre statique"), tr("Décision et sauvegarde")];
  return <div className="job-progress" role="status" aria-live="polite"><div className="job-progress-heading"><strong>{tr("Étape de l’audit")}: {tr(stage)}</strong><span>{job.completed} / {job.total} {tr("étapes terminées")}</span></div><progress max={job.total} value={job.completed} aria-label={tr("Progression réelle de l’analyse")} /><div className="job-stages">{stages.map((name, index) => <div className={index < job.completed ? "done" : index === job.completed ? "active" : "waiting"} key={`${name}-${index}`}><span>{index < job.completed ? <Check size={12} /> : index + 1}</span><small>{name}</small></div>)}</div></div>;
}

function EvidencePanel({ audit, language, onClose }: { audit: Audit; language: Language; onClose: () => void }) {
  const tr = (text: string) => translate(language, text);
  const lines = audit.source_text.split(/\r?\n/);
  const evidence = audit.result.static?.interaction_lines || [];
  const focus = audit.result.smartbert?.highest_scoring_function;
  const escaped = focus?.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const focusLine = escaped ? lines.findIndex((line) => new RegExp(`\\bfunction\\s+${escaped}\\s*\\(`).test(line)) + 1 : 0;
  const kinds: Record<string, string> = {
    external_call: "Appel externe", contract_creation: "Création de contrat",
    typed_callback: "Callback typé", indirect_helper: "Chemin via une fonction auxiliaire",
  };
  const jump = (line: number) => document.getElementById(`evidence-line-${line}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  return <><button className="evidence-backdrop" aria-label={tr("Fermer les preuves du code")} onClick={onClose} /><aside className="evidence-panel" role="dialog" aria-modal="false" aria-label={tr("Preuves dans le code")}>
    <header className="evidence-header"><div><small>{tr("Contrat examiné")}</small><h2>{audit.filename}</h2></div><Button variant="ghost" size="icon" aria-label={tr("Fermer les preuves du code")} onClick={onClose}><PanelRightClose size={19} /></Button></header>
    <div className="evidence-scroll"><section className="evidence-intro"><h3>{tr("Indices à vérifier")}</h3><p>{tr("Ces lignes signalent une interaction ou une fonction examinée. Elles ne prouvent pas une vulnérabilité.")}</p></section>
      <div className="evidence-jumps">{focusLine > 0 && <button onClick={() => jump(focusLine)}><span className="evidence-dot focus" />{tr("Fonction signalée par SmartBERTv2")}: {focus} <b>{tr("ligne")} {focusLine}</b></button>}
        {evidence.map((item, index) => <button key={`${item.line}-${item.kind}-${index}`} onClick={() => jump(item.line)}><span className="evidence-dot interaction" />{tr(kinds[item.kind] || "Interaction externe")} · {item.function} <b>{tr("ligne")} {item.line}</b></button>)}
        {!evidence.length && <p>{tr(audit.result.static?.interaction_lines ? "Aucune ligne d’interaction externe repérée dans ce fichier." : "Cet ancien audit ne contient pas les positions des interactions. Relancez l’analyse pour les voir.")}</p>}
      </div><div className="evidence-code" aria-label={tr("Code source numéroté")}>{lines.map((line, index) => {
        const number = index + 1;
        const hit = evidence.some((item) => item.line === number);
        return <div id={`evidence-line-${number}`} className={`evidence-code-line ${hit ? "interaction" : number === focusLine ? "focus" : ""}`} key={number}><span>{number}</span><code>{line || " "}</code></div>;
      })}</div>
    </div></aside></>;
}

function ModelResults({ result, language }: { result: Result; language: Language }) {
  const tr = (text: string) => translate(language, text);
  if (!result.models) return null;
  return <div className="model-results"><h3>{tr("Résultats par modèle")}</h3><p>{tr("Les scores des modèles ne sont pas directement comparables.")}</p><div className="model-results-grid">{modelNames.filter((name) => result.models?.[name]).map((name) => {
    const item = result.models?.[name];
    return <div className="model-result" key={name}><div><strong>{tr(modelLabels[name])}</strong>{result.primary_model === name && <small>{tr("Décision principale")}</small>}</div><span>{item?.status === "ok" ? tr(item.decision ? "Signal" : "Aucun signal") : tr("Indisponible")}</span><b>{item?.score_reentrancy === undefined ? "—" : `${(item.score_reentrancy * 100).toFixed(1)} %`}</b>{item?.focus && <small>{tr("Fonction / classe")}: {item.focus}</small>}{item?.reason && <small>{item.reason}</small>}</div>;
  })}</div><div className="model-rule">{result.disagreement && <p className="model-disagreement">{tr("Les modèles ne sont pas d’accord : revue humaine nécessaire.")}</p>}<p>{tr("Règle : SmartBERTv2, sinon modèle du projet, sinon TrustChainAI ; alerte seulement avec interaction externe.")}</p></div></div>;
}

export default function Home() {
  const [booting, setBooting] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [hasUsers, setHasUsers] = useState(false);
  const [llmAvailable, setLlmAvailable] = useState(false);

  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [audits, setAudits] = useState<AuditSummary[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [selected, setSelected] = useState<Audit | null>(null);
  const [question, setQuestion] = useState("");
  const [explainConsent, setExplainConsent] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [selectedModels, setSelectedModels] = useState<ModelName[]>(["own", "smartbert", "trustchain"]);
  const [activeModels, setActiveModels] = useState<ModelName[]>([]);
  const [modelAvailability, setModelAvailability] = useState<Record<ModelName, boolean>>({ own: true, smartbert: true, trustchain: true });
  const [auditJob, setAuditJob] = useState<AuditJob | null>(null);
  const [pendingFile, setPendingFile] = useState("");
  const [pendingQuestion, setPendingQuestion] = useState("");
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [showExamples, setShowExamples] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(280);
  const [resizingSidebar, setResizingSidebar] = useState(false);
  const [explainOpen, setExplainOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sourceOpen, setSourceOpen] = useState(false);
  const [evidenceOpen, setEvidenceOpen] = useState(false);
  const [pdfOpen, setPdfOpen] = useState(false);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfSource, setPdfSource] = useState("");
  const [pdfFilename, setPdfFilename] = useState("");
  const [pdfPages, setPdfPages] = useState(0);
  const [busyAuth, setBusyAuth] = useState(false);
  const [language, setLanguage] = useState<Language>("fr");
  const [languageReady, setLanguageReady] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [methodOpen, setMethodOpen] = useState(false);
  const [accountMenuOpen, setAccountMenuOpen] = useState(false);
  const [profileName, setProfileName] = useState("");
  const [profileAvatar, setProfileAvatar] = useState("initial");
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [profileError, setProfileError] = useState("");
  const tr = (value: string) => translate(language, value);
  const fileInput = useRef<HTMLInputElement>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const threadScroll = useRef<HTMLDivElement>(null);
  const accountAnchor = useRef<HTMLDivElement>(null);
  const resizeActive = useRef(false);
  const lastSidebarWidth = useRef(280);

  useEffect(() => {
    (async () => {
      try {
        const status = await api<{ has_users: boolean; assistant_available: boolean }>("/auth/status");
        const saved = localStorage.getItem("sc_audit_language");
        if (saved === "fr" || saved === "en" || saved === "ar") setLanguage(saved);
        setLanguageReady(true);
        setHasUsers(status.has_users); setLlmAvailable(status.assistant_available);
        if (!status.has_users) setAuthMode("register");
        const me = await api<User>("/auth/me").catch(() => null);
        if (me) { setUser(me); setLanguage(me.language || "fr"); }
      } catch (err) { setError((err as Error).message); }
      finally { setBooting(false); }
    })();
  }, []);
  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = language === "ar" ? "rtl" : "ltr";
    document.title = language === "ar" ? "SC Audit | تحليل العقود الذكية" :
      language === "en" ? "SC Audit | Smart contract analysis" : "SC Audit | Atelier de détection";
    if (languageReady) localStorage.setItem("sc_audit_language", language);
  }, [language, languageReady]);
  useEffect(() => {
    if (!user) return;
    const saved = localStorage.getItem(`sc_audit_models_${user.id}`);
    Promise.all([api<AuditSummary[]>("/audits"), api<Example[]>("/examples"), api<{ selectable: Record<ModelName, boolean> }>("/models")])
      .then(([items, samples, models]) => {
        setAudits(items); setExamples(samples); setModelAvailability(models.selectable);
        const defaults = modelNames.filter((name) => models.selectable[name]);
        setSelectedModels(defaults.length ? defaults : ["own"]);
        if (saved) { try { const names = JSON.parse(saved); if (Array.isArray(names) && names.length && names.every((name) => modelNames.includes(name))) setSelectedModels(names); } catch { /* ignore invalid local setting */ } }
      })
      .catch((err) => setError(err.message));
  }, [user]);
  function toggleModel(name: ModelName) {
    const next = selectedModels.includes(name) ? selectedModels.filter((item) => item !== name) : modelNames.filter((item) => item === name || selectedModels.includes(item));
    if (!next.length) return;
    setSelectedModels(next);
    if (user) localStorage.setItem(`sc_audit_models_${user.id}`, JSON.stringify(next));
  }
  useEffect(() => {
    if (selected || phase !== "idle") threadEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [selected, phase, pendingQuestion]);
  useEffect(() => {
    if (!evidenceOpen) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setEvidenceOpen(false); };
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [evidenceOpen]);
  useEffect(() => {
    if (!accountMenuOpen) return;
    function close(event: MouseEvent | KeyboardEvent) {
      if (event.type === "keydown" && (event as KeyboardEvent).key === "Escape") setAccountMenuOpen(false);
      if (event.type === "click" && !accountAnchor.current?.contains(event.target as Node)) setAccountMenuOpen(false);
    }
    document.addEventListener("click", close);
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("click", close); document.removeEventListener("keydown", close); };
  }, [accountMenuOpen]);

  function resizeWidth(clientX: number) {
    return document.documentElement.dir === "rtl" ? window.innerWidth - clientX : clientX;
  }
  function maxSidebarWidth() { return Math.min(440, window.innerWidth - 480); }
  function beginSidebarResize(event: ReactPointerEvent<HTMLDivElement>) {
    if (window.innerWidth <= 850) return;
    resizeActive.current = true;
    setResizingSidebar(true);
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
  }
  function moveSidebarResize(event: ReactPointerEvent<HTMLDivElement>) {
    if (!resizeActive.current) return;
    setSidebarWidth(Math.max(52, Math.min(maxSidebarWidth(), resizeWidth(event.clientX))));
  }
  function endSidebarResize(event: ReactPointerEvent<HTMLDivElement>) {
    if (!resizeActive.current) return;
    resizeActive.current = false;
    setResizingSidebar(false);
    const width = resizeWidth(event.clientX);
    if (width < 160) { setSidebarCollapsed(true); setSidebarWidth(lastSidebarWidth.current); }
    else {
      const next = Math.max(220, Math.min(maxSidebarWidth(), width));
      lastSidebarWidth.current = next; setSidebarWidth(next);
    }
  }
  function cancelSidebarResize() {
    resizeActive.current = false;
    setResizingSidebar(false);
    setSidebarWidth(lastSidebarWidth.current);
  }
  function resizeSidebarWithKeyboard(event: ReactKeyboardEvent<HTMLDivElement>) {
    const rtl = document.documentElement.dir === "rtl";
    const delta = event.key === "ArrowRight" ? (rtl ? -16 : 16) : event.key === "ArrowLeft" ? (rtl ? 16 : -16) : 0;
    if (delta) {
      event.preventDefault();
      const next = Math.max(220, Math.min(maxSidebarWidth(), sidebarWidth + delta));
      lastSidebarWidth.current = next; setSidebarWidth(next);
    } else if (event.key === "Home") { event.preventDefault(); setSidebarCollapsed(true); }
    else if (event.key === "End") { event.preventDefault(); const next = maxSidebarWidth(); lastSidebarWidth.current = next; setSidebarWidth(next); }
  }
  function toggleSidebar() {
    if (window.innerWidth <= 850) setSidebarOpen((open) => !open);
    else setSidebarCollapsed((collapsed) => !collapsed);
  }

  async function auth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(""); setBusyAuth(true);
    try {
      const signedIn = await api<User>(`/auth/${authMode}`, { method: "POST", body: JSON.stringify({ username, password, language }) });
      setUser(signedIn); setLanguage(signedIn.language || language); setPassword(""); setHasUsers(true);
    } catch (err) { setError((err as Error).message); }
    finally { setBusyAuth(false); }
  }
  async function logout() {
    await api("/auth/logout", { method: "POST" }).catch(() => null);
    setUser(null); setSelected(null); setAudits([]); setExplainConsent(false); setSettingsOpen(false); setProfileOpen(false); setAccountMenuOpen(false); setEvidenceOpen(false);
  }
  function newAudit() {
    setSelected(null); setQuestion(""); setExplainConsent(false); setPendingFile("");
    setPendingQuestion(""); setError(""); setShowExamples(false); setSidebarOpen(false); setSourceOpen(false); setPdfOpen(false); setEvidenceOpen(false);
    threadScroll.current?.scrollTo({ top: 0 });
  }
  async function selectAudit(id: string) {
    setError(""); setSidebarOpen(false); setPendingQuestion(""); setExplainConsent(false); setSourceOpen(false); setEvidenceOpen(false);
    try { setSelected(await api<Audit>(`/audits/${id}`)); }
    catch (err) { setError((err as Error).message); }
  }
  async function startAudit(name: string, source: string) {
    if (!source.trim() || phase !== "idle") return;
    const chosenModels = [...selectedModels];
    setActiveModels(chosenModels);
    setPendingFile(name); setPhase("analyzing"); setError(""); setShowExamples(false); setSelected(null); setAuditJob(null);
    try {
      const created = await api<AuditJob>("/audit-jobs", { method: "POST", body: JSON.stringify({ filename: name, source, selected_models: chosenModels }) });
      setAuditJob(created);
      let job = created;
      const stages = [...chosenModels, "static", "fusion"];
      const deadline = clockNow() + 180_000;
      while (job.stage === "queued") {
        if (clockNow() > deadline) throw new Error("L’analyse prend trop de temps.");
        await new Promise((resolve) => window.setTimeout(resolve, 400));
        job = await api<AuditJob>(`/audit-jobs/${created.id}`);
      }
      if (job.stage === "failed") throw new Error(job.error || "Analyse impossible.");
      let displayed = 0;
      let stageStarted = clockNow();
      setAuditJob({ ...job, stage: stages[0], completed: 0, total: stages.length });
      while (displayed < stages.length) {
        if (clockNow() > deadline) throw new Error("L’analyse prend trop de temps.");
        job = await api<AuditJob>(`/audit-jobs/${created.id}`);
        if (job.stage === "failed") throw new Error(job.error || "Analyse impossible.");
        if (job.completed <= displayed) {
          await new Promise((resolve) => window.setTimeout(resolve, 400));
          continue;
        }
        const remaining = 3500 - (clockNow() - stageStarted);
        if (remaining > 0) await new Promise((resolve) => window.setTimeout(resolve, remaining));
        displayed++;
        stageStarted = clockNow();
        setAuditJob({ ...job, stage: stages[Math.min(displayed, stages.length - 1)], completed: displayed, total: stages.length });
      }
      if (!job.audit_id) throw new Error(job.error || "Analyse impossible.");
      setSelected(await api<Audit>(`/audits/${job.audit_id}`));
      setAudits(await api<AuditSummary[]>("/audits")); setPendingFile("");
    } catch (err) {
      setError((err as Error).message); setPendingFile("");
    } finally { setPhase("idle"); setAuditJob(null); setActiveModels([]); }
  }
  async function pickFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]; if (!file) return;
    event.target.value = "";
    if (file.name.toLowerCase().endsWith(".pdf")) {
      if (file.size > 2_000_000) { setError("Le PDF dépasse la limite de 2 Mo."); return; }
      setPdfLoading(true); setError("");
      try {
        const dataBase64 = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
          reader.onerror = () => reject(new Error("Impossible de lire le PDF."));
          reader.readAsDataURL(file);
        });
        const parsed = await api<{ source: string; suggested_filename: string; pages: number }>("/pdf/extract", {
          method: "POST", body: JSON.stringify({ filename: file.name, data_base64: dataBase64 }),
        });
        setPdfSource(parsed.source); setPdfFilename(parsed.suggested_filename);
        setPdfPages(parsed.pages); setPdfOpen(true);
      } catch (err) { setError((err as Error).message); }
      finally { setPdfLoading(false); }
      return;
    }
    if (!file.name.toLowerCase().endsWith(".sol")) { setError("Choisissez un fichier Solidity .sol ou un PDF contenant ce code."); return; }
    if (file.size > 1_000_000) { setError("Le fichier dépasse la limite de 1 Mo."); return; }
    await startAudit(file.name, await file.text());
  }
  async function submitDraft(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (selected) await sendQuestion();
  }
  function openExplain() {
    setExplainConsent(false);
    setExplainOpen(true);
  }
  async function explainResult() {
    if (!selected || !explainConsent || phase !== "idle") return;
    const id = selected.id; setExplainOpen(false); setExplainConsent(false); setPhase("explaining"); setError("");
    try {
      await api(`/audits/${id}/explain`, { method: "POST", body: JSON.stringify({ language }) });
      setSelected(await api<Audit>(`/audits/${id}`));
    } catch (err) { setError((err as Error).message); }
    finally { setPhase("idle"); }
  }
  async function sendQuestion() {
    if (!selected || !selected.explanation || !question.trim() || phase !== "idle") return;
    const id = selected.id, text = question.trim();
    setPendingQuestion(text); setQuestion(""); setPhase("answering"); setError("");
    try {
      await api(`/audits/${id}/messages`, { method: "POST", body: JSON.stringify({ question: text }) });
      setSelected(await api<Audit>(`/audits/${id}`)); setPendingQuestion("");
    } catch (err) {
      setError((err as Error).message); setQuestion(text); setPendingQuestion("");
    } finally { setPhase("idle"); }
  }
  async function removeAudit() {
    if (!selected || !window.confirm(`Supprimer l’analyse de ${selected.filename} ?`)) return;
    const id = selected.id; setError("");
    try {
      await api(`/audits/${id}`, { method: "DELETE" });
      setAudits(await api<AuditSummary[]>("/audits")); newAudit();
    } catch (err) { setError((err as Error).message); }
  }
  function exportAudit() {
    if (!selected) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(selected, null, 2)], { type: "application/json" }));
    const link = document.createElement("a"); link.href = url; link.download = `audit_${selected.id.slice(0, 8)}.json`;
    link.click(); URL.revokeObjectURL(url);
  }
  async function copyMessage(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((current) => current === id ? null : current), 1800);
    } catch { setError("La copie n’est pas disponible dans ce navigateur."); }
  }
  async function changeLanguage(next: Language) {
    setLanguage(next);
    if (user) {
      try { setUser(await api<User>("/auth/profile", { method: "PATCH", body: JSON.stringify({ language: next }) })); }
      catch (err) { setError((err as Error).message); }
    }
  }
  async function saveProfile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setProfileError("");
    try {
      const updated = await api<User>("/auth/profile", { method: "PATCH", body: JSON.stringify({
        username: profileName, avatar: profileAvatar,
        ...(newPassword ? { current_password: currentPassword, new_password: newPassword } : {}),
      }) });
      setUser(updated); setCurrentPassword(""); setNewPassword(""); setProfileOpen(false);
    } catch (err) { setProfileError((err as Error).message); }
  }
  async function clearAudits() {
    if (!window.confirm(tr("Supprimer tous les audits") + " ?")) return;
    try { await api("/auth/audits", { method: "DELETE" }); setAudits([]); newAudit(); setSettingsOpen(false); }
    catch (err) { setError((err as Error).message); }
  }
  async function deleteAccount() {
    if (!window.confirm(tr("Supprimer le compte") + " ?")) return;
    try { await api("/auth/account", { method: "DELETE" }); setUser(null); setAudits([]); setSelected(null); setSettingsOpen(false); }
    catch (err) { setError((err as Error).message); }
  }

  if (booting) return <main className="loading-screen">{tr("Chargement de SC Audit…")}</main>;
  if (!user) return <main className="auth-layout">
    <section className="auth-intro"><div className="auth-brand">SC Audit</div>
      <div><span className="eyebrow">{tr("Atelier académique")}</span><h1>{tr("Lire le contrat.")}<br />{tr("Examiner les preuves.")}</h1>
        <p>{tr("Analyse locale de la réentrance, historique d’audit et assistant pour comprendre les résultats.")}</p>
        <div className="auth-code"><span>function withdraw() external</span><span>{tr("signal du modèle")}</span><span>{tr("interaction externe")}</span><span>{tr("revue humaine")}</span></div>
      </div><p className="auth-foot">SmartBERTv2 · {tr("analyse statique")} · Solidity</p></section>
    <section className="auth-form-side"><div className="auth-card"><div className="auth-card-content">
      <div className="language-picker auth-language" aria-label={tr("Langue")}>{languages.map((item) => <button key={item.code} type="button" className={language === item.code ? "active" : ""} onClick={() => changeLanguage(item.code)}>{item.name}</button>)}</div>
      <div className="auth-icon"><UserRound size={22} /></div><span className="eyebrow">{tr("Espace de travail local")}</span>
      <h2>{authMode === "register" ? tr("Créer votre compte") : tr("Content de vous revoir")}</h2>
      <p>{hasUsers ? tr("Retrouvez vos contrats et vos analyses enregistrées sur cette machine.") : tr("Créez le premier compte pour commencer les tests.")}</p>
      <form onSubmit={auth} className="auth-form"><label>{tr("Identifiant")}<Input autoComplete="username" minLength={3} maxLength={32} value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
        <label>{tr("Mot de passe")}<Input type="password" autoComplete={authMode === "register" ? "new-password" : "current-password"} minLength={authMode === "register" ? 12 : 1} value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <Alert variant="destructive"><CircleAlert /><AlertDescription>{tr(error)}</AlertDescription></Alert>}
        <Button type="submit" disabled={busyAuth} className="wide-button">{busyAuth ? tr("Patientez…") : authMode === "register" ? tr("Créer le compte") : tr("Se connecter")}</Button>
      </form>
      {hasUsers && <Button variant="link" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setError(""); }} className="auth-switch">{authMode === "login" ? tr("Créer un autre compte") : tr("J’ai déjà un compte")}</Button>}
      <p className="auth-privacy">{tr("Vos contrats et résultats sont conservés localement.")}</p>
    </div></div></section>
  </main>;

  const filtered = audits.filter((audit) => audit.filename.toLowerCase().includes(search.toLowerCase()));
  const canChat = Boolean(selected?.explanation && llmAvailable);
  return <div className={`conversation-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""} ${resizingSidebar ? "sidebar-resizing" : ""}`} style={{ "--sidebar-width": sidebarCollapsed ? "0px" : `${sidebarWidth}px` } as CSSProperties}>
    {sidebarOpen && <button className="sidebar-backdrop" aria-label={tr("Fermer l’historique")} onClick={() => setSidebarOpen(false)} />}
    <aside id="audit-sidebar" className={`conversation-sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
      <div className="sidebar-top"><div className="sidebar-identity"><strong>SC Audit</strong><span>{tr("Espace de travail")}</span></div><Button variant="ghost" size="icon" className="sidebar-close" aria-label={tr("Fermer l’historique")} onClick={() => { if (window.innerWidth <= 850) setSidebarOpen(false); else setSidebarCollapsed(true); }}><X size={17} /></Button></div>
      <Button className="new-audit-button" onClick={newAudit} disabled={phase !== "idle" || pdfLoading}><Plus size={18} /> {tr("Nouvel audit")}</Button>
      <label className="history-search"><Search size={16} /><Input aria-label={tr("Rechercher dans l’historique")} placeholder={tr("Rechercher un contrat")} value={search} onChange={(event) => setSearch(event.target.value)} /></label>
      <div className="history-heading">{tr("Vos audits")} <span>{audits.length}</span></div>
      <nav className="sidebar-history" aria-label={tr("Historique des audits")}>
        {filtered.length ? filtered.map((audit) => <button key={audit.id} className={`history-item ${selected?.id === audit.id ? "history-active" : ""}`} onClick={() => selectAudit(audit.id)} disabled={phase !== "idle"}><FileCode2 size={17} /><span><strong>{audit.filename}</strong><small>{tr(labels[audit.result.triage])} · {audit.created_at.slice(0, 10)}</small></span></button>) : <p className="empty-history">{search ? tr("Aucun contrat trouvé.") : tr("Les analyses apparaîtront ici.")}</p>}
      </nav>
      <div className="sidebar-bottom"><button onClick={() => setMethodOpen(true)}><BookOpen size={17} /> {tr("Méthode")}</button><div className="account-anchor" ref={accountAnchor}><button className="profile-button" aria-expanded={accountMenuOpen} onClick={() => setAccountMenuOpen(!accountMenuOpen)}><Avatar avatar={user.avatar} name={user.username} /><span><strong>{user.username}</strong><small>{tr("Compte local")}</small></span><ChevronDown size={15} /></button>{accountMenuOpen && <div className="account-menu" role="menu"><button role="menuitem" onClick={() => { setProfileName(user.username); setProfileAvatar(user.avatar); setProfileError(""); setProfileOpen(true); setAccountMenuOpen(false); }}><UserRound size={16} />{tr("Profil")}</button><button role="menuitem" onClick={() => { setSettingsOpen(true); setAccountMenuOpen(false); }}><Settings2 size={16} />{tr("Paramètres")}</button><button role="menuitem" onClick={logout}><LogOut size={16} />{tr("Se déconnecter")}</button></div>}</div></div>
    </aside>
    {!sidebarCollapsed && <div className="sidebar-resize-handle" role="separator" aria-label={tr("Redimensionner l’historique")} aria-controls="audit-sidebar" aria-orientation="vertical" aria-valuemin={52} aria-valuemax={maxSidebarWidth()} aria-valuenow={sidebarWidth} tabIndex={0} onPointerDown={beginSidebarResize} onPointerMove={moveSidebarResize} onPointerUp={endSidebarResize} onPointerCancel={cancelSidebarResize} onKeyDown={resizeSidebarWithKeyboard} />}

    <section className="conversation-main">
      <header className="conversation-header"><Button variant="ghost" size="icon" className="menu-button" aria-label={tr("Afficher ou masquer l’historique")} aria-controls="audit-sidebar" onClick={toggleSidebar}><Menu size={20} /></Button><div className="header-title"><strong>{selected?.filename || tr("Nouvel audit")}</strong><span>{selected ? tr("Conversation d’audit") : tr("Prêt pour un contrat Solidity")}</span></div><span className="local-chip"><span /> {tr("Analyse locale")}</span>{selected && <div className="header-actions"><Button variant="ghost" size="icon" aria-label={tr("Ouvrir les preuves du code")} onClick={() => setEvidenceOpen(true)}><PanelRightOpen size={18} /></Button><Button variant="ghost" size="icon" aria-label={tr("Exporter JSON")} onClick={exportAudit}><Download size={17} /></Button><Button variant="ghost" size="icon" aria-label={tr("Supprimer l’audit")} onClick={removeAudit}><Trash2 size={17} /></Button></div>}</header>
      {error && <div className="thread-error" role="alert"><CircleAlert size={17} /><span>{tr(error)}</span><button aria-label={tr("Fermer l’erreur")} onClick={() => setError("")}><X size={16} /></button></div>}
      <div className="thread-scroll" ref={threadScroll}>
        <div className={`thread-inner ${!selected && phase === "idle" && !pdfLoading ? "thread-empty" : ""}`}>
          {!selected && phase === "idle" && !pdfLoading && <div className="empty-conversation"><div className="empty-symbol"><span className="symbol-monogram">SC</span></div><h1>{tr("Quel contrat voulez-vous examiner ?")}</h1><p>{tr("Ajoutez un contrat Solidity en `.sol` ou dans un PDF. Le modèle et l’analyse statique travaillent localement ; l’assistant intervient seulement après votre accord.")}</p><Button variant="outline" onClick={() => fileInput.current?.click()}><Paperclip size={17} /> {tr("Choisir un fichier .sol ou PDF")}</Button><div className="starter-hint">{tr("Ou essayez un des contrats de démonstration ci-dessous.")}</div><div className="starter-examples">{examples.slice(0, 6).map((example) => <button key={example.filename} onClick={() => startAudit(example.filename, example.source)}><FileCode2 size={15} /><span>{example.filename}</span><small>{tr(example.human_label)}</small></button>)}</div></div>}
          {pdfLoading && <Waiting kind="pdf" language={language} />}
          {(selected || pendingFile) && <div className="thread-entry user-entry"><div className="thread-content"><div className="upload-bubble"><FileCode2 size={19} /><span><strong>{selected?.filename || pendingFile}</strong><small>{tr("Contrat Solidity envoyé pour analyse")}</small></span><Check size={16} /></div></div></div>}
          {phase === "analyzing" && <><Waiting kind="analysis" language={language} /><JobProgress job={auditJob} language={language} selectedModels={activeModels} /></>}
          {selected && <><div className="thread-entry assistant-entry"><div className="assistant-avatar"><span className="assistant-monogram">SC</span></div><div className="thread-content"><div className="entry-author">SC Audit <span>{tr("Analyse locale")}</span></div><div className="result-message"><div className="result-lead"><div className={`result-icon state-${selected.result.triage}`}>{selected.result.triage === "no_alert" ? <CircleCheck size={22} /> : <CircleAlert size={22} />}</div><div><small>{tr("Résultat de l’analyse")}</small><h2>{tr(labels[selected.result.triage])}</h2></div></div><p>{stateText(selected.result, language)}</p><div className="result-facts"><div><span>{tr("Score de classe")}</span><strong>{score(selected.result)}</strong></div><div><span>{tr("Fonctions lues")}</span><strong>{selected.result.named_functions ?? "—"}</strong></div><div><span>{tr("Filtre statique : interaction externe")}</span><strong>{selected.result.static?.external_interaction_found ? tr("Repérée") : tr("Non repérée")}</strong></div></div><div className="result-foot"><p>{tr("Ce score n’est pas une probabilité de sûreté. Le détecteur cherche uniquement la réentrance et une revue humaine reste nécessaire.")}</p><Button variant="ghost" size="sm" onClick={() => setSourceOpen(!sourceOpen)}><Code2 size={15} /> {sourceOpen ? tr("Masquer le code") : tr("Voir le code")} <ChevronDown size={14} /></Button>{sourceOpen && <pre className="result-code"><code>{selected.source_text}</code></pre>}<Button variant="ghost" size="sm" onClick={() => setEvidenceOpen(true)}><PanelRightOpen size={15} /> {tr("Voir les lignes repérées")}</Button></div></div></div></div>
            {selected.result.models && <div className="thread-entry assistant-entry"><div className="assistant-avatar"><Code2 size={17} /></div><div className="thread-content"><ModelResults result={selected.result} language={language} /></div></div>}
            {!selected.explanation && <div className="explain-next explain-after-models"><p>{tr("Vous voulez comprendre ce résultat et poser des questions ?")}</p><Button onClick={openExplain} disabled={!llmAvailable || phase !== "idle"}><Sparkles size={16} /> {tr("Demander une explication")}</Button>{!llmAvailable && <small>{tr("L’assistant est indisponible pour le moment.")}</small>}</div>}
            {(phase === "explaining" || selected.explanation) && <div className="thread-entry user-entry"><div className="thread-content"><div className="user-bubble" dir="auto">{tr("Explique ce contrat")}</div><button className="copy-message" aria-label={tr("Copier la demande d’explication")} onClick={() => copyMessage("explain-request", "Explique ce contrat")}><Copy size={13} />{copiedId === "explain-request" ? tr("Copié") : tr("Copier")}</button></div></div>}
            {phase === "explaining" && <Waiting kind="explanation" language={language} />}
            {selected.explanation && <div className="thread-entry assistant-entry"><div className="assistant-avatar llm-avatar"><Sparkles size={17} /></div><div className="thread-content"><div className="entry-author">{tr("Assistant d’audit")} <span>{tr("Explication")}</span></div><Markdown text={selected.explanation} /><button className="copy-message" aria-label={tr("Copier l’explication")} onClick={() => copyMessage("explanation", selected.explanation || "")}><Copy size={13} />{copiedId === "explanation" ? tr("Copié") : tr("Copier")}</button></div></div>}
            {selected.messages.map((message, index) => message.role === "user" ? <div className="thread-entry user-entry" key={index}><div className="thread-content"><div className="user-bubble" dir="auto">{message.body}</div><button className="copy-message" aria-label={`${tr("Copier votre message")} ${index + 1}`} onClick={() => copyMessage(`message-${index}`, message.body)}><Copy size={13} />{copiedId === `message-${index}` ? tr("Copié") : tr("Copier")}</button></div></div> : <div className="thread-entry assistant-entry" key={index}><div className="assistant-avatar llm-avatar"><Sparkles size={17} /></div><div className="thread-content"><div className="entry-author">{tr("Assistant d’audit")}</div><Markdown text={message.body} /><button className="copy-message" aria-label={`${tr("Copier la réponse")} ${index + 1}`} onClick={() => copyMessage(`message-${index}`, message.body)}><Copy size={13} />{copiedId === `message-${index}` ? tr("Copié") : tr("Copier")}</button></div></div>)}
            {pendingQuestion && <div className="thread-entry user-entry"><div className="thread-content"><div className="user-bubble" dir="auto">{pendingQuestion}</div><button className="copy-message" aria-label={tr("Copier votre message en cours")} onClick={() => copyMessage("pending", pendingQuestion)}><Copy size={13} />{copiedId === "pending" ? tr("Copié") : tr("Copier")}</button></div></div>}
            {phase === "answering" && <Waiting kind="answer" language={language} />}
          </>}
          <div ref={threadEnd} />
        </div>
      </div>
      <div className="composer-wrap"><div className="composer-inner">
        {selected && !selected.explanation && <div className="composer-gate"><Sparkles size={16} /><span>{tr("Demandez l’explication pour ouvrir la conversation avec l’assistant.")}</span><Button size="sm" variant="outline" onClick={openExplain} disabled={!llmAvailable || phase !== "idle"}>{tr("Expliquer")}</Button></div>}
        <form className="chat-composer" onSubmit={submitDraft}><Textarea dir="auto" aria-label={tr("Votre message")} placeholder={!selected ? tr("Ajoutez un contrat .sol ou PDF pour commencer…") : selected.explanation ? tr("Posez votre question sur ce résultat…") : tr("L’explication doit être demandée avant le chat.")} value={question} onChange={(event) => setQuestion(event.target.value)} disabled={phase !== "idle" || !selected?.explanation} maxLength={2000} rows={2} onKeyDown={(event) => { if (selected && event.key === "Enter" && !event.shiftKey) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} /><div className="composer-tools"><div className="composer-left"><Button type="button" variant="ghost" size="icon" aria-label={tr("Ajouter un contrat Solidity")} onClick={() => fileInput.current?.click()} disabled={phase !== "idle" || pdfLoading || Boolean(selected)}><Paperclip size={18} /></Button><input ref={fileInput} type="file" accept=".sol,.pdf,application/pdf" onChange={pickFile} className="sr-only" aria-label={tr("Importer un fichier Solidity ou PDF")} />{!selected && <Button type="button" variant="ghost" size="sm" onClick={() => setShowExamples(!showExamples)} disabled={pdfLoading}><FileCode2 size={16} /> {tr("Exemples")} <ChevronDown size={14} /></Button>}</div><Button type="submit" size="icon" className="send-button" aria-label={tr("Envoyer le message")} disabled={phase !== "idle" || !canChat || !question.trim()}><ArrowUp size={18} /></Button></div></form>
        {showExamples && !selected && <div className="composer-examples">{examples.map((example) => <button key={example.filename} onClick={() => startAudit(example.filename, example.source)}>{example.filename}<span>{tr(example.human_label)}</span></button>)}</div>}
        <p className="composer-caption">{selected ? tr("Les réponses de l’assistant peuvent contenir des erreurs. La décision du détecteur reste inchangée.") : tr("Modèles sélectionnables + filtre statique · Réentrance uniquement · .sol 1 Mo / PDF 2 Mo")}</p>
      </div></div>
    </section>

    <Dialog open={explainOpen} onOpenChange={(open) => { setExplainOpen(open); if (!open) setExplainConsent(false); }}><DialogContent className="explain-dialog"><DialogHeader><DialogTitle>{tr("Avant de demander l’explication")}</DialogTitle><DialogDescription>{tr("Un service externe recevra les éléments suivants pour")} {selected?.filename}.</DialogDescription></DialogHeader><div className="send-summary"><div><Check size={16} /><span>{tr("Le triage, le score et les indices statiques")}</span></div><div><Check size={16} /><span>{tr("Au plus quatre extraits pertinents, pas le fichier complet")}</span></div><div><Check size={16} /><span>{tr("Aucun autre audit ni donnée de compte")}</span></div></div><p className="dialog-warning">{tr("L’explication peut se tromper et ne modifie pas la classification.")}</p><label className="explain-consent"><Checkbox checked={explainConsent} onCheckedChange={(value) => setExplainConsent(value === true)} /><span>{tr("J’accepte l’envoi de ces données du contrat à un service externe pour cette explication et les questions suivantes.")}</span></label><DialogFooter><DialogClose render={<Button variant="outline" />}>{tr("Annuler")}</DialogClose><Button onClick={explainResult} disabled={phase !== "idle" || !explainConsent}><Sparkles size={16} /> {tr("Envoyer et expliquer")}</Button></DialogFooter></DialogContent></Dialog>
    <Dialog open={pdfOpen} onOpenChange={setPdfOpen}><DialogContent className="pdf-dialog"><DialogHeader><DialogTitle>{tr("Vérifier le code extrait du PDF")}</DialogTitle><DialogDescription>{pdfPages} {tr(pdfPages > 1 ? "pages lues" : "page lue")} · {tr("Le PDF reste local. Vérifiez et corrigez le code Solidity avant l’analyse.")}</DialogDescription></DialogHeader><div className="pdf-preview-meta"><FileCode2 size={16} />{pdfFilename}</div><Textarea aria-label={tr("Code Solidity extrait du PDF")} className="pdf-source-preview" value={pdfSource} onChange={(event) => setPdfSource(event.target.value)} maxLength={1_000_000} /><p className="dialog-warning">{tr("L’extraction de texte peut déplacer des lignes ou ajouter des en-têtes. Seul le code affiché ici sera analysé.")}</p><DialogFooter><DialogClose render={<Button variant="outline" />}>{tr("Annuler")}</DialogClose><Button onClick={() => { setPdfOpen(false); void startAudit(pdfFilename, pdfSource); }} disabled={!pdfSource.trim()}><Code2 size={16} /> {tr("Analyser ce code")}</Button></DialogFooter></DialogContent></Dialog>
    <Dialog open={methodOpen} onOpenChange={setMethodOpen}><DialogContent className="settings-dialog"><DialogHeader><DialogTitle>{tr("Méthode d’analyse")}</DialogTitle><DialogDescription>{tr("Réentrance uniquement")}</DialogDescription></DialogHeader><div className="settings-section method-copy"><p>{tr("methodIntro")}</p><ol><li>{tr("methodStep1")}</li><li>{tr("methodStep2")}</li><li>{tr("methodStep3")}</li><li>{tr("methodStep4")}</li></ol><p>{tr("methodLimits")}</p><div className="settings-line"><span>{tr("Détection active")}</span><strong>{selectedModels.map((name) => tr(modelLabels[name])).join(" + ")} + {tr("analyse statique")}</strong></div><div className="settings-line"><span>{tr("Assistant")}</span><strong>{llmAvailable ? tr("Disponible") : tr("Indisponible")}</strong></div></div><DialogFooter><DialogClose render={<Button />}>{tr("Fermer")}</DialogClose></DialogFooter></DialogContent></Dialog>
    <Dialog open={profileOpen} onOpenChange={setProfileOpen}><DialogContent className="settings-dialog"><DialogHeader><DialogTitle>{tr("Profil")}</DialogTitle><DialogDescription>{tr("Choisissez un avatar prédéfini ou votre initiale.")}</DialogDescription></DialogHeader><form className="profile-form" onSubmit={saveProfile}><label>{tr("Nom d’utilisateur")}<Input value={profileName} onChange={(event) => setProfileName(event.target.value)} minLength={3} maxLength={32} required /></label><div><span className="field-label">{tr("Avatar")}</span><div className="avatar-options">{["initial", "avatar1", "avatar2", "avatar3", "avatar4", "avatar5"].map((choice) => <button key={choice} type="button" className={profileAvatar === choice ? "selected" : ""} aria-label={choice === "initial" ? tr("Initiale") : `${tr("Avatar")} ${choice.slice(-1)}`} aria-pressed={profileAvatar === choice} onClick={() => setProfileAvatar(choice)}><Avatar avatar={choice} name={profileName || user.username} /></button>)}</div></div><label>{tr("Mot de passe actuel")}<Input type="password" autoComplete="current-password" value={currentPassword} onChange={(event) => setCurrentPassword(event.target.value)} /></label><label>{tr("Nouveau mot de passe")}<Input type="password" autoComplete="new-password" minLength={newPassword ? 12 : undefined} value={newPassword} onChange={(event) => setNewPassword(event.target.value)} /></label>{profileError && <p className="profile-error" role="alert">{tr(profileError)}</p>}<DialogFooter><DialogClose render={<Button type="button" variant="outline" />}>{tr("Annuler")}</DialogClose><Button type="submit">{tr("Enregistrer")}</Button></DialogFooter></form></DialogContent></Dialog>
    <Dialog open={settingsOpen} onOpenChange={setSettingsOpen}><DialogContent className="settings-dialog"><DialogHeader><DialogTitle>{tr("Paramètres")}</DialogTitle><DialogDescription>{tr("Compte local")}</DialogDescription></DialogHeader><div className="settings-section"><div className="settings-line"><span>{tr("Langue")}</span></div><div className="language-picker">{languages.map((item) => <button key={item.code} className={language === item.code ? "active" : ""} onClick={() => changeLanguage(item.code)}>{item.name}</button>)}</div><div className="model-settings"><strong>{tr("Modèles pour les nouveaux audits")}</strong><p>{tr("Choisissez au moins un modèle. La décision reste expérimentale.")}</p>{modelNames.map((name) => <label key={name} className="model-option"><Checkbox checked={selectedModels.includes(name)} onCheckedChange={() => toggleModel(name)} disabled={!modelAvailability[name] && !selectedModels.includes(name)} /><span>{tr(modelLabels[name])}</span><small>{modelAvailability[name] ? tr("Disponible") : tr("Checkpoint absent")}</small></label>)}</div><div className="settings-danger"><Button variant="outline" onClick={clearAudits}><Trash2 size={16} />{tr("Supprimer tous les audits")}</Button><Button variant="outline" onClick={deleteAccount}><UserRound size={16} />{tr("Supprimer le compte")}</Button></div></div><DialogFooter><DialogClose render={<Button />}>{tr("Fermer")}</DialogClose></DialogFooter></DialogContent></Dialog>
    {evidenceOpen && selected && <EvidencePanel audit={selected} language={language} onClose={() => setEvidenceOpen(false)} />}
  </div>;
}
