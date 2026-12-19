"use client";

import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUp, BookOpen, Check, ChevronDown, CircleAlert, CircleCheck,
  Code2, Copy, Download, FileCode2, LoaderCircle, LogOut, Menu,
  Paperclip, Plus, Search, Settings2, ShieldCheck, Sparkles, Trash2, X,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

type User = { id: number; username: string };
type Triage = "review" | "model_signal_without_static_exposure" | "no_alert" | "not_evaluable";
type Result = {
  triage: Triage; named_functions?: number; reason?: string;
  smartbert?: { decision: boolean; score_reentrancy: number; highest_scoring_function: string };
  static?: { external_interaction_found: boolean; exposed_functions: { contract: string; function: string; line: number }[] };
};
type AuditSummary = { id: string; filename: string; created_at: string; result: Result };
type Message = { role: "user" | "assistant"; body: string; created_at: string };
type Audit = AuditSummary & { source_text: string; explanation: string | null; messages: Message[] };
type Example = { filename: string; human_label: string; summary: string; observed_triage: Triage; source: string };
type ModelInfo = { active: string[]; trained_in_project: string[]; scope: string; note: string };
type Phase = "idle" | "analyzing" | "explaining" | "answering";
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
  return result.smartbert?.score_reentrancy === undefined ? "—" : `${(result.smartbert.score_reentrancy * 100).toFixed(1)} %`;
}
function stateText(result: Result) {
  if (result.triage === "review") return "Le signal du modèle et l’interaction externe demandent une revue humaine.";
  if (result.triage === "no_alert") return "Aucun signal de réentrance retenu dans ce périmètre.";
  if (result.triage === "model_signal_without_static_exposure") return "Le modèle signale un risque, sans interaction externe repérée par le filtre.";
  return result.reason || "Le code n’a pas pu être évalué.";
}
function Markdown({ text }: { text: string }) {
  return <div className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown></div>;
}
function Waiting({ kind }: { kind: "pdf" | "analysis" | "explanation" | "answer" }) {
  const title = kind === "pdf" ? "Lecture du PDF" : kind === "analysis" ? "Examen du contrat" : kind === "explanation" ? "Rédaction de l’explication" : "L’assistant réfléchit";
  const detail = kind === "pdf" ? "Extraction du texte Solidity avant vérification" : kind === "analysis" ? "Lecture des fonctions · SmartBERTv2 · interactions externes" : kind === "explanation" ? "NVIDIA prépare une lecture du résultat" : "NVIDIA prépare sa réponse";
  return <div className="thread-entry assistant-entry" role="status" aria-live="polite"><div className="assistant-avatar"><LoaderCircle size={17} className="spin-icon" /></div><div className="thread-content"><div className="entry-author">SC Audit</div><div className="waiting-title">{title}<span className="thinking-dots"><i /><i /><i /></span></div><p className="waiting-detail">{detail}</p></div></div>;
}

export default function Home() {
  const [booting, setBooting] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [hasUsers, setHasUsers] = useState(false);
  const [llmAvailable, setLlmAvailable] = useState(false);
  const [llmModel, setLlmModel] = useState("");
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [audits, setAudits] = useState<AuditSummary[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [models, setModels] = useState<ModelInfo | null>(null);
  const [selected, setSelected] = useState<Audit | null>(null);
  const [question, setQuestion] = useState("");
  const [explainConsent, setExplainConsent] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [pendingFile, setPendingFile] = useState("");
  const [pendingQuestion, setPendingQuestion] = useState("");
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [showExamples, setShowExamples] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [explainOpen, setExplainOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sourceOpen, setSourceOpen] = useState(false);
  const [pdfOpen, setPdfOpen] = useState(false);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfSource, setPdfSource] = useState("");
  const [pdfFilename, setPdfFilename] = useState("");
  const [pdfPages, setPdfPages] = useState(0);
  const [busyAuth, setBusyAuth] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const threadScroll = useRef<HTMLDivElement>(null);

  useEffect(() => {
    (async () => {
      try {
        const status = await api<{ has_users: boolean; llm_available: boolean; llm_model: string }>("/auth/status");
        setHasUsers(status.has_users); setLlmAvailable(status.llm_available); setLlmModel(status.llm_model);
        if (!status.has_users) setAuthMode("register");
        const me = await api<User>("/auth/me").catch(() => null);
        if (me) setUser(me);
      } catch (err) { setError((err as Error).message); }
      finally { setBooting(false); }
    })();
  }, []);
  useEffect(() => {
    if (!user) return;
    Promise.all([api<AuditSummary[]>("/audits"), api<Example[]>("/examples"), api<ModelInfo>("/models")])
      .then(([items, samples, info]) => { setAudits(items); setExamples(samples); setModels(info); })
      .catch((err) => setError(err.message));
  }, [user]);
  useEffect(() => {
    if (selected || phase !== "idle") threadEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [selected, phase, pendingQuestion]);

  async function auth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(""); setBusyAuth(true);
    try {
      const signedIn = await api<User>(`/auth/${authMode}`, { method: "POST", body: JSON.stringify({ username, password }) });
      setUser(signedIn); setPassword(""); setHasUsers(true);
    } catch (err) { setError((err as Error).message); }
    finally { setBusyAuth(false); }
  }
  async function logout() {
    await api("/auth/logout", { method: "POST" }).catch(() => null);
    setUser(null); setSelected(null); setAudits([]); setExplainConsent(false); setSettingsOpen(false);
  }
  function newAudit() {
    setSelected(null); setQuestion(""); setExplainConsent(false); setPendingFile("");
    setPendingQuestion(""); setError(""); setShowExamples(false); setSidebarOpen(false); setSourceOpen(false); setPdfOpen(false);
    threadScroll.current?.scrollTo({ top: 0 });
  }
  async function selectAudit(id: string) {
    setError(""); setSidebarOpen(false); setPendingQuestion(""); setExplainConsent(false); setSourceOpen(false);
    try { setSelected(await api<Audit>(`/audits/${id}`)); }
    catch (err) { setError((err as Error).message); }
  }
  async function startAudit(name: string, source: string) {
    if (!source.trim() || phase !== "idle") return;
    setPendingFile(name); setPhase("analyzing"); setError(""); setShowExamples(false); setSelected(null);
    try {
      const audit = await api<Audit>("/audits", { method: "POST", body: JSON.stringify({ filename: name, source }) });
      setSelected(await api<Audit>(`/audits/${audit.id}`));
      setAudits(await api<AuditSummary[]>("/audits")); setPendingFile("");
    } catch (err) {
      setError((err as Error).message); setPendingFile("");
    } finally { setPhase("idle"); }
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
      await api(`/audits/${id}/explain`, { method: "POST" });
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
      setError(`Message non envoyé : ${(err as Error).message}`); setQuestion(text); setPendingQuestion("");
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

  if (booting) return <main className="loading-screen"><ShieldCheck size={24} /> Chargement de SC Audit…</main>;
  if (!user) return <main className="auth-layout">
    <section className="auth-intro"><div className="auth-brand"><ShieldCheck size={24} /> SC Audit</div>
      <div><span className="eyebrow">Atelier académique</span><h1>Lire le contrat.<br />Examiner les preuves.</h1>
        <p>Analyse locale de la réentrance, historique d’audit et assistant NVIDIA pour comprendre les résultats.</p>
        <div className="auth-code"><span>function withdraw() external</span><span>→ signal du modèle</span><span>→ interaction externe</span><span>→ revue humaine</span></div>
      </div><p className="auth-foot">SmartBERTv2 · analyse statique · Solidity</p></section>
    <section className="auth-form-side"><div className="auth-card"><div className="auth-card-content">
      <div className="auth-icon"><ShieldCheck size={22} /></div><span className="eyebrow">Espace de travail local</span>
      <h2>{authMode === "register" ? "Créer votre compte" : "Content de vous revoir"}</h2>
      <p>{hasUsers ? "Retrouvez vos contrats et vos analyses enregistrées sur cette machine." : "Créez le premier compte pour commencer les tests."}</p>
      <form onSubmit={auth} className="auth-form"><label>Identifiant<Input autoComplete="username" minLength={3} maxLength={32} value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
        <label>Mot de passe<Input type="password" autoComplete={authMode === "register" ? "new-password" : "current-password"} minLength={authMode === "register" ? 12 : 1} value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <Alert variant="destructive"><CircleAlert /><AlertDescription>{error}</AlertDescription></Alert>}
        <Button type="submit" disabled={busyAuth} className="wide-button">{busyAuth ? "Patientez…" : authMode === "register" ? "Créer le compte" : "Se connecter"}</Button>
      </form>
      {hasUsers && <Button variant="link" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setError(""); }} className="auth-switch">{authMode === "login" ? "Créer un autre compte" : "J’ai déjà un compte"}</Button>}
      <p className="auth-privacy">Vos contrats et résultats sont conservés localement.</p>
    </div></div></section>
  </main>;

  const filtered = audits.filter((audit) => audit.filename.toLowerCase().includes(search.toLowerCase()));
  const canChat = Boolean(selected?.explanation && llmAvailable);
  return <div className="conversation-shell">
    {sidebarOpen && <button className="sidebar-backdrop" aria-label="Fermer l’historique" onClick={() => setSidebarOpen(false)} />}
    <aside className={`conversation-sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
      <div className="sidebar-top"><div className="sidebar-identity"><div className="identity-mark"><ShieldCheck size={18} /></div><strong>SC Audit</strong><span>Workspace</span></div><Button variant="ghost" size="icon" className="sidebar-close" aria-label="Fermer" onClick={() => setSidebarOpen(false)}><X size={17} /></Button></div>
      <Button className="new-audit-button" onClick={newAudit} disabled={phase !== "idle" || pdfLoading}><Plus size={18} /> Nouvel audit</Button>
      <label className="history-search"><Search size={16} /><Input aria-label="Rechercher dans l’historique" placeholder="Rechercher un contrat" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
      <div className="history-heading">Vos audits <span>{audits.length}</span></div>
      <nav className="sidebar-history" aria-label="Historique des audits">
        {filtered.length ? filtered.map((audit) => <button key={audit.id} className={`history-item ${selected?.id === audit.id ? "history-active" : ""}`} onClick={() => selectAudit(audit.id)} disabled={phase !== "idle"}><FileCode2 size={17} /><span><strong>{audit.filename}</strong><small>{labels[audit.result.triage]} · {audit.created_at.slice(0, 10)}</small></span></button>) : <p className="empty-history">{search ? "Aucun contrat trouvé." : "Les analyses apparaîtront ici."}</p>}
      </nav>
      <div className="sidebar-bottom"><button onClick={() => setSettingsOpen(true)}><Settings2 size={17} /> Paramètres</button><button onClick={() => setSettingsOpen(true)}><BookOpen size={17} /> Méthode</button><button className="profile-button" onClick={() => setSettingsOpen(true)}><span className="profile-avatar">{user.username.slice(0, 1).toUpperCase()}</span><span><strong>{user.username}</strong><small>Compte local</small></span><ChevronDown size={15} /></button></div>
    </aside>

    <section className="conversation-main">
      <header className="conversation-header"><Button variant="ghost" size="icon" className="menu-button" aria-label="Ouvrir l’historique" onClick={() => setSidebarOpen(true)}><Menu size={20} /></Button><div className="header-title"><strong>{selected?.filename || "Nouvel audit"}</strong><span>{selected ? "Conversation d’audit" : "Prêt pour un contrat Solidity"}</span></div><span className="local-chip"><span /> Analyse locale</span>{selected && <div className="header-actions"><Button variant="ghost" size="icon" aria-label="Exporter JSON" onClick={exportAudit}><Download size={17} /></Button><Button variant="ghost" size="icon" aria-label="Supprimer l’audit" onClick={removeAudit}><Trash2 size={17} /></Button></div>}</header>
      {error && <div className="thread-error" role="alert"><CircleAlert size={17} /><span>{error}</span><button aria-label="Fermer l’erreur" onClick={() => setError("")}><X size={16} /></button></div>}
      <div className="thread-scroll" ref={threadScroll}>
        <div className={`thread-inner ${!selected && phase === "idle" && !pdfLoading ? "thread-empty" : ""}`}>
          {!selected && phase === "idle" && !pdfLoading && <div className="empty-conversation"><div className="empty-symbol"><ShieldCheck size={30} /></div><h1>Quel contrat voulez-vous examiner ?</h1><p>Ajoutez un contrat Solidity en `.sol` ou dans un PDF. Le modèle et l’analyse statique travaillent localement ; l’assistant intervient seulement après votre accord.</p><Button variant="outline" onClick={() => fileInput.current?.click()}><Paperclip size={17} /> Choisir un fichier .sol ou PDF</Button><div className="starter-hint">Ou essayez un des contrats de démonstration ci-dessous.</div><div className="starter-examples">{examples.slice(0, 6).map((example) => <button key={example.filename} onClick={() => startAudit(example.filename, example.source)}><FileCode2 size={15} /><span>{example.filename}</span><small>{example.human_label}</small></button>)}</div></div>}
          {pdfLoading && <Waiting kind="pdf" />}
          {(selected || pendingFile) && <div className="thread-entry user-entry"><div className="thread-content"><div className="upload-bubble"><FileCode2 size={19} /><span><strong>{selected?.filename || pendingFile}</strong><small>Contrat Solidity envoyé pour analyse</small></span><Check size={16} /></div></div></div>}
          {phase === "analyzing" && <Waiting kind="analysis" />}
          {selected && <><div className="thread-entry assistant-entry"><div className="assistant-avatar"><ShieldCheck size={17} /></div><div className="thread-content"><div className="entry-author">SC Audit <span>Analyse locale</span></div><div className="result-message"><div className="result-lead"><div className={`result-icon state-${selected.result.triage}`}>{selected.result.triage === "no_alert" ? <CircleCheck size={22} /> : <CircleAlert size={22} />}</div><div><small>Résultat de l’analyse</small><h2>{labels[selected.result.triage]}</h2></div></div><p>{stateText(selected.result)}</p><div className="result-facts"><div><span>Score de classe</span><strong>{score(selected.result)}</strong></div><div><span>Fonctions lues</span><strong>{selected.result.named_functions ?? "—"}</strong></div><div><span>Interaction externe</span><strong>{selected.result.static?.external_interaction_found ? "Repérée" : "Non repérée"}</strong></div></div><div className="result-foot"><p>Ce score n’est pas une probabilité de sûreté. Le détecteur cherche uniquement la réentrance et une revue humaine reste nécessaire.</p><Button variant="ghost" size="sm" onClick={() => setSourceOpen(!sourceOpen)}><Code2 size={15} /> {sourceOpen ? "Masquer le code" : "Voir le code"} <ChevronDown size={14} /></Button>{sourceOpen && <pre className="result-code"><code>{selected.source_text}</code></pre>}</div></div>{!selected.explanation && <div className="explain-next"><p>Vous voulez comprendre ce résultat et poser des questions ?</p><Button onClick={openExplain} disabled={!llmAvailable || phase !== "idle"}><Sparkles size={16} /> Expliquer avec NVIDIA</Button>{!llmAvailable && <small>Ajoutez NVIDIA_API_KEY pour activer l’explication.</small>}</div>}</div></div>
            {(phase === "explaining" || selected.explanation) && <div className="thread-entry user-entry"><div className="thread-content"><div className="user-bubble">Explique ce contrat</div><button className="copy-message" aria-label="Copier la demande d’explication" onClick={() => copyMessage("explain-request", "Explique ce contrat")}><Copy size={13} />{copiedId === "explain-request" ? "Copié" : "Copier"}</button></div></div>}
            {phase === "explaining" && <Waiting kind="explanation" />}
            {selected.explanation && <div className="thread-entry assistant-entry"><div className="assistant-avatar llm-avatar"><Sparkles size={17} /></div><div className="thread-content"><div className="entry-author">Assistant NVIDIA <span>Explication</span></div><Markdown text={selected.explanation} /><button className="copy-message" aria-label="Copier l’explication NVIDIA" onClick={() => copyMessage("explanation", selected.explanation || "")}><Copy size={13} />{copiedId === "explanation" ? "Copié" : "Copier"}</button></div></div>}
            {selected.messages.map((message, index) => message.role === "user" ? <div className="thread-entry user-entry" key={index}><div className="thread-content"><div className="user-bubble">{message.body}</div><button className="copy-message" aria-label={`Copier votre message ${index + 1}`} onClick={() => copyMessage(`message-${index}`, message.body)}><Copy size={13} />{copiedId === `message-${index}` ? "Copié" : "Copier"}</button></div></div> : <div className="thread-entry assistant-entry" key={index}><div className="assistant-avatar llm-avatar"><Sparkles size={17} /></div><div className="thread-content"><div className="entry-author">Assistant NVIDIA</div><Markdown text={message.body} /><button className="copy-message" aria-label={`Copier la réponse ${index + 1}`} onClick={() => copyMessage(`message-${index}`, message.body)}><Copy size={13} />{copiedId === `message-${index}` ? "Copié" : "Copier"}</button></div></div>)}
            {pendingQuestion && <div className="thread-entry user-entry"><div className="thread-content"><div className="user-bubble">{pendingQuestion}</div><button className="copy-message" aria-label="Copier votre message en cours" onClick={() => copyMessage("pending", pendingQuestion)}><Copy size={13} />{copiedId === "pending" ? "Copié" : "Copier"}</button></div></div>}
            {phase === "answering" && <Waiting kind="answer" />}
          </>}
          <div ref={threadEnd} />
        </div>
      </div>
      <div className="composer-wrap"><div className="composer-inner">
        {selected && !selected.explanation && <div className="composer-gate"><Sparkles size={16} /><span>Demandez l’explication pour ouvrir la conversation avec l’assistant.</span><Button size="sm" variant="outline" onClick={openExplain} disabled={!llmAvailable || phase !== "idle"}>Expliquer</Button></div>}
        <form className="chat-composer" onSubmit={submitDraft}><Textarea aria-label="Votre message" placeholder={!selected ? "Ajoutez un contrat .sol ou PDF pour commencer…" : selected.explanation ? "Posez votre question sur ce résultat…" : "L’explication doit être demandée avant le chat."} value={question} onChange={(event) => setQuestion(event.target.value)} disabled={phase !== "idle" || !selected?.explanation} maxLength={2000} rows={2} onKeyDown={(event) => { if (selected && event.key === "Enter" && !event.shiftKey) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} /><div className="composer-tools"><div className="composer-left"><Button type="button" variant="ghost" size="icon" aria-label="Ajouter un contrat Solidity" onClick={() => fileInput.current?.click()} disabled={phase !== "idle" || pdfLoading || Boolean(selected)}><Paperclip size={18} /></Button><input ref={fileInput} type="file" accept=".sol,.pdf,application/pdf" onChange={pickFile} className="sr-only" aria-label="Importer un fichier Solidity ou PDF" />{!selected && <Button type="button" variant="ghost" size="sm" onClick={() => setShowExamples(!showExamples)} disabled={pdfLoading}><FileCode2 size={16} /> Exemples <ChevronDown size={14} /></Button>}</div><Button type="submit" size="icon" className="send-button" aria-label="Envoyer le message" disabled={phase !== "idle" || !canChat || !question.trim()}><ArrowUp size={18} /></Button></div></form>
        {showExamples && !selected && <div className="composer-examples">{examples.map((example) => <button key={example.filename} onClick={() => startAudit(example.filename, example.source)}>{example.filename}<span>{example.human_label}</span></button>)}</div>}
        <p className="composer-caption">{selected ? "Les réponses NVIDIA peuvent contenir des erreurs. La décision du détecteur reste inchangée." : "SmartBERTv2 + filtre statique · Réentrance uniquement · .sol 1 Mo / PDF 2 Mo"}</p>
      </div></div>
    </section>

    <Dialog open={explainOpen} onOpenChange={(open) => { setExplainOpen(open); if (!open) setExplainConsent(false); }}><DialogContent className="explain-dialog"><DialogHeader><DialogTitle>Avant de demander l’explication</DialogTitle><DialogDescription>NVIDIA recevra les éléments suivants pour {selected?.filename}.</DialogDescription></DialogHeader><div className="send-summary"><div><Check size={16} /><span>Le triage, le score et les indices statiques</span></div><div><Check size={16} /><span>Au plus quatre extraits pertinents, pas le fichier complet</span></div><div><Check size={16} /><span>Jusqu’à trois passages de la documentation locale</span></div></div><p className="dialog-warning">L’explication peut se tromper et ne modifie pas la classification.</p><label className="explain-consent"><Checkbox checked={explainConsent} onCheckedChange={(value) => setExplainConsent(value === true)} /><span>J’accepte que ces données du contrat soient envoyées à NVIDIA pour cette explication et les questions suivantes.</span></label><DialogFooter><DialogClose render={<Button variant="outline" />}>Annuler</DialogClose><Button onClick={explainResult} disabled={phase !== "idle" || !explainConsent}><Sparkles size={16} /> Envoyer et expliquer</Button></DialogFooter></DialogContent></Dialog>
    <Dialog open={pdfOpen} onOpenChange={setPdfOpen}><DialogContent className="pdf-dialog"><DialogHeader><DialogTitle>Vérifier le code extrait du PDF</DialogTitle><DialogDescription>{pdfPages} page{pdfPages > 1 ? "s" : ""} lue{pdfPages > 1 ? "s" : ""} · le PDF reste local. Vérifiez et corrigez le code Solidity avant l’analyse.</DialogDescription></DialogHeader><div className="pdf-preview-meta"><FileCode2 size={16} />{pdfFilename}</div><Textarea aria-label="Code Solidity extrait du PDF" className="pdf-source-preview" value={pdfSource} onChange={(event) => setPdfSource(event.target.value)} maxLength={1_000_000} /><p className="dialog-warning">L’extraction de texte peut déplacer des lignes ou ajouter des en-têtes. Seul le code affiché ici sera analysé.</p><DialogFooter><DialogClose render={<Button variant="outline" />}>Annuler</DialogClose><Button onClick={() => { setPdfOpen(false); void startAudit(pdfFilename, pdfSource); }} disabled={!pdfSource.trim()}><ShieldCheck size={16} /> Analyser ce code</Button></DialogFooter></DialogContent></Dialog>
    <Dialog open={settingsOpen} onOpenChange={setSettingsOpen}><DialogContent className="settings-dialog"><DialogHeader><DialogTitle>Paramètres et méthode</DialogTitle><DialogDescription>Votre espace de travail local</DialogDescription></DialogHeader><div className="settings-section"><div className="settings-profile"><span className="profile-avatar">{user.username.slice(0, 1).toUpperCase()}</span><div><strong>{user.username}</strong><small>Compte local</small></div></div><div className="settings-line"><span>Détection active</span><strong>SmartBERTv2 + analyse statique</strong></div><div className="settings-line"><span>Périmètre</span><strong>{models?.scope || "Réentrance uniquement"}</strong></div><div className="settings-line"><span>Assistant</span><strong>{llmAvailable ? llmModel : "Clé NVIDIA non configurée"}</strong></div><p>Les modèles Random Forest, XGBoost, SVM et Bi-LSTM sont documentés dans le rapport ; ils ne participent pas à l’inférence de cette interface.</p></div><DialogFooter><Button variant="outline" onClick={logout}><LogOut size={16} /> Se déconnecter</Button><DialogClose render={<Button />}>Fermer</DialogClose></DialogFooter></DialogContent></Dialog>
  </div>;
}
