"use client";

import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity, ArrowRight, BookOpen, Check, ChevronRight, CircleAlert, CircleCheck,
  ClipboardList, Code2, Download, FileCode2, FlaskConical, History, LockKeyhole,
  LogOut, MessageCircle, Send, ShieldCheck, Sparkles, Trash2, Upload, X,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

type User = { id: number; username: string };
type Triage = "review" | "model_signal_without_static_exposure" | "no_alert" | "not_evaluable";
type Result = {
  triage: Triage; named_functions?: number; method?: string; reason?: string;
  smartbert?: { decision: boolean; score_reentrancy: number; highest_scoring_function: string };
  static?: { external_interaction_found: boolean; exposed_functions: { contract: string; function: string; line: number }[] };
};
type AuditSummary = { id: string; filename: string; source_sha256: string; created_at: string; result: Result };
type Message = { role: "user" | "assistant"; body: string; created_at: string };
type Audit = AuditSummary & { source_text: string; explanation: string | null; messages: Message[] };
type Example = { filename: string; human_label: string; summary: string; observed_triage: Triage; source: string };
type ModelInfo = { active: string[]; trained_in_project: string[]; scope: string; note: string };
type View = "overview" | "new" | "history" | "assistant" | "method";

const labels: Record<Triage, string> = {
  review: "À examiner", model_signal_without_static_exposure: "Signal incertain",
  no_alert: "Aucune alerte", not_evaluable: "Non analysable",
};
const nav: { id: View; label: string; icon: typeof Activity }[] = [
  { id: "overview", label: "Vue d’ensemble", icon: Activity },
  { id: "new", label: "Nouvelle analyse", icon: FileCode2 },
  { id: "history", label: "Historique", icon: History },
  { id: "assistant", label: "Assistant NVIDIA", icon: MessageCircle },
  { id: "method", label: "Méthode", icon: BookOpen },
];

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

function StateBadge({ value }: { value: Triage }) {
  const Icon = value === "review" ? CircleAlert : value === "no_alert" ? CircleCheck : Activity;
  return <Badge variant="outline" className={`state-badge state-${value}`}><Icon size={13} />{labels[value]}</Badge>;
}

function Markdown({ text }: { text: string }) {
  return <div className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown></div>;
}

function score(result: Result) {
  return result.smartbert?.score_reentrancy === undefined ? "—" : `${(result.smartbert.score_reentrancy * 100).toFixed(1)} %`;
}

function observedText(result: Result) {
  if (result.triage === "no_alert") return "Le modèle n’a pas signalé de réentrance dans les fonctions lues.";
  if (result.triage === "review") return "Le modèle et le filtre statique ont produit un signal qui demande une revue humaine.";
  if (result.triage === "model_signal_without_static_exposure") return "Le modèle a produit un signal, sans interaction externe confirmée par le filtre.";
  return result.reason || "Le contrat n’a pas pu être évalué.";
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
  const [view, setView] = useState<View>("overview");
  const [audits, setAudits] = useState<AuditSummary[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [selected, setSelected] = useState<Audit | null>(null);
  const [models, setModels] = useState<ModelInfo | null>(null);
  const [source, setSource] = useState("");
  const [filename, setFilename] = useState("code_colle.sol");
  const [question, setQuestion] = useState("");
  const [chatConsent, setChatConsent] = useState(false);
  const [explainOpen, setExplainOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const chatBottom = useRef<HTMLDivElement>(null);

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
    Promise.all([api<AuditSummary[]>("/audits"), api<ModelInfo>("/models"), api<Example[]>("/examples")])
      .then(([items, info, samples]) => { setAudits(items); setModels(info); setExamples(samples); })
      .catch((err) => setError(err.message));
  }, [user]);

  useEffect(() => { if (view === "assistant") chatBottom.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }); }, [selected?.messages?.length, view]);

  async function auth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(""); setBusy(true);
    try {
      const signedIn = await api<User>(`/auth/${authMode}`, { method: "POST", body: JSON.stringify({ username, password }) });
      setUser(signedIn); setPassword(""); setHasUsers(true);
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function logout() {
    await api("/auth/logout", { method: "POST" }).catch(() => null);
    setUser(null); setSelected(null); setAudits([]); setView("overview"); setAuthMode("login"); setChatConsent(false);
  }

  async function selectAudit(id: string, nextView: View = "history") {
    setError("");
    try { setSelected(await api<Audit>(`/audits/${id}`)); setView(nextView); setChatConsent(false); }
    catch (err) { setError((err as Error).message); }
  }

  async function pickFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]; if (!file) return;
    if (!file.name.toLowerCase().endsWith(".sol")) { setError("Choisissez un fichier Solidity .sol."); return; }
    if (file.size > 1_000_000) { setError("Le fichier dépasse la limite de 1 Mo."); return; }
    setSource(await file.text()); setFilename(file.name); setError(""); setNotice("Fichier chargé. Vous pouvez examiner le code avant l’analyse.");
  }

  function loadExample(example: Example) {
    setSource(example.source); setFilename(example.filename); setNotice(`${example.filename} chargé dans l’éditeur.`); setError("");
    document.getElementById("source-editor")?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError(""); setNotice("");
    try {
      const audit = await api<Audit>("/audits", { method: "POST", body: JSON.stringify({ filename, source }) });
      setAudits(await api<AuditSummary[]>("/audits"));
      await selectAudit(audit.id); setNotice("Analyse enregistrée dans votre historique local.");
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function explainResult() {
    if (!selected) return; setBusy(true); setError("");
    try {
      await api(`/audits/${selected.id}/explain`, { method: "POST" });
      setSelected(await api<Audit>(`/audits/${selected.id}`)); setExplainOpen(false); setNotice("Explication NVIDIA ajoutée à cette analyse.");
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function sendQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); if (!selected || !question.trim() || !chatConsent) return;
    setBusy(true); setError("");
    try {
      await api(`/audits/${selected.id}/messages`, { method: "POST", body: JSON.stringify({ question }) });
      setQuestion(""); setChatConsent(false); setSelected(await api<Audit>(`/audits/${selected.id}`));
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function removeAudit() {
    if (!selected || !window.confirm(`Supprimer l’analyse de ${selected.filename} ?`)) return;
    setBusy(true); setError("");
    try {
      await api(`/audits/${selected.id}`, { method: "DELETE" });
      setAudits(await api<AuditSummary[]>("/audits")); setSelected(null); setNotice("Analyse supprimée.");
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  function exportAudit() {
    if (!selected) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(selected, null, 2)], { type: "application/json" }));
    const link = document.createElement("a"); link.href = url; link.download = `audit_${selected.id.slice(0, 8)}.json`;
    link.click(); URL.revokeObjectURL(url);
  }

  if (booting) return <main className="loading-screen"><ShieldCheck size={24} /> Chargement de l’atelier…</main>;

  if (!user) return <main className="auth-layout">
    <section className="auth-intro"><div className="auth-brand"><ShieldCheck size={24} /> SC Audit</div>
      <div><span className="eyebrow">Atelier académique</span><h1>Lire le contrat.<br />Examiner les preuves.</h1>
        <p>Analyse locale de la réentrance, historique d’audit et assistant NVIDIA pour comprendre les résultats.</p>
        <div className="auth-code"><span>function withdraw() external</span><span>→ signal du modèle</span><span>→ interaction externe</span><span>→ revue humaine</span></div>
      </div><p className="auth-foot">SmartBERTv2 · analyse statique · Solidity</p></section>
    <section className="auth-form-side"><Card className="auth-card"><CardContent className="auth-card-content">
      <div className="auth-icon"><LockKeyhole size={22} /></div><span className="eyebrow">Espace de travail local</span>
      <h2>{authMode === "register" ? "Créer votre compte" : "Content de vous revoir"}</h2>
      <p>{hasUsers ? "Retrouvez vos contrats et vos analyses enregistrées sur cette machine." : "Créez le premier compte pour commencer les tests."}</p>
      <form onSubmit={auth} className="auth-form"><label>Identifiant<Input autoComplete="username" minLength={3} maxLength={32} value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
        <label>Mot de passe<Input type="password" autoComplete={authMode === "register" ? "new-password" : "current-password"} minLength={authMode === "register" ? 12 : 1} value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <Alert variant="destructive"><CircleAlert /><AlertDescription>{error}</AlertDescription></Alert>}
        <Button type="submit" disabled={busy} className="wide-button">{busy ? "Patientez…" : authMode === "register" ? "Créer le compte" : "Se connecter"}<ArrowRight size={16} /></Button>
      </form>
      {hasUsers && <Button variant="link" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setError(""); }} className="auth-switch">{authMode === "login" ? "Créer un autre compte" : "J’ai déjà un compte"}</Button>}
      <p className="auth-privacy">Vos contrats et résultats sont conservés localement.</p>
    </CardContent></Card></section>
  </main>;

  const reviewCount = audits.filter((a) => a.result.triage === "review").length;
  const uncertainCount = audits.filter((a) => a.result.triage === "model_signal_without_static_exposure").length;
  const title = { overview: "Vue d’ensemble", new: "Nouvelle analyse", history: "Historique", assistant: "Assistant NVIDIA", method: "Méthode" }[view];
  return <div className="shell">
    <aside className="side-nav"><div className="side-brand"><div className="brand-icon"><ShieldCheck size={21} /></div><div><strong>SC Audit</strong><small>Atelier académique</small></div></div>
      <nav aria-label="Navigation principale">{nav.map(({ id, label, icon: Icon }) => <Button key={id} variant="ghost" className={`nav-link ${view === id ? "nav-active" : ""}`} onClick={() => { setView(id); setError(""); setNotice(""); }}><Icon size={17} />{label}</Button>)}</nav>
      <div className="side-foot"><div className="user-avatar">{user.username.slice(0, 1).toUpperCase()}</div><div><strong>{user.username}</strong><small>Compte local</small></div><Button variant="ghost" size="icon" aria-label="Se déconnecter" onClick={logout}><LogOut size={16} /></Button></div>
    </aside>
    <div className="shell-content"><header className="topbar"><div className="mobile-brand"><ShieldCheck size={20} /> SC Audit</div><div className="topbar-path">Atelier <ChevronRight size={14} /> <strong>{title}</strong></div><span className="local-indicator"><span /> Analyse locale</span></header>
      <div className="mobile-nav" aria-label="Navigation mobile">{nav.map(({ id, label, icon: Icon }) => <Button key={id} variant="ghost" className={view === id ? "mobile-active" : ""} onClick={() => { setView(id); setError(""); setNotice(""); }}><Icon size={16} />{label}</Button>)}</div>
      <main className="page-content">
        {error && <Alert variant="destructive" className="feedback"><CircleAlert /><AlertTitle>Action non terminée</AlertTitle><AlertDescription>{error}</AlertDescription><Button variant="ghost" size="icon" onClick={() => setError("")} aria-label="Fermer"><X size={16} /></Button></Alert>}
        {notice && <Alert className="feedback success-feedback"><Check /><AlertDescription>{notice}</AlertDescription><Button variant="ghost" size="icon" onClick={() => setNotice("")} aria-label="Fermer"><X size={16} /></Button></Alert>}

        {view === "overview" && <><div className="page-head"><div><span className="eyebrow">Espace de travail</span><h1>Vos contrats sous examen</h1><p>Retrouvez les résultats et ouvrez les cas qui demandent une revue.</p></div><Button onClick={() => setView("new")}><FileCode2 size={16} /> Analyser un contrat</Button></div>
          <section className="metric-strip" aria-label="Résumé"><div><strong>{audits.length}</strong><span>Analyses</span></div><div><strong>{reviewCount}</strong><span>À examiner</span></div><div><strong>{uncertainCount}</strong><span>Signaux incertains</span></div><div className="metric-note"><FlaskConical size={18} /><span>Réentrance uniquement<br />Triage expérimental</span></div></section>
          <section className="section-block"><div className="section-head"><div><h2>Analyses récentes</h2><p>Chaque résultat conserve ses indices et son code source.</p></div><Button variant="outline" onClick={() => setView("history")}>Tout voir <ArrowRight size={15} /></Button></div>
            {audits.length ? <div className="rows">{audits.slice(0, 6).map((audit) => <button key={audit.id} className="audit-row" onClick={() => selectAudit(audit.id)}><span className="row-file"><FileCode2 size={18} /></span><span className="row-main"><strong>{audit.filename}</strong><small>{audit.created_at} · {audit.result.named_functions ?? 0} fonctions</small></span><StateBadge value={audit.result.triage} /><ChevronRight size={17} /></button>)}</div> : <div className="empty-panel"><FileCode2 size={26} /><h3>Votre historique est vide</h3><p>Choisissez un exemple de test ou déposez votre premier contrat Solidity.</p><Button variant="outline" onClick={() => setView("new")}>Ouvrir l’analyse</Button></div>}</section>
          <section className="overview-foot"><div><h3>Jeu de test disponible</h3><p>Six contrats courts : positifs, négatifs et cas à revoir. Les résultats observés sont documentés.</p></div><Button variant="outline" onClick={() => setView("new")}>Essayer les exemples <ArrowRight size={15} /></Button></section>
        </>}

        {view === "new" && <><div className="page-head"><div><span className="eyebrow">Analyse de source</span><h1>Examiner un contrat</h1><p>Le triage s’exécute sur ce PC. Le résultat est ensuite enregistré dans votre historique.</p></div></div>
          <div className="section-head samples-head"><div><h2>Contrats de test</h2><p>Chargez un exemple, lisez le code, puis comparez le triage à la lecture humaine.</p></div><Badge variant="outline">{examples.length} fichiers</Badge></div>
          <div className="sample-grid">{examples.map((example) => <button key={example.filename} className="sample-card" onClick={() => loadExample(example)}><div><Badge variant="outline" className={`human-badge human-${example.human_label === "Positif" ? "positive" : example.human_label === "Négatif" ? "negative" : "uncertain"}`}>{example.human_label}</Badge><FileCode2 size={17} /></div><strong>{example.filename}</strong><p>{example.summary}</p><span>Charger dans l’éditeur <ArrowRight size={14} /></span></button>)}</div>
          <form onSubmit={analyze} className="editor-panel" id="source-editor"><div className="editor-top"><div><Code2 size={19} /><strong>Code Solidity</strong></div><label className="upload-label"><Upload size={15} /> Importer un .sol<Input type="file" accept=".sol" onChange={pickFile} aria-label="Importer un fichier Solidity" /></label></div>
            <div className="editor-meta"><label>Nom du fichier<Input value={filename} onChange={(e) => setFilename(e.target.value)} maxLength={120} /></label><span>Limite : 1 Mo · UTF-8</span></div>
            <Textarea className="source-input" aria-label="Code Solidity" spellCheck={false} placeholder={"pragma solidity ^0.8.20;\n\ncontract Exemple {\n    // Collez votre code ici\n}"} value={source} onChange={(e) => setSource(e.target.value)} required />
            <div className="editor-bottom"><p>SmartBERTv2 et le filtre statique recherchent des signaux de réentrance. Un résultat ne remplace pas un audit humain.</p><Button type="submit" disabled={busy || !source.trim()}>{busy ? "Analyse en cours…" : "Analyser et enregistrer"}<ArrowRight size={16} /></Button></div></form>
        </>}

        {view === "history" && <><div className="page-head"><div><span className="eyebrow">Dossiers d’audit</span><h1>Historique des analyses</h1><p>Ouvrez un contrat pour lire la décision, les indices et leurs limites.</p></div><Button variant="outline" onClick={() => setView("new")}><FileCode2 size={16} /> Nouvelle analyse</Button></div>
          <div className="history-layout"><div className="history-list">{audits.length ? audits.map((audit) => <button key={audit.id} className={`history-row ${selected?.id === audit.id ? "selected" : ""}`} onClick={() => selectAudit(audit.id)}><strong>{audit.filename}</strong><small>{audit.created_at}</small><StateBadge value={audit.result.triage} /></button>) : <div className="empty-panel"><p>Aucune analyse enregistrée.</p><Button onClick={() => setView("new")}>Commencer</Button></div>}</div>
            <div className="audit-detail">{selected ? <><div className="detail-head"><div><span className="eyebrow">Résultat enregistré</span><h2>{selected.filename}</h2><p>SHA-256 {selected.source_sha256.slice(0, 16)}… · {selected.created_at}</p></div><StateBadge value={selected.result.triage} /></div>
              <div className="finding"><div className={`finding-icon ${selected.result.triage}`}><ShieldCheck size={22} /></div><div><h3>{labels[selected.result.triage]}</h3><p>{observedText(selected.result)}</p></div></div>
              <div className="evidence-grid"><div><span>Fonctions lues</span><strong>{selected.result.named_functions ?? 0}</strong></div><div><span>Signal SmartBERT</span><strong>{selected.result.smartbert?.decision ? "Oui" : "Non"}</strong></div><div><span>Score de classe</span><strong>{score(selected.result)}</strong></div><div><span>Interaction externe</span><strong>{selected.result.static?.external_interaction_found ? "Oui" : "Non"}</strong></div></div>
              <p className="score-note">Score de classe réentrance : valeur interne du modèle, pas une probabilité d’exploitation ou de sûreté. Fonction la plus proche du signal : <code>{selected.result.smartbert?.highest_scoring_function || "indisponible"}</code>.</p>
              <Alert className="scope-alert"><CircleAlert /><AlertTitle>Ce résultat a un périmètre limité</AlertTitle><AlertDescription>Le détecteur recherche la réentrance. « Aucune alerte » ne prouve pas la sécurité du contrat ; une alerte demande une vérification humaine.</AlertDescription></Alert>
              {selected.result.static?.exposed_functions?.length ? <section className="detail-section"><h3>Fonctions avec interaction externe</h3><ul className="function-list">{selected.result.static.exposed_functions.map((fn, i) => <li key={i}><code>{fn.contract}.{fn.function}</code><span>ligne {fn.line}</span></li>)}</ul></section> : null}
              <details className="detail-section"><summary>Voir les indices techniques complets</summary><pre className="code-block">{JSON.stringify(selected.result, null, 2)}</pre></details>
              <details className="detail-section"><summary>Voir le code source enregistré</summary><pre className="code-block">{selected.source_text}</pre></details>
              <section className="detail-section explanation-section"><div className="section-head"><div><h3>Explication NVIDIA</h3><p>Une lecture rédigée à partir du résultat et d’extraits du code.</p></div>{llmAvailable && <Button variant="outline" onClick={() => setExplainOpen(true)}><Sparkles size={16} />{selected.explanation ? "Régénérer" : "Demander une explication"}</Button>}</div>
                {selected.explanation ? <Markdown text={selected.explanation} /> : <div className="explanation-empty"><Sparkles size={18} /><span>Aucune explication demandée pour cette analyse.</span></div>}
                {!llmAvailable && <p className="muted-copy">Configurez NVIDIA_API_KEY dans le .env local pour activer cette fonction.</p>}
              </section>
              <div className="detail-actions"><Button variant="outline" onClick={exportAudit}><Download size={15} />Exporter JSON</Button><Button variant="destructive" onClick={removeAudit} disabled={busy}><Trash2 size={15} />Supprimer</Button></div>
            </> : <div className="empty-panel"><ClipboardList size={25} /><h3>Choisissez une analyse</h3><p>Le dossier sélectionné s’ouvrira ici avec les indices du modèle.</p></div>}</div></div>
        </>}

        {view === "assistant" && <><div className="page-head"><div><span className="eyebrow">Comprendre un résultat</span><h1>Assistant d’audit</h1><p>Posez des questions sur un contrat enregistré. Les réponses sont générées par NVIDIA et peuvent contenir des erreurs.</p></div><Badge variant="outline" className="model-badge"><Sparkles size={13} />{llmModel || "Modèle NVIDIA"}</Badge></div>
          {audits.length ? <div className="chat-layout"><div className="chat-side"><h2>Contrat concerné</h2><label htmlFor="chat-audit">Choisir une analyse</label><select id="chat-audit" value={selected?.id ?? ""} onChange={(e) => selectAudit(e.target.value, "assistant")}><option value="" disabled>Choisissez un contrat</option>{audits.map((audit) => <option key={audit.id} value={audit.id}>{audit.filename} · {labels[audit.result.triage]}</option>)}</select>
            {selected && <div className="chat-summary"><StateBadge value={selected.result.triage} /><strong>{selected.filename}</strong><p>{observedText(selected.result)}</p><div><span>Score de classe</span><b>{score(selected.result)}</b></div><div><span>Interaction externe</span><b>{selected.result.static?.external_interaction_found ? "Oui" : "Non"}</b></div></div>}
            <div className="chat-disclosure"><LockKeyhole size={17} /><p>Les questions, le résultat et quelques extraits de code sont transmis à NVIDIA après votre accord. Le code complet reste dans la base locale.</p></div>
          </div><div className="chat-main">{selected ? <><div className="chat-messages"><div className="chat-welcome"><div className="welcome-icon"><MessageCircle size={20} /></div><h2>Parlons de {selected.filename}</h2><p>Bonjour. Le triage indique <strong>{labels[selected.result.triage].toLowerCase()}</strong>, avec un score de classe de <strong>{score(selected.result)}</strong>. Je peux expliquer les indices, les limites et les fonctions à vérifier. Que souhaitez-vous éclaircir ?</p><div className="suggestions">{["Pourquoi ce résultat ?", "Quelles fonctions faut-il vérifier ?", "Quelle est la limite de ce score ?"].map((item) => <Button key={item} variant="outline" onClick={() => setQuestion(item)}>{item}</Button>)}</div></div>
                {selected.messages?.map((message, i) => <div key={i} className={`chat-message ${message.role}`}><div className="message-icon">{message.role === "assistant" ? <Sparkles size={15} /> : user.username.slice(0, 1).toUpperCase()}</div><div><strong>{message.role === "assistant" ? "Assistant NVIDIA" : "Vous"}</strong><Markdown text={message.body} /></div></div>)}<div ref={chatBottom} /></div>
              <form onSubmit={sendQuestion} className="chat-compose"><div className="consent-line"><Checkbox id="chat-consent" checked={chatConsent} onCheckedChange={(value) => setChatConsent(value === true)} /><label htmlFor="chat-consent">J’ai compris que ma question et des extraits de ce contrat seront envoyés à NVIDIA.</label></div><div className="compose-row"><Input aria-label="Votre question" placeholder="Écrivez votre question sur cette analyse…" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={2000} disabled={!llmAvailable || busy} /><Button type="submit" disabled={!llmAvailable || busy || !question.trim() || !chatConsent}><Send size={16} />{busy ? "Envoi…" : "Envoyer"}</Button></div>{!llmAvailable && <p className="muted-copy">NVIDIA_API_KEY est nécessaire pour activer le chat.</p>}</form>
            </> : <div className="empty-panel"><MessageCircle size={25} /><h3>Choisissez un contrat</h3><p>L’assistant utilisera le résultat de cette analyse pour répondre.</p></div>}</div></div> : <div className="empty-panel"><MessageCircle size={25} /><h3>Analyse nécessaire</h3><p>Enregistrez un contrat avant d’ouvrir l’assistant.</p><Button onClick={() => setView("new")}>Analyser un contrat</Button></div>}
        </>}

        {view === "method" && <><div className="page-head"><div><span className="eyebrow">Protocole et limites</span><h1>Ce que mesure l’atelier</h1><p>Un triage expérimental de la réentrance dans le code source Solidity.</p></div></div>
          <div className="method-grid"><section><div className="method-icon"><Activity size={20} /></div><h2>Détection active</h2><ol>{models?.active.map((name) => <li key={name}>{name}</li>)}</ol><p>Une alerte « À examiner » demande un signal SmartBERT et une interaction externe repérée par le filtre.</p></section><section><div className="method-icon"><FlaskConical size={20} /></div><h2>Modèles entraînés dans le projet</h2><p>{models?.trained_in_project.join(" · ")}</p><p>{models?.note}</p></section><section><div className="method-icon"><ClipboardList size={20} /></div><h2>Résultats externes</h2><p>Sur RSD, SmartBERT + filtre statique : F1 <strong>0,709</strong>. Sur BlockBench, le F1 descriptif est <strong>0,286</strong>, avec seulement trois positifs.</p><p>Ces cohortes ont des limites et ne prouvent pas une performance générale.</p></section><section><div className="method-icon"><Sparkles size={20} /></div><h2>Rôle du LLM</h2><p>Nemotron 3.5 Lightning répond à vos questions sur les indices disponibles. Il ne remplace pas le détecteur et ne modifie pas la décision enregistrée.</p><p>Un appel de démonstration a été validé avec un contrat synthétique.</p></section></div>
          <Alert className="method-alert"><CircleAlert /><AlertTitle>Interpréter avec prudence</AlertTitle><AlertDescription>Le score affiché est un score de classe du modèle. Il n’est ni une probabilité d’exploitation ni une garantie de sûreté. Les six exemples de test illustrent aussi des fausses alertes.</AlertDescription></Alert>
        </>}
      </main>
    </div>

    <Dialog open={explainOpen} onOpenChange={setExplainOpen}><DialogContent className="explain-dialog"><DialogHeader><div className="dialog-icon"><Sparkles size={20} /></div><DialogTitle>Avant de demander l’explication</DialogTitle><DialogDescription>Voici ce que l’assistant NVIDIA recevra pour {selected?.filename}.</DialogDescription></DialogHeader>
      <div className="send-summary"><div><Check size={16} /><span>Le résultat du triage, le score et les indices statiques</span></div><div><Check size={16} /><span>Au plus quatre extraits de fonctions pertinentes, pas le fichier complet</span></div><div><Check size={16} /><span>Jusqu’à trois passages de la documentation locale</span></div></div>
      <p className="dialog-warning">L’assistant rédige une explication en Markdown. Il peut se tromper et ne change pas le verdict du modèle. Cette action transmet les éléments ci-dessus au service NVIDIA.</p>
      <DialogFooter><DialogClose render={<Button variant="outline" />}>Annuler</DialogClose><Button onClick={explainResult} disabled={busy}><Sparkles size={15} />{busy ? "Rédaction…" : "Envoyer et expliquer"}</Button></DialogFooter>
    </DialogContent></Dialog>
  </div>;
}
