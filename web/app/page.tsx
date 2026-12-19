"use client";

import { ChangeEvent, FormEvent, useEffect, useState } from "react";

type User = { id: number; username: string };
type Result = {
  triage: "review" | "model_signal_without_static_exposure" | "no_alert" | "not_evaluable";
  named_functions?: number;
  method?: string;
  reason?: string;
  smartbert?: { decision: boolean; score_reentrancy: number; highest_scoring_function: string };
  static?: { external_interaction_found: boolean; exposed_functions: { contract: string; function: string; line: number }[] };
};
type AuditSummary = { id: string; filename: string; source_sha256: string; created_at: string; result: Result };
type Message = { role: "user" | "assistant"; body: string; created_at: string };
type Audit = AuditSummary & { source_text: string; explanation: string | null; messages: Message[] };
type ModelInfo = { active: string[]; trained_in_project: string[]; scope: string; note: string };
type View = "overview" | "new" | "history" | "assistant" | "method";

const labels: Record<Result["triage"], string> = {
  review: "À examiner",
  model_signal_without_static_exposure: "Signal incertain",
  no_alert: "Aucune alerte",
  not_evaluable: "Non analysable",
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      credentials: "same-origin",
      cache: "no-store",
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new Error("API indisponible. Démarrez FastAPI sur le port 8000.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Erreur ${response.status}`);
  return data as T;
}

function Status({ triage }: { triage: Result["triage"] }) {
  return <span className={`status status-${triage}`}>{labels[triage]}</span>;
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
  const [selected, setSelected] = useState<Audit | null>(null);
  const [models, setModels] = useState<ModelInfo | null>(null);
  const [source, setSource] = useState("");
  const [filename, setFilename] = useState("code_colle.sol");
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    (async () => {
      try {
        const status = await api<{ has_users: boolean; llm_available: boolean; llm_model: string }>("/auth/status");
        setHasUsers(status.has_users);
        setLlmAvailable(status.llm_available);
        setLlmModel(status.llm_model);
        if (!status.has_users) setAuthMode("register");
        const me = await api<User>("/auth/me").catch(() => null);
        if (me) setUser(me);
      } catch (err) { setError((err as Error).message); }
      finally { setBooting(false); }
    })();
  }, []);

  useEffect(() => {
    if (!user) return;
    Promise.all([api<AuditSummary[]>("/audits"), api<ModelInfo>("/models")])
      .then(([items, info]) => { setAudits(items); setModels(info); })
      .catch((err) => setError(err.message));
  }, [user]);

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
    setUser(null); setSelected(null); setAudits([]); setView("overview"); setPassword(""); setAuthMode("login");
  }

  async function selectAudit(id: string, nextView: View = "history") {
    setError("");
    try { setSelected(await api<Audit>(`/audits/${id}`)); setView(nextView); }
    catch (err) { setError((err as Error).message); }
  }

  async function pickFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".sol")) { setError("Choisissez un fichier Solidity .sol."); return; }
    if (file.size > 1_000_000) { setError("Le code dépasse la limite de 1 Mo."); return; }
    setSource(await file.text()); setFilename(file.name); setError("");
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(""); setBusy(true);
    try {
      const audit = await api<Audit>("/audits", { method: "POST", body: JSON.stringify({ filename, source }) });
      setAudits(await api<AuditSummary[]>("/audits"));
      await selectAudit(audit.id);
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function removeAudit() {
    if (!selected || !window.confirm(`Supprimer l'analyse de ${selected.filename} ?`)) return;
    setBusy(true); setError("");
    try {
      await api(`/audits/${selected.id}`, { method: "DELETE" });
      setAudits(await api<AuditSummary[]>("/audits")); setSelected(null); setView("history");
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function explainResult() {
    if (!selected) return;
    setBusy(true); setError("");
    try { setSelected(await api<Audit>(`/audits/${selected.id}/explain`, { method: "POST" }).then(async () => api<Audit>(`/audits/${selected.id}`))); }
    catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  async function sendQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); if (!selected || !question.trim()) return;
    setBusy(true); setError("");
    try {
      await api(`/audits/${selected.id}/messages`, { method: "POST", body: JSON.stringify({ question }) });
      setQuestion(""); setSelected(await api<Audit>(`/audits/${selected.id}`));
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }

  function exportAudit() {
    if (!selected) return;
    const blob = new Blob([JSON.stringify(selected, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a"); link.href = url; link.download = `audit_${selected.id.slice(0, 8)}.json`;
    link.click(); URL.revokeObjectURL(url);
  }

  if (booting) return <main className="boot">Chargement de l’atelier d’audit…</main>;

  if (!user) return <main className="auth-shell">
    <section className="auth-story">
      <div className="brand-mark">SC<span>/</span>AUDIT</div>
      <div className="story-content"><p className="story-kicker">Atelier académique · Solidity</p>
        <h1>Examiner le code.<br />Comprendre le signal.</h1>
        <p>Un espace de travail local pour analyser la réentrance, conserver les résultats et vérifier chaque indice.</p>
        <div className="method-strip"><span>01 &nbsp; Contrat</span><span>02 &nbsp; Détection</span><span>03 &nbsp; Revue</span></div>
      </div>
      <p className="story-foot">SmartBERTv2 + analyse statique · CPU</p>
    </section>
    <section className="auth-panel"><div className="auth-card">
      <p className="section-id">Accès à l’atelier</p><h2>{authMode === "register" ? "Créer un compte" : "Se connecter"}</h2>
      <p className="muted">{hasUsers ? "Vos analyses restent liées à votre compte local." : "Premier démarrage : créez votre compte local."}</p>
      <form onSubmit={auth} className="stack">
        <label>Identifiant<input autoComplete="username" minLength={3} maxLength={32} value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
        <label>Mot de passe<input type="password" autoComplete={authMode === "register" ? "new-password" : "current-password"} minLength={authMode === "register" ? 12 : 1} value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>{busy ? "Patientez…" : authMode === "register" ? "Créer mon compte" : "Entrer dans l’atelier"}</button>
      </form>
      {hasUsers && <button className="text-button" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setError(""); }}>{authMode === "login" ? "Créer un autre compte" : "J’ai déjà un compte"}</button>}
      <p className="auth-note">Usage local. Les contrats et les comptes sont enregistrés sur cette machine.</p>
    </div></section>
  </main>;

  const reviewCount = audits.filter((audit) => audit.result.triage === "review").length;
  const uncertainCount = audits.filter((audit) => audit.result.triage === "model_signal_without_static_exposure").length;
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-mark">SC<span>/</span>AUDIT</div>
      <div className="workspace-name">Atelier de détection <small>Projet académique</small></div>
      <nav aria-label="Navigation principale">
        {([ ["overview", "Vue d’ensemble"], ["new", "Nouvelle analyse"], ["history", "Historique"], ["assistant", "Assistant"], ["method", "Méthode"] ] as [View, string][]).map(([id, title]) =>
          <button key={id} className={view === id ? "nav-item active" : "nav-item"} onClick={() => { setView(id); setError(""); }}>{title}</button>)}
      </nav>
      <div className="sidebar-bottom"><p>Connecté en local<br /><strong>{user.username}</strong></p><button className="quiet-light" onClick={logout}>Se déconnecter</button></div>
    </aside>
    <main className="main-area">
      <header className="topbar"><span>Audit intelligent des smart contracts</span><span className="topbar-mode">Réentrance · expérimental</span></header>
      {error && <div className="error banner" role="alert">{error}<button onClick={() => setError("")} aria-label="Fermer l’erreur">×</button></div>}
      {view === "overview" && <div className="content">
        <div className="page-heading"><div><p className="section-id">Tableau de bord</p><h1>Vos analyses</h1><p>Un point de départ pour revoir les contrats qui demandent votre attention.</p></div><button className="primary" onClick={() => setView("new")}>Analyser un contrat</button></div>
        <div className="stats"><div><strong>{audits.length}</strong><span>Analyses conservées</span></div><div><strong>{reviewCount}</strong><span>À examiner</span></div><div><strong>{uncertainCount}</strong><span>Signaux incertains</span></div></div>
        <div className="section-heading"><h2>Analyses récentes</h2><button className="text-button" onClick={() => setView("history")}>Voir l’historique</button></div>
        {audits.length ? <div className="audit-list">{audits.slice(0, 6).map((audit) => <button key={audit.id} className="audit-row" onClick={() => selectAudit(audit.id)}><span className="file-icon">.sol</span><span className="audit-name"><strong>{audit.filename}</strong><small>{audit.created_at} · {audit.result.named_functions ?? 0} fonctions</small></span><Status triage={audit.result.triage} /><span aria-hidden="true">›</span></button>)}</div> : <div className="empty"><h3>Aucune analyse pour l’instant</h3><p>Déposez un fichier Solidity pour obtenir un premier résultat de triage.</p><button className="secondary" onClick={() => setView("new")}>Commencer une analyse</button></div>}
      </div>}
      {view === "new" && <div className="content"><div className="page-heading"><div><p className="section-id">Nouvelle analyse</p><h1>Examiner un contrat</h1><p>Le code est analysé sur cette machine et enregistré dans votre historique.</p></div></div>
        <form onSubmit={analyze} className="workbench"><div className="workbench-head"><strong>Source Solidity</strong><label className="upload">Choisir un fichier .sol<input type="file" accept=".sol" onChange={pickFile} /></label></div><div className="filename-line"><label>Nom du fichier<input value={filename} onChange={(e) => setFilename(e.target.value)} maxLength={120} /></label><span>Limite : 1 Mo</span></div><textarea className="code-editor" aria-label="Code Solidity" spellCheck={false} placeholder={"// Collez ici un contrat Solidity\npragma solidity ^0.8.0;"} value={source} onChange={(e) => setSource(e.target.value)} required /><div className="workbench-foot"><p>SmartBERTv2 et le filtre statique recherchent des signaux de réentrance. Une alerte demande une revue humaine.</p><button className="primary" disabled={busy || !source.trim()}>{busy ? "Analyse en cours…" : "Analyser et enregistrer"}</button></div></form>
      </div>}
      {view === "history" && <div className="content"><div className="page-heading"><div><p className="section-id">Historique</p><h1>Analyses conservées</h1><p>Ouvrez un résultat pour examiner ses indices et son code source.</p></div></div>
        <div className="history-grid"><div className="history-list">{audits.length ? audits.map((audit) => <button key={audit.id} className={selected?.id === audit.id ? "history-item chosen" : "history-item"} onClick={() => selectAudit(audit.id)}><strong>{audit.filename}</strong><small>{audit.created_at}</small><Status triage={audit.result.triage} /></button>) : <div className="empty"><p>Aucune analyse enregistrée.</p><button className="secondary" onClick={() => setView("new")}>Analyser un contrat</button></div>}</div><div className="detail-panel">{selected ? <>
          <div className="detail-title"><div><h2>{selected.filename}</h2><p>SHA-256 {selected.source_sha256.slice(0, 16)}…</p></div><Status triage={selected.result.triage} /></div>
          <div className="result-grid"><div><span>Fonctions examinées</span><strong>{selected.result.named_functions ?? 0}</strong></div><div><span>Signal SmartBERT</span><strong>{selected.result.smartbert?.decision ? "Oui" : "Non"}</strong></div><div><span>Score de classe réentrance</span><strong>{selected.result.smartbert?.score_reentrancy !== undefined ? `${(selected.result.smartbert.score_reentrancy * 100).toFixed(1)} %` : "—"}</strong></div><div><span>Interaction externe</span><strong>{selected.result.static?.external_interaction_found ? "Oui" : "Non"}</strong></div></div>
          {selected.result.triage === "no_alert" && <p className="triage-note">Le modèle n’a pas signalé de réentrance dans les fonctions analysées. Le filtre statique {selected.result.static?.external_interaction_found ? "a repéré une interaction externe" : "n’a pas repéré d’interaction externe"}. Fonction la plus proche du signal : {selected.result.smartbert?.highest_scoring_function || "indisponible"}. Le score est un score de classe, pas une probabilité de sûreté.</p>}
          <p className="limitation">Un signal demande une revue humaine. L’absence d’alerte ne prouve pas qu’un contrat est sûr.</p>
          {selected.result.reason && <p>{selected.result.reason}</p>}
          {selected.result.static?.exposed_functions?.length ? <section className="detail-section"><h3>Fonctions exposées</h3><ul>{selected.result.static.exposed_functions.map((fn, i) => <li key={i}>{fn.contract}.{fn.function} <span>ligne {fn.line}</span></li>)}</ul></section> : null}
          <details className="detail-section"><summary>Indices techniques complets</summary><pre>{JSON.stringify(selected.result, null, 2)}</pre></details>
          <details className="detail-section"><summary>Code source enregistré</summary><pre>{selected.source_text}</pre></details>
          <section className="detail-section"><h3>Explication NVIDIA</h3>{selected.explanation ? <p className="explanation">{selected.explanation}</p> : <p className="muted">Aucune explication générée.</p>}{llmAvailable && <button className="secondary" disabled={busy} onClick={explainResult}>{busy ? "Patientez…" : "Expliquer avec NVIDIA"}</button>}{!llmAvailable && <p className="muted">Configurez NVIDIA_API_KEY pour activer l’explication.</p>}<p className="muted">L’action envoie le résultat et des extraits du contrat à NVIDIA. Elle ne change pas la décision du détecteur.</p></section>
          <div className="detail-actions"><button className="secondary" onClick={exportAudit}>Exporter JSON</button><button className="danger" disabled={busy} onClick={removeAudit}>Supprimer</button></div>
        </> : <div className="empty"><p>Sélectionnez une analyse dans la liste.</p></div>}</div></div>
      </div>}
      {view === "assistant" && <div className="content"><div className="page-heading"><div><p className="section-id">Assistant NVIDIA</p><h1>Questionner un résultat</h1><p>Le chat explique une analyse enregistrée avec {llmModel || "un modèle NVIDIA"}. Il ne modifie pas la détection.</p></div></div>
        {audits.length ? <div className="chat-panel"><label>Analyse concernée<select value={selected?.id ?? ""} onChange={(e) => selectAudit(e.target.value, "assistant")}><option value="" disabled>Choisir un contrat</option>{audits.map((audit) => <option key={audit.id} value={audit.id}>{audit.filename} · {labels[audit.result.triage]}</option>)}</select></label>
          {selected ? <><div className="chat-context"><Status triage={selected.result.triage} /><span>{selected.filename}</span></div><div className="messages">{selected.messages?.length ? selected.messages.map((message, i) => <div key={i} className={`message ${message.role}`}><span>{message.role === "assistant" ? "Assistant NVIDIA" : "Vous"}</span><p>{message.body}</p></div>) : <div className="empty"><p>Posez une question sur les indices et les limites de cette analyse.</p></div>}</div><form onSubmit={sendQuestion} className="chat-input"><input aria-label="Votre question" placeholder="Que signifie ce signal ?" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={2000} disabled={!llmAvailable || busy} /><button className="primary" disabled={!llmAvailable || busy || !question.trim()}>Envoyer</button></form>{!llmAvailable && <p className="muted">Le chat nécessite NVIDIA_API_KEY dans le fichier .env local.</p>}{llmAvailable && <p className="muted">Votre question, les résultats et des extraits du contrat sont envoyés à NVIDIA.</p>}</> : <div className="empty"><p>Choisissez un contrat pour ouvrir la conversation.</p></div>}</div> : <div className="empty"><p>Enregistrez d’abord une analyse pour utiliser l’assistant.</p><button className="secondary" onClick={() => setView("new")}>Analyser un contrat</button></div>}
      </div>}
      {view === "method" && <div className="content method-page"><p className="section-id">Protocole</p><h1>Ce que mesure la plateforme</h1><p className="lead">Cette démonstration cherche des signaux de réentrance dans le code Solidity. Le résultat est un triage expérimental.</p><div className="method-columns"><section><h2>Détection active</h2><ol>{models?.active.map((name) => <li key={name}>{name}</li>)}</ol><p>Le signal du modèle doit coïncider avec une interaction externe détectée par l’analyse statique pour classer un contrat « À examiner ».</p></section><section><h2>Modèles entraînés dans le projet</h2><p>{models?.trained_in_project.join(" · ")}</p><p>{models?.note}</p></section></div><div className="method-warning"><h3>Interprétation</h3><p>Les résultats externes restent limités. Le LLM peut expliquer des indices, mais ne constitue ni une preuve d’exploitation ni un second détecteur.</p></div></div>}
    </main>
  </div>;
}
