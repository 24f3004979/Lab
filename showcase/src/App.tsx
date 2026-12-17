import { useEffect, useMemo, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Link, NavLink, Route, Routes, useParams } from 'react-router-dom'
import {
  ArrowLeft, ArrowRight, Braces, ChevronRight, FlaskConical,
  Layers3, Menu, Microscope, Moon, Search, Sun, X
} from 'lucide-react'
import projects from './content/projects.json'
import experiments from './content/experiments.json'
import models from './content/models.json'
import notes from './content/notes.json'
import updates from './content/updates.json'
import './App.css'

const repoUrl = 'https://github.com/24f3004979/Lab'

function sourceUrl(path: string) {
  return `${repoUrl}/blob/main/${encodeURI(path)}`
}

function Layout({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    localStorage.getItem('lab-theme') === 'light' ? 'light' : 'dark'
  )
  const nav = [
    ['Overview', '/'], ['Projects', '/projects'], ['Experiments', '/experiments'],
    ['Models', '/models'], ['Notes', '/notes'], ['Updates', '/updates'],
  ]
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('lab-theme', theme)
  }, [theme])
  return (
    <div className="shell">
      <header className="topbar">
        <Link className="brand" to="/" aria-label="LAB home" onClick={() => setOpen(false)}>
          <span className="brand-mark"><FlaskConical size={15} /></span>
          <span>LAB</span>
        </Link>
        <nav className={open ? 'nav open' : 'nav'} aria-label="Primary navigation">
          {nav.map(([label, path]) => (
            <NavLink key={path} to={path} end={path === '/'} onClick={() => setOpen(false)}>{label}</NavLink>
          ))}
          <NavLink to="/about" onClick={() => setOpen(false)}>About</NavLink>
        </nav>
        <div className="header-actions">
          <button
            className="theme-toggle"
            onClick={() => setTheme(current => current === 'light' ? 'dark' : 'light')}
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            aria-pressed={theme === 'dark'}
            title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
          >
            {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
          </button>
          <button className="menu-button" onClick={() => setOpen(!open)} aria-label="Toggle navigation">
            {open ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </header>
      {children}
      <footer>
        <div className="footer-brand">
          <span className="brand-mark"><FlaskConical size={15} /></span>
          <div><strong>LAB</strong><p>Independent computational research</p></div>
        </div>
        <nav aria-label="Footer navigation">
          <Link to="/projects">Projects</Link>
          <Link to="/experiments">Experiments</Link>
          <Link to="/models">Models</Link>
          <Link to="/about">About</Link>
        </nav>
        <a href={repoUrl} target="_blank" rel="noreferrer">Repository ↗</a>
      </footer>
    </div>
  )
}

function Status({ value }: { value: string }) {
  return <span className={`status status-${value.toLowerCase().replace(' ', '-')}`}><i />{value}</span>
}

function SectionHeading({ eyebrow, title, action }: { eyebrow: string; title: string; action?: React.ReactNode }) {
  return (
    <div className="section-heading">
      <div><p className="eyebrow">{eyebrow}</p><h2>{title}</h2></div>
      {action}
    </div>
  )
}

function Overview() {
  const featured = projects.filter(p => p.featured)
  return (
    <main>
      <section className="hero">
        <div className="hero-copy">
          <div className="status-line"><span className="live-dot" /> Independent computational laboratory</div>
          <h1>Where should<br />we <span>start?</span></h1>
          <p>Explore research, experiments, and models built by learning through implementation.</p>
          <div className="hero-actions">
            <Link className="button primary" to="/projects">Explore projects <ArrowRight size={16} /></Link>
            <Link className="button secondary" to="/experiments">View experiments</Link>
          </div>
          <div className="hero-paths" aria-label="Browse the laboratory">
            <Link to="/projects"><span>01 / Discover</span><strong>Projects</strong><ArrowRight size={16} /></Link>
            <Link to="/models"><span>02 / Explore</span><strong>Models</strong><ArrowRight size={16} /></Link>
            <Link to="/experiments"><span>03 / Follow</span><strong>Experiments</strong><ArrowRight size={16} /></Link>
          </div>
        </div>
        <div className="hero-coordinate" aria-hidden="true"><span>LAB / 01</span><i /></div>
      </section>

      <section className="snapshot">
        <div><p>Documented experiments</p><strong>{experiments.length}</strong></div>
        <div><p>Model artifacts</p><strong>{models.length}</strong></div>
        <div><p>Research areas</p><strong>6</strong></div>
        <div><p>Latest recorded activity</p><strong>Dec 13</strong></div>
      </section>

      <section className="section">
        <SectionHeading eyebrow="01 / Selected work" title="Featured research" action={<Link className="text-link" to="/projects">View all projects <ArrowRight size={14} /></Link>} />
        <div className="feature-grid">
          {featured.map((project, i) => (
            <Link className={`feature-card feature-${i}`} key={project.id} to={`/projects/${project.id}`}>
              <div className="card-meta"><span>{project.category}</span><Status value={project.status} /></div>
              <div className="card-body">
                <h3>{project.title}</h3>
                <p>{project.description}</p>
                <div className="tag-row">{project.tags.slice(0,3).map(tag => <span key={tag}>{tag}</span>)}</div>
              </div>
              <div className="card-arrow"><ArrowRight size={18} /></div>
            </Link>
          ))}
        </div>
      </section>

      <section className="section split-section">
        <div className="activity">
          <SectionHeading eyebrow="02 / Record" title="Latest laboratory activity" />
          <div className="activity-list">
            {updates.slice(0,4).map(update => (
              <div className="activity-row" key={update.title}>
                <time>{update.date}</time>
                <span className="activity-category">{update.category}</span>
                <div><strong>{update.title}</strong><p>{update.description}</p></div>
                <ChevronRight size={16} />
              </div>
            ))}
          </div>
        </div>
        <div className="research-directions">
          <SectionHeading eyebrow="03 / Focus" title="Research areas" />
          {[
            ['Computer vision','Spatial learning and image representations'],
            ['Sequence models','Temporal and language-based structures'],
            ['Scientific foundations','Numerics, gradients, and preprocessing'],
            ['Generative systems','Adversarial and latent-space experiments'],
          ].map(([title, desc], i) => (
            <Link className="direction" to="/experiments" key={title}>
              <span>0{i+1}</span><div><strong>{title}</strong><p>{desc}</p></div><ArrowRight size={15} />
            </Link>
          ))}
        </div>
      </section>
    </main>
  )
}

function SearchInput({ value, onChange, placeholder }: { value: string; onChange: (v:string)=>void; placeholder:string }) {
  return <label className="search-box"><Search size={16} /><input value={value} onChange={e=>onChange(e.target.value)} placeholder={placeholder} /></label>
}

function ProjectExplorer() {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('All')
  const [status, setStatus] = useState('All')
  const categories = ['All', ...Array.from(new Set(projects.map(p=>p.category)))]
  const statuses = ['All', ...Array.from(new Set(projects.map(p=>p.status)))]
  const filtered = useMemo(() => projects.filter(p =>
    (category === 'All' || p.category === category) &&
    (status === 'All' || p.status === status) &&
    (`${p.title} ${p.description} ${p.tags.join(' ')}`).toLowerCase().includes(query.toLowerCase())
  ), [query, category, status])
  return (
    <main className="page">
      <PageHeader eyebrow="Catalogue" title="Projects" description="A searchable index of implementation-led work in the laboratory." />
      <div className="catalog-toolbar">
        <SearchInput value={query} onChange={setQuery} placeholder="Search projects..." />
        <label>Category<select value={category} onChange={e=>setCategory(e.target.value)}>{categories.map(v=><option key={v}>{v}</option>)}</select></label>
        <label>Status<select value={status} onChange={e=>setStatus(e.target.value)}>{statuses.map(v=><option key={v}>{v}</option>)}</select></label>
      </div>
      <div className="result-count">{filtered.length} of {projects.length} projects</div>
      <div className="catalog-grid">
        {filtered.map(project => (
          <Link className="catalog-card" key={project.id} to={`/projects/${project.id}`}>
            <div className="card-meta"><span>{project.category}</span><Status value={project.status} /></div>
            <h3>{project.title}</h3><p>{project.description}</p>
            <div className="tag-row">{project.tags.map(tag=><span key={tag}>{tag}</span>)}</div>
            <div className="catalog-card-foot"><span>{project.source_path.split('/').pop()}</span><ArrowRight size={16} /></div>
          </Link>
        ))}
      </div>
      {filtered.length===0 && <EmptyState />}
    </main>
  )
}

function PageHeader({ eyebrow, title, description }: { eyebrow:string; title:string; description:string }) {
  return <header className="page-header"><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{description}</p></header>
}

function EmptyState() {
  return <div className="empty-state"><Search size={22} /><strong>No matching records</strong><p>Adjust the search or filters to broaden the catalogue.</p></div>
}

function ProjectDetail() {
  const { id } = useParams()
  const project = projects.find(p=>p.id===id)
  if (!project) return <NotFound />
  const experimentIds = new Set<string>(project.related_experiments)
  const modelIds = new Set<string>(project.related_models)
  const relatedExperiments = experiments.filter(e=>experimentIds.has(e.id))
  const relatedModels = models.filter(m=>modelIds.has(m.id))
  return (
    <main className="detail-page">
      <Link className="back-link" to="/projects"><ArrowLeft size={15} /> All projects</Link>
      <header className="detail-header">
        <div><p className="eyebrow">{project.category}</p><h1>{project.title}</h1><p>{project.description}</p></div>
        <Status value={project.status} />
      </header>
      <InferenceShowdown projectId={project.id} />
      <div className="project-detail-grid">
        <article className="project-notes">
          <DetailSection title="Objective" text={relatedExperiments[0]?.objective ?? project.description} />
          <DetailSection title="Approach" text={relatedExperiments[0]?.methodology ?? 'See the linked notebook for the implementation details.'} />
          <DetailSection title="What is recorded" text={relatedExperiments[0]?.observations ?? 'The repository does not include a separately documented result for this project.'} />
        </article>
        <aside className="detail-aside">
          <h3>Record</h3>
          <dl><dt>Category</dt><dd>{project.category}</dd><dt>Status</dt><dd>{project.status}</dd><dt>Updated</dt><dd>{project.updated_at}</dd></dl>
          <div className="tag-row">{project.tags.map(tag=><span key={tag}>{tag}</span>)}</div>
          <a className="button secondary full" href={sourceUrl(project.source_path)} target="_blank" rel="noreferrer"><Braces size={15} /> Open source</a>
          {relatedModels.length>0 && <><h3>Related models</h3>{relatedModels.map(m=><Link className="aside-link" key={m.id} to={`/models/${m.id}`}>{m.name}<ChevronRight size={14} /></Link>)}</>}
          {relatedExperiments.length>0 && <><h3>Related experiments</h3>{relatedExperiments.map(e=><Link className="aside-link" key={e.id} to={`/experiments/${e.id}`}>{e.title}<ChevronRight size={14} /></Link>)}</>}
        </aside>
      </div>
    </main>
  )
}

type InferenceRecord = {
  project_id: string
  title: string
  available: boolean
  input_kind: 'image' | 'customer' | 'text' | 'seed' | null
  model: string | null
  reason: string
}

type InferenceResult = {
  prediction?: string
  confidence?: number
  score?: number
  churn_probability?: number
  positive_probability?: number
  known_tokens?: number
  input_words?: number
  seed?: number
  width?: number
  height?: number
  image_png_base64?: string
  generator?: string
  discriminator?: string
  discriminator_score?: number
  scores?: { label: string; score: number }[]
}

type CustomerProfile = {
  gender: string
  SeniorCitizen: number
  Partner: string
  Dependents: string
  tenure: number
  PhoneService: string
  MultipleLines: string
  InternetService: string
  OnlineSecurity: string
  OnlineBackup: string
  DeviceProtection: string
  TechSupport: string
  StreamingTV: string
  StreamingMovies: string
  Contract: string
  PaperlessBilling: string
  PaymentMethod: string
  MonthlyCharges: number
  TotalCharges: number
}

const sampleCustomer: CustomerProfile = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'Yes',
  Dependents: 'No',
  tenure: 1,
  PhoneService: 'No',
  MultipleLines: 'No phone service',
  InternetService: 'DSL',
  OnlineSecurity: 'No',
  OnlineBackup: 'Yes',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'No',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 29.85,
  TotalCharges: 29.85,
}

const customerOptions: { key: keyof CustomerProfile; label: string; options: string[] }[] = [
  { key: 'gender', label: 'Gender', options: ['Female', 'Male'] },
  { key: 'SeniorCitizen', label: 'Senior citizen', options: ['0', '1'] },
  { key: 'Partner', label: 'Partner', options: ['No', 'Yes'] },
  { key: 'Dependents', label: 'Dependents', options: ['No', 'Yes'] },
  { key: 'PhoneService', label: 'Phone service', options: ['No', 'Yes'] },
  { key: 'MultipleLines', label: 'Multiple lines', options: ['No', 'Yes', 'No phone service'] },
  { key: 'InternetService', label: 'Internet service', options: ['DSL', 'Fiber optic', 'No'] },
  { key: 'OnlineSecurity', label: 'Online security', options: ['No', 'Yes', 'No internet service'] },
  { key: 'OnlineBackup', label: 'Online backup', options: ['No', 'Yes', 'No internet service'] },
  { key: 'DeviceProtection', label: 'Device protection', options: ['No', 'Yes', 'No internet service'] },
  { key: 'TechSupport', label: 'Tech support', options: ['No', 'Yes', 'No internet service'] },
  { key: 'StreamingTV', label: 'Streaming TV', options: ['No', 'Yes', 'No internet service'] },
  { key: 'StreamingMovies', label: 'Streaming movies', options: ['No', 'Yes', 'No internet service'] },
  { key: 'Contract', label: 'Contract', options: ['Month-to-month', 'One year', 'Two year'] },
  { key: 'PaperlessBilling', label: 'Paperless billing', options: ['No', 'Yes'] },
  { key: 'PaymentMethod', label: 'Payment method', options: ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check'] },
]

function InferenceShowdown({ projectId }: { projectId: string }) {
  const [record, setRecord] = useState<InferenceRecord | null>(null)
  const [loading, setLoading] = useState(true)
  const [connectionError, setConnectionError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    let active = true
    setLoading(true)
    setRecord(null)
    setConnectionError('')
    fetch('/api/inference/catalog', { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error('Inference catalog request failed.')
        const catalog = await response.json() as { projects: InferenceRecord[] }
        if (active) setRecord(catalog.projects.find(item => item.project_id === projectId) ?? null)
      })
      .catch(error => {
        if (active && error instanceof Error) setConnectionError(error.message)
      })
      .finally(() => { if (active) setLoading(false) })
    return () => {
      active = false
      controller.abort()
    }
  }, [projectId])

  return (
    <section className="inference-panel">
      <div className="inference-panel-heading">
        <div><p className="eyebrow">Local model adapter</p><h2>Inference showcase</h2></div>
        {record?.available && <span className="inference-ready"><i /> Adapter ready</span>}
      </div>
      {loading && <p className="inference-message">Checking local inference service…</p>}
      {!loading && connectionError && <div className="inference-message"><strong>Inference service is not connected.</strong><p>Start the local API and reload this project: <code>cd showcase && ../experiment/.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000</code></p></div>}
      {!loading && !connectionError && !record && <p className="inference-message">No inference registry entry exists for this project.</p>}
      {!loading && record && <>
        <div className="inference-model-info"><strong>{record.model ?? 'No saved inference model'}</strong><p>{record.reason}</p></div>
        {record.available && <InferenceForm record={record} />}
      </>}
    </section>
  )
}

function InferenceForm({ record }: { record: InferenceRecord }) {
  const [result, setResult] = useState<InferenceResult | null>(null)
  const [error, setError] = useState('')
  const [running, setRunning] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [review, setReview] = useState('')
  const [customer, setCustomer] = useState<CustomerProfile>(sampleCustomer)
  const [seed, setSeed] = useState('17')
  const [generatorType, setGeneratorType] = useState<'cnn' | 'mlp'>('cnn')
  const [discriminatorType, setDiscriminatorType] = useState<'none' | 'cnn' | 'mlp'>('none')
  const updateCustomer = <K extends keyof CustomerProfile>(key: K, value: CustomerProfile[K]) => {
    setCustomer(current => ({ ...current, [key]: value }))
  }

  async function request(endpoint: string, body: FormData | string, contentType?: string) {
    setError('')
    setResult(null)
    setRunning(true)
    try {
      const response = await fetch(`/api/inference/${endpoint}`, {
        method: 'POST',
        headers: contentType ? { 'Content-Type': contentType } : undefined,
        body,
      })
      const payload = await response.json() as InferenceResult & { detail?: string }
      if (!response.ok) throw new Error(payload.detail ?? `Inference failed (${response.status}).`)
      setResult(payload)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Inference request failed.')
    } finally {
      setRunning(false)
    }
  }

  const fileForm = (event: FormEvent<HTMLFormElement>, endpoint: string) => {
    event.preventDefault()
    if (!file) {
      setError('Choose an image before running inference.')
      return
    }
    const body = new FormData()
    body.append('file', file)
    void request(endpoint, body)
  }

  return <div className="inference-form-wrap">
    {record.input_kind === 'image' && <form className="inference-form" onSubmit={event => fileForm(event, record.project_id)}>
      <label className="inference-input-label">Input image<input type="file" accept="image/png,image/jpeg,image/webp" onChange={event => setFile(event.target.files?.[0] ?? null)} /></label>
      <p className="inference-hint">JPEG, PNG, or WebP · maximum 8 MiB · 16 megapixels.</p>
      <button className="button primary" disabled={running}>{running ? 'Running…' : 'Run inference'} <ArrowRight size={15}/></button>
    </form>}
    {record.input_kind === 'text' && <form className="inference-form" onSubmit={event => { event.preventDefault(); void request(record.project_id, JSON.stringify({ text: review }), 'application/json') }}>
      <label className="inference-input-label">Review text<textarea required maxLength={4000} value={review} onChange={event => setReview(event.target.value)} placeholder="Enter a short review…" /></label>
      <div className="inference-form-foot"><span>{review.length}/4000 characters</span><button className="button primary" disabled={running || !review.trim()}>{running ? 'Running…' : 'Classify sentiment'} <ArrowRight size={15}/></button></div>
    </form>}
    {record.input_kind === 'customer' && <form className="inference-form customer-form" onSubmit={event => { event.preventDefault(); void request(record.project_id, JSON.stringify(customer), 'application/json') }}>
      <p className="inference-hint">A sample customer profile is preloaded. Change any fields or run it as shown. The API rebuilds the exact feature preprocessing from the notebook and its local training CSV.</p>
      <div className="customer-grid">
        {customerOptions.map(field => <label key={field.key}>{field.label}<select value={String(customer[field.key])} onChange={event => field.key === 'SeniorCitizen' ? updateCustomer('SeniorCitizen', Number(event.target.value)) : updateCustomer(field.key, event.target.value)}>{field.options.map(option => <option key={option}>{option}</option>)}</select></label>)}
        <label>Tenure (months)<input type="number" min="0" max="100" value={customer.tenure} onChange={event => updateCustomer('tenure', Number(event.target.value))} required /></label>
        <label>Monthly charges<input type="number" min="0" step="0.01" value={customer.MonthlyCharges} onChange={event => updateCustomer('MonthlyCharges', Number(event.target.value))} required /></label>
        <label>Total charges<input type="number" min="0" step="0.01" value={customer.TotalCharges} onChange={event => updateCustomer('TotalCharges', Number(event.target.value))} required /></label>
      </div>
      <button className="button primary" disabled={running}>{running ? 'Scoring…' : 'Predict churn'} <ArrowRight size={15}/></button>
    </form>}
    {record.input_kind === 'seed' && <form className="inference-form seed-form" onSubmit={event => { event.preventDefault(); void request(record.project_id, JSON.stringify({ seed: Number(seed), generator: generatorType, discriminator: discriminatorType === 'none' ? null : discriminatorType }), 'application/json') }}>
      <div className="seed-options">
        <label>Generator<select value={generatorType} onChange={event => setGeneratorType(event.target.value as 'cnn' | 'mlp')}><option value="cnn">CNN generator</option><option value="mlp">MLP generator</option></select></label>
        <label>Compare with<select value={discriminatorType} onChange={event => setDiscriminatorType(event.target.value as 'none' | 'cnn' | 'mlp')}><option value="none">No discriminator</option><option value="cnn">CNN discriminator</option><option value="mlp">MLP discriminator</option></select></label>
        <label>Seed<input type="number" min="0" max="2147483647" value={seed} onChange={event => setSeed(event.target.value)} required /></label>
      </div>
      <button className="button primary" disabled={running}>{running ? 'Generating…' : 'Generate sample'} <ArrowRight size={15}/></button>
    </form>}
    {error && <p className="inference-error" role="alert">{error}</p>}
    {result && <div className="inference-result" aria-live="polite">
      <div className="inference-result-text"><span>Model output</span><strong>{result.prediction ?? `Generated with seed ${result.seed}`}</strong>
        {typeof result.confidence === 'number' && <small>Model confidence {(result.confidence * 100).toFixed(1)}%</small>}
        {typeof result.churn_probability === 'number' && <small>Churn probability {(result.churn_probability * 100).toFixed(1)}%</small>}
        {typeof result.score === 'number' && <small>Ranking score {(result.score * 100).toFixed(1)}% · not calibrated</small>}
        {typeof result.positive_probability === 'number' && <small>Positive probability {(result.positive_probability * 100).toFixed(1)}%</small>}
        {typeof result.discriminator_score === 'number' && <small>{result.discriminator?.toUpperCase()} discriminator output {(result.discriminator_score * 100).toFixed(1)}% · not a quality metric</small>}
        {typeof result.known_tokens === 'number' && <small>Known tokens {result.known_tokens} / {result.input_words} words</small>}
      </div>
      {result.image_png_base64 && <img className="generated-image" src={`data:image/png;base64,${result.image_png_base64}`} alt={`Generated image using seed ${result.seed}`} />}
      {result.scores && <div className="inference-scores">{result.scores.map(score=><div key={score.label}><span>{score.label}</span><meter min="0" max="1" value={score.score}/><b>{(score.score * 100).toFixed(1)}%</b></div>)}</div>}
    </div>}
  </div>
}

function DetailSection({ title, text }: { title: string; text: string }) {
  return <section className="detail-section"><p className="eyebrow">{title}</p><p>{text}</p></section>
}

function ExperimentExplorer() {
  const [query,setQuery]=useState('')
  const [category,setCategory]=useState('All')
  const [status,setStatus]=useState('All')
  const categories=['All',...Array.from(new Set(experiments.map(e=>e.category)))]
  const statuses=['All',...Array.from(new Set(experiments.map(e=>e.status)))]
  const filtered=experiments.filter(e=>(category==='All'||e.category===category)&&(status==='All'||e.status===status)&&`${e.title} ${e.objective} ${e.tags.join(' ')}`.toLowerCase().includes(query.toLowerCase()))
  return (
    <main className="page">
      <PageHeader eyebrow="Observation log" title="Experiments" description="A record of questions, implementation approaches, and exploratory work." />
      <div className="catalog-toolbar">
        <SearchInput value={query} onChange={setQuery} placeholder="Search experiments..." />
        <label>Research area<select value={category} onChange={e=>setCategory(e.target.value)}>{categories.map(v=><option key={v}>{v}</option>)}</select></label>
        <label>Status<select value={status} onChange={e=>setStatus(e.target.value)}>{statuses.map(v=><option key={v}>{v}</option>)}</select></label>
      </div>
      <div className="result-count">{filtered.length} of {experiments.length} experiments</div>
      <div className="experiment-list">
        {filtered.map((experiment,i)=><Link className="experiment-row" to={`/experiments/${experiment.id}`} key={experiment.id}>
          <span className="experiment-number">{String(i+1).padStart(2,'0')}</span>
          <div className="experiment-main"><div className="card-meta"><span>{experiment.category}</span><Status value={experiment.status} /></div><h3>{experiment.title}</h3><p>{experiment.objective}</p></div>
          <div className="tag-row">{experiment.tags.slice(0,3).map(tag=><span key={tag}>{tag}</span>)}</div>
          <ArrowRight size={17} />
        </Link>)}
      </div>
      {filtered.length===0&&<EmptyState />}
    </main>
  )
}

function ExperimentDetail() {
  const {id}=useParams()
  const experiment=experiments.find(e=>e.id===id)
  if(!experiment)return <NotFound/>
  const steps=[
    ['1','Question',experiment.question],
    ['2','Method',experiment.methodology],
    ['3','Implementation',`Read-only source: ${experiment.source_path}`],
    ['4','Observation',experiment.observations],
  ]
  return (
    <main className="detail-page">
      <Link className="back-link" to="/experiments"><ArrowLeft size={15}/> All experiments</Link>
      <header className="detail-header"><div><p className="eyebrow">{experiment.category}</p><h1>{experiment.title}</h1><p>{experiment.objective}</p></div><Status value={experiment.status}/></header>
      <div className="walkthrough">
        {steps.map(([num,label,text])=><section key={num} className="walkthrough-step"><span>{num}</span><div><p className="eyebrow">{label}</p><h2>{label==='Question'?experiment.question:label==='Method'?'Approach':label==='Implementation'?'Implementation details':'What was observed?'}</h2><p>{text}</p></div></section>)}
      </div>
      <div className="detail-actions"><a className="button primary" href={sourceUrl(experiment.source_path)} target="_blank" rel="noreferrer"><Braces size={15}/> Open notebook source</a>{experiment.related_project&&<Link className="button secondary" to={`/projects/${experiment.related_project}`}>Related project <ArrowRight size={15}/></Link>}</div>
    </main>
  )
}

function ModelGallery() {
  const [query,setQuery]=useState('')
  const [category,setCategory]=useState('All')
  const categories=['All',...Array.from(new Set(models.map(m=>m.category)))]
  const filtered=models.filter(m=>(category==='All'||m.category===category)&&`${m.name} ${m.description} ${m.model_type}`.toLowerCase().includes(query.toLowerCase()))
  return (
    <main className="page">
      <PageHeader eyebrow="Reusable artifacts" title="Models" description="A read-only gallery of implementations and serialized artifacts." />
      <div className="catalog-toolbar"><SearchInput value={query} onChange={setQuery} placeholder="Search models..." /><label>Category<select value={category} onChange={e=>setCategory(e.target.value)}>{categories.map(v=><option key={v}>{v}</option>)}</select></label></div>
      <div className="result-count">{filtered.length} of {models.length} model records</div>
      <div className="catalog-grid model-grid">{filtered.map(model=><Link className="catalog-card model-card" to={`/models/${model.id}`} key={model.id}><div className="model-icon"><Layers3 size={20}/></div><div className="card-meta"><span>{model.category}</span><Status value={model.status}/></div><h3>{model.name}</h3><p>{model.description}</p><div className="tag-row">{model.dependencies.slice(0,3).map(tag=><span key={tag}>{tag}</span>)}</div><div className="catalog-card-foot"><span>{model.model_type}</span><ArrowRight size={16}/></div></Link>)}</div>
    </main>
  )
}

function ModelDetail() {
  const {id}=useParams()
  const model=models.find(m=>m.id===id)
  if(!model)return <NotFound/>
  return (
    <main className="detail-page">
      <Link className="back-link" to="/models"><ArrowLeft size={15}/> All models</Link>
      <header className="detail-header"><div><p className="eyebrow">{model.category}</p><h1>{model.name}</h1><p>{model.description}</p></div><Status value={model.status}/></header>
      <div className="model-detail-grid">
        <section><h2>Interface</h2><dl className="interface-list"><dt>Input</dt><dd>{model.input_schema}</dd><dt>Output</dt><dd>{model.output_schema}</dd><dt>Execution</dt><dd>{model.execution_supported ? 'Local project inference demo' : 'Read-only artifact record'}</dd></dl></section>
        <section><h2>Implementation</h2><dl className="interface-list"><dt>Source</dt><dd>{model.implementation_path}</dd><dt>Artifact</dt><dd>{model.model_artifact}</dd><dt>Type</dt><dd>{model.model_type}</dd></dl></section>
      </div>
      <div className="detail-actions"><a className="button secondary" href={sourceUrl(model.implementation_path)} target="_blank" rel="noreferrer"><Braces size={15}/> View implementation</a><a className="button secondary" href={sourceUrl(model.model_artifact)} target="_blank" rel="noreferrer">View artifact location</a></div>
      {experiments.find(experiment => model.related_experiments.includes(experiment.id))?.related_project && <Link className="button primary" to={`/projects/${experiments.find(experiment => model.related_experiments.includes(experiment.id))?.related_project}`}>Open project demo <ArrowRight size={15}/></Link>}
    </main>
  )
}

function NotesPage() {
  const [query,setQuery]=useState('')
  const [category,setCategory]=useState('All')
  const categories=['All',...Array.from(new Set(notes.map(n=>n.category)))]
  const filtered=notes.filter(n=>(category==='All'||n.category===category)&&`${n.title} ${n.excerpt} ${n.tags.join(' ')}`.toLowerCase().includes(query.toLowerCase()))
  return (
    <main className="page"><PageHeader eyebrow="Knowledge space" title="Research Notes" description="Technical observations, mathematical explanations, and implementation insights."/>
      <div className="catalog-toolbar"><SearchInput value={query} onChange={setQuery} placeholder="Search notes..." /><label>Category<select value={category} onChange={e=>setCategory(e.target.value)}>{categories.map(v=><option key={v}>{v}</option>)}</select></label></div>
      <div className="notes-grid">{filtered.map(note=> <a className="note-card" href={sourceUrl(note.source_path)} target="_blank" rel="noreferrer" key={note.id}><div className="card-meta"><span>{note.category}</span><span>{note.updated_at}</span></div><h3>{note.title}</h3><p>{note.excerpt}</p><div className="tag-row">{note.tags.map(tag=><span key={tag}>{tag}</span>)}</div><div className="catalog-card-foot"><span>Read source note</span><ArrowRight size={16}/></div></a>)}</div>
    </main>
  )
}

function UpdatesPage() {
  return <main className="page"><PageHeader eyebrow="Chronology" title="Lab Updates" description="A concise timeline of recorded additions and laboratory activity."/><div className="timeline">{updates.map(update=><article key={`${update.date}-${update.title}`}><time>{update.date}</time><div className="timeline-marker"/><div><span className="update-category">{update.category}</span><h3>{update.title}</h3><p>{update.description}</p>{update.related&&<span className="timeline-related">Related: {update.related}</span>}</div></article>)}</div></main>
}

function AboutPage() {
  return <main className="page about-page"><PageHeader eyebrow="The laboratory" title="About LAB" description="A space for understanding computation by implementing, experimenting, observing, and documenting."/><div className="about-grid"><section><h2>Philosophy</h2><p>LAB is an independent learning and experimentation environment. It emphasizes first-principles understanding over presentation, with source notebooks retained as the primary record of implementation.</p></section><section><h2>Principles</h2><ul><li>Scientific computing and numerical understanding</li><li>Machine learning through direct implementation</li><li>Experiment-driven learning</li><li>Reproducibility and open experimentation</li><li>Continuous, documented improvement</li></ul></section></div><div className="integrity-note"><Microscope size={20}/><div><strong>Read-only integration</strong><p>This showcase is isolated under <code>/showcase</code>. It does not modify or execute original laboratory source code.</p></div></div></main>
}

function NotFound() {
  return <main className="page"><div className="empty-state"><strong>Record not found</strong><p>The requested item is not present in the showcase registry.</p><Link className="button secondary" to="/">Return overview</Link></div></main>
}

export default function App() {
  return <Layout>
    <Routes>
      <Route path="/" element={<Overview/>}/>
      <Route path="/projects" element={<ProjectExplorer/>}/>
      <Route path="/projects/:id" element={<ProjectDetail/>}/>
      <Route path="/experiments" element={<ExperimentExplorer/>}/>
      <Route path="/experiments/:id" element={<ExperimentDetail/>}/>
      <Route path="/models" element={<ModelGallery/>}/>
      <Route path="/models/:id" element={<ModelDetail/>}/>
      <Route path="/notes" element={<NotesPage/>}/>
      <Route path="/updates" element={<UpdatesPage/>}/>
      <Route path="/about" element={<AboutPage/>}/>
      <Route path="*" element={<NotFound/>}/>
    </Routes>
  </Layout>
}
