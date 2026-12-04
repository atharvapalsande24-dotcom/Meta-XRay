import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import axios from 'axios'
import { Boxes, Database, FlaskConical, Gauge, History, LayoutDashboard, Radar, Settings, ShieldAlert, UploadCloud, Cpu } from 'lucide-react'
import './index.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const nav = [
  ['/', 'Dashboard', LayoutDashboard], ['/scanner', 'X-Ray Scanner', Radar],
  ['/datasets', 'Datasets', Database], ['/training', 'Model Training', Cpu],
  ['/few-shot', 'Few-Shot Lab', Boxes], ['/open-set', 'Open-Set', ShieldAlert],
  ['/experiments', 'Experiments', FlaskConical], ['/analytics', 'Analytics', Gauge],
  ['/history', 'Scan History', History], ['/settings', 'Settings', Settings],
] as const

type AnalyticsPayload = {
  precision: number | null
  recall: number | null
  f1: number | null
  map50: number | null
  map50_95: number | null
  auroc: number | null
  oscr: number | null
  inference_ms: number | null
  inference_sample_count: number
  training_run: { id: number; architecture: string; status: string; epochs: number } | null
}

type RecentScan = {
  id: number
  filename: string
  status: string
  detection_count: number
  unknown_count: number
  inference_ms: number | null
  created_at: string
}

function formatScanTime(value: string) {
  const timestamp = /(?:Z|[+-]\d{2}:\d{2})$/i.test(value) ? value : `${value}Z`
  return new Date(timestamp).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function App() {
  return <BrowserRouter><div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Radar size={23}/></div><div><b>META-XRAY</b><small>SECURITY SYSTEM</small></div></div>
      <nav>{nav.map(([to,label,Icon]) => <NavLink key={to} to={to} end={to === '/'}><Icon size={17}/><span>{label}</span></NavLink>)}</nav>
      <div className="side-status"><span className="pulse"/> SYSTEM ONLINE</div>
    </aside>
    <main><Header/><Routes>
      <Route path="/" element={<Dashboard/>}/><Route path="/scanner" element={<Scanner/>}/><Route path="/datasets" element={<Datasets/>}/>
      <Route path="/training" element={<Training/>}/><Route path="/few-shot" element={<FewShot/>}/>
      <Route path="/open-set" element={<OpenSet/>}/><Route path="/experiments" element={<Experiments/>}/>
      <Route path="/analytics" element={<Analytics/>}/><Route path="/history" element={<HistoryPage/>}/>
      <Route path="/settings" element={<SettingsPage/>}/>
      <Route path="*" element={<NotFound/>}/>
    </Routes></main>
  </div></BrowserRouter>
}

function Header() {
  const [connected,setConnected]=useState(false)
  useEffect(()=>{
    let active=true
    const check=()=>axios.get(`${API}/api/health`,{timeout:3000}).then(()=>{if(active)setConnected(true)}).catch(()=>{if(active)setConnected(false)})
    void check()
    const timer=window.setInterval(()=>{void check()},8000)
    return()=>{active=false;window.clearInterval(timer)}
  },[])
  return <header className="topbar"><div>CONTROL NODE <b>MX-01</b></div><div className={`top-status ${connected?'':'offline'}`}><span className={`pulse ${connected?'':'offline'}`}/> {connected?'API CONNECTED':'API OFFLINE'} <b>{connected?'LIVE':'CHECK API'}</b></div></header>
}
function PageTitle({eyebrow,title,action}:{eyebrow:string,title:string,action?:string}) {
  return <div className="page-title"><div><span>{eyebrow}</span><h1>{title}</h1></div>{action&&<button className="primary">{action}</button>}</div>
}
function Dashboard() {
  const [data,setData]=useState<any>(null); const [error,setError]=useState('')
  const [modelPath,setModelPath]=useState<string|null>(null); const [modelStatusError,setModelStatusError]=useState(false)
  const [recentScans,setRecentScans]=useState<RecentScan[]|null>(null); const [scanHistoryError,setScanHistoryError]=useState(false)
  useEffect(()=>{axios.get(`${API}/api/analytics/overview`).then(r=>setData(r.data)).catch(()=>setError('Backend unavailable'))},[])
  useEffect(()=>{axios.get<{model:string}>(`${API}/api/system/status`).then(r=>setModelPath(r.data.model==='NOT LOADED'?'':r.data.model)).catch(()=>setModelStatusError(true))},[])
  useEffect(()=>{axios.get<RecentScan[]>(`${API}/api/scanner/history`).then(r=>setRecentScans(r.data.slice(0,4))).catch(()=>setScanHistoryError(true))},[])
  const stats=data?[['IMAGES PROCESSED',data.images_processed,'cyan'],['OBJECTS DETECTED',data.detected_objects,'green'],['KNOWN DETECTIONS',data.known_detections,'green'],['NOVEL CLASSES',data.novel_classes??'N/A','amber'],['UNKNOWN ALERTS',data.unknown_alerts_available?data.unknown_detections:'N/A','red']]:[]
  const modelLoaded=Boolean(modelPath)
  const modelName=modelPath?.split(/[\\/]/).pop()||''
  const modelState=modelPath===null?(modelStatusError?'UNAVAILABLE':'CHECKING'):modelLoaded?'LOADED':'NOT LOADED'
  return <div className="content"><PageTitle eyebrow="STATION OVERVIEW" title="CARGO INSPECTION CONTROL"/>
    {error&&<div className="alert">! {error}</div>}
    <div className="stats-grid">{stats.map(([label,value,tone])=>{const unavailable=value==='N/A';const text=unavailable?value:String(value).padStart(3,'0');const note=label==='UNKNOWN ALERTS'?'LOW-CONFIDENCE BASELINE':unavailable?'OPEN-SET NOT IMPLEMENTED':'REAL-TIME DB';return <div className="stat" key={label as string}><span>{label}</span><strong className={`${tone as string}${unavailable?' stat-unavailable':''}`}>{text}</strong><small>{note}</small></div>})}{!data&&[1,2,3,4,5].map(i=><div className="stat skeleton" key={i}/>)}</div>
    <div className="dashboard-grid">
      <section className="panel"><div className="panel-head"><b>LIVE SCAN ACTIVITY</b><span>NO ACTIVE FEED</span></div><div className="radar-empty"><div className="radar"/><p>AWAITING IMAGE INPUT</p></div></section>
      <section className="panel"><div className="panel-head"><b>MODEL STATUS</b><span className={`model-state${modelLoaded?' loaded':''}${modelStatusError?' unavailable':''}`}>{modelState}</span></div><div className="status-block"><div className={`status-ring${modelLoaded?' loaded':''}`}><Cpu size={26}/></div><div><span>{modelLoaded?'ACTIVE MODEL':'MODEL STATUS'}</span><b className={modelLoaded?'model-loaded':''} title={modelPath||undefined}>{modelLoaded?modelName:modelStatusError?'UNAVAILABLE':modelPath===null?'CHECKING...':'NOT LOADED'}</b>{modelLoaded&&<small className="model-path" title={modelPath||undefined}>{modelPath}</small>}</div></div></section>
      <section className="panel"><div className="panel-head"><b>DATASET STATUS</b><span>REGISTRY</span></div><div className="empty-state">{data?.dataset_count?`${data.dataset_count} DATASET(S)`:'NO DATASETS IMPORTED'}</div></section>
      <section className="panel activity-panel"><div className="panel-head"><b>RECENT ACTIVITY</b><NavLink className="activity-history-link" to="/history">VIEW ALL</NavLink></div>{recentScans===null?<div className="empty-state">{scanHistoryError?'Scan history is unavailable.':'Loading recent scans...'}</div>:recentScans.length>0?<div className="activity-list">{recentScans.map(scan=>{const knownCount=Math.max(0,scan.detection_count-scan.unknown_count);const hasAlerts=scan.status==='INFERENCE COMPLETE'&&scan.unknown_count>0;return <div className="activity-row" key={scan.id}><div className={`activity-icon${hasAlerts?' has-alerts':''}`}>{hasAlerts?<ShieldAlert size={16}/>:<Radar size={16}/>}</div><div className="activity-details"><b title={scan.filename}>{scan.filename}</b><small>{formatScanTime(scan.created_at)} · {knownCount} known · {scan.unknown_count} potential unknown · {scan.inference_ms===null?'TIME N/A':`${scan.inference_ms.toFixed(0)} ms`}</small></div><span className={`activity-badge${hasAlerts?' has-alerts':''}${scan.status!=='INFERENCE COMPLETE'?' failed':''}`}>{scan.status==='INFERENCE COMPLETE'?`${scan.unknown_count} POTENTIAL UNKNOWN`:scan.status}</span></div>})}</div>:<div className="empty-state">No scan activity recorded</div>}</section>
    </div></div>
}
function Scanner() {
  const [preview,setPreview]=useState(''); const [file,setFile]=useState<File|null>(null); const [result,setResult]=useState<any>(null); const [busy,setBusy]=useState(false); const [imageSize,setImageSize]=useState({width:0,height:0})
  const [models,setModels]=useState<any[]>([]); const [selectedCheckpoint,setSelectedCheckpoint]=useState(''); const [loadedModel,setLoadedModel]=useState(''); const [modelMessage,setModelMessage]=useState(''); const [loadingModel,setLoadingModel]=useState(false)
  const select=(f?:File)=>{if(!f)return;setFile(f);setPreview(URL.createObjectURL(f));setImageSize({width:0,height:0});setResult(null)}
  useEffect(()=>{
    axios.get(`${API}/api/models`).then(r=>setModels(r.data)).catch(()=>setModels([]))
    axios.get(`${API}/api/system/status`).then(r=>setLoadedModel(r.data.model==='NOT LOADED'?'':r.data.model)).catch(()=>{})
  },[])
  const run=async()=>{if(!file)return;setBusy(true);setResult(null);const form=new FormData();form.append('file',file);try{setResult((await axios.post(`${API}/api/scanner/predict`,form)).data)}catch(e:any){setResult({status:'ERROR',message:e.response?.data?.detail||'Request failed',detections:[]})}finally{setBusy(false)}}
  const loadModel=async()=>{if(!selectedCheckpoint)return;setLoadingModel(true);setModelMessage('');try{const r=await axios.post(`${API}/api/models/load`,{checkpoint:selectedCheckpoint});setLoadedModel(r.data.checkpoint);setModelMessage('Trained model loaded for scanner inference.')}catch(e:any){setModelMessage(e.response?.data?.detail||'Unable to load trained model')}finally{setLoadingModel(false)}}
  const modelOptions=models.filter(m=>['completed','stopped'].includes(m.status)).flatMap(m=>[
    ...(m.best_checkpoint?[{value:m.best_checkpoint,label:`${m.name} #${m.id} · best.pt`}]:[]),
    ...(m.last_checkpoint?[{value:m.last_checkpoint,label:`${m.name} #${m.id} · last.pt`}]:[]),
  ])
  return <div className="content"><PageTitle eyebrow="DETECTION CONSOLE" title="X-RAY SCANNER"/><div className="scanner-grid">
    <section className="panel viewport"><div className="panel-head"><b>IMAGE VIEWPORT</b><span>{file?'SOURCE LOADED':'NO SOURCE'}</span></div>
      <label className="dropzone" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();select(e.dataTransfer.files[0])}}>{preview?<><img src={preview} alt="X-ray preview" onLoad={e=>setImageSize({width:e.currentTarget.naturalWidth,height:e.currentTarget.naturalHeight})}/>{result?.detections?.length>0&&imageSize.width>0&&<svg className="detection-overlay" viewBox={`0 0 ${imageSize.width} ${imageSize.height}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">{result.detections.map((d:any,i:number)=>{const [x1,y1,x2,y2]=d.box;return <g key={i}><rect x={x1} y={y1} width={x2-x1} height={y2-y1}/><text x={x1} y={Math.max(14,y1-5)}>{`CLASS ${d.label} ${(d.confidence*100).toFixed(0)}%`}</text></g>})}</svg>}{busy&&<div className="scan-beam"/>}</>:<><UploadCloud/><b>DROP X-RAY IMAGE</b><small>PNG / JPG / JPEG • MAX 20 MB</small></>}<input type="file" accept=".png,.jpg,.jpeg" onChange={e=>select(e.target.files?.[0])}/></label>
      <button className="primary scan-button" disabled={!file||busy} onClick={run}>{busy?'PROCESSING...':'RUN INFERENCE'}</button></section>
    <section className="panel detection-panel"><div className="panel-head"><b>DETECTION DATA</b><span>OUTPUT</span></div><div className="form-grid scanner-model-picker"><label>TRAINED CHECKPOINT<select value={selectedCheckpoint} onChange={e=>setSelectedCheckpoint(e.target.value)}><option value="">Select a completed model</option>{modelOptions.map(option=><option value={option.value} key={option.value}>{option.label}</option>)}</select><small className="field-help">{loadedModel?`Loaded: ${loadedModel.split(/[\\/]/).pop()}`:'No model loaded; inference will not run until a checkpoint is selected.'}</small></label></div><button className="secondary scanner-model-button" disabled={!selectedCheckpoint||loadingModel} onClick={loadModel}>{loadingModel?'LOADING MODEL...':'LOAD SELECTED MODEL'}</button>{modelMessage&&<div className="notice">{modelMessage}</div>}<div className={`model-banner ${result?.status==='MODEL NOT LOADED'?'amber':''}`}>{result?.status||'AWAITING SCAN'}</div>{result?.detections?.length>0?<><div className="detection-list">{result.detections.map((d:any,i:number)=><div className="detection-item" key={i}><div><b>CLASS {d.label}</b><small>{d.category} OBJECT</small></div><strong>{(d.confidence*100).toFixed(1)}%</strong></div>)}</div><div className="empty-state detection-note">Class numbers reflect the labels in the dataset configuration.</div></>:result?<div className="empty-state">{result.message||'No detections returned'}</div>:<div className="empty-state">Upload an image to begin</div>}{result?.inference_ms!=null&&<div className="metric-row"><span>INFERENCE TIME</span><b>{result.inference_ms.toFixed(1)} ms</b></div>}</section>
  </div></div>
}
function Datasets() {
  const [rows,setRows]=useState<any[]>([]);const [catalog,setCatalog]=useState<any[]>([]);const [name,setName]=useState('');const [path,setPath]=useState('');const [format,setFormat]=useState('YOLO');const [message,setMessage]=useState('')
  const load=()=>{axios.get(`${API}/api/datasets`).then(r=>setRows(r.data)).catch(()=>setRows([]));axios.get(`${API}/api/datasets/catalog`).then(r=>setCatalog(r.data)).catch(()=>setCatalog([]))};useEffect(()=>{void load()},[])
  const add=async()=>{try{const r=await axios.post(`${API}/api/datasets/import`,null,{params:{name,path,format}});setMessage(`Imported ${r.data.image_count} images`);setName('');setPath('');load()}catch(e:any){setMessage(e.response?.data?.detail||'Import failed')}}
  return <div className="content"><PageTitle eyebrow="DATA REGISTRY" title="DATASET MANAGEMENT"/>
    <div className="dataset-catalog">{catalog.map(d=><section className="panel catalog-card" key={d.name}><div className="panel-head"><b>{d.name}</b><span>{d.kind}</span></div><div className="catalog-body"><b>ANNOTATION</b><p>{d.format}</p><b>RESEARCH USE</b><p>{d.uses.join(' • ')}</p><a href={d.official_url} target="_blank" rel="noreferrer">OFFICIAL DATASET SOURCE ↗</a></div></section>)}</div>
    <div className="dataset-grid">
    <section className="panel"><div className="panel-head"><b>IMPORT DATASET</b><span>LOCAL STORAGE</span></div><div className="form-grid"><label>DATASET NAME<input value={name} onChange={e=>setName(e.target.value)} placeholder="PIDray-Train"/></label><label>ANNOTATION FORMAT<select value={format} onChange={e=>setFormat(e.target.value)}><option>YOLO</option><option>COCO</option><option>PIDray</option><option>SIXray</option><option>OPIXray</option></select></label><label className="span2">LOCAL DIRECTORY<input value={path} onChange={e=>setPath(e.target.value)} placeholder="E:\datasets\pidray"/></label></div><button className="primary" onClick={add} disabled={!name||!path}>IMPORT & VALIDATE</button>{message&&<div className="notice">{message}</div>}</section>
    <section className="panel"><div className="panel-head"><b>DATASET STATISTICS</b><span>{rows.length} TOTAL</span></div>{rows.length?rows.map(r=><div className="dataset-row" key={r.id}><div><b>{r.name}</b><small>{r.image_count} images • {r.annotation_count} annotations • {r.nc||0} classes</small>{r.training_ready&&<small>Train {r.split_counts?.train?.images??0} • Val {r.split_counts?.val?.images??0} • {r.classes.join(', ')}</small>}</div><span className={r.status==='valid'?'ok':'warn'}>{r.training_ready?'TRAIN READY':r.status.toUpperCase()}</span></div>):<div className="empty-state">No datasets imported</div>}</section>
  </div></div>
}
function Training() {
  const [datasets,setDatasets]=useState<any[]>([])
  const [form,setForm]=useState({dataset_id:'',architecture:'YOLOv8n',epochs:100,batch_size:16,image_size:640,learning_rate:.001})
  const [status,setStatus]=useState<any>(null);const [message,setMessage]=useState('')
  const [checkpoint,setCheckpoint]=useState('')
  const [runId,setRunId]=useState<number|undefined>()
  const refresh=()=>axios.get(`${API}/api/models/train/status`,{params:runId?{run_id:runId}:{}}).then(r=>setStatus(r.data)).catch(()=>{})
  useEffect(()=>{axios.get(`${API}/api/datasets`).then(r=>setDatasets(r.data)).catch(()=>setMessage('Could not load datasets'));void refresh();const timer=window.setInterval(()=>{void refresh()},2000);return()=>window.clearInterval(timer)},[runId])
  const selectedDataset=datasets.find(d=>String(d.id)===form.dataset_id)
  const active=['queued','running','stopping'].includes(status?.status)
  const start=async()=>{try{const r=await axios.post(`${API}/api/models/train`,{...form,dataset_id:Number(form.dataset_id),pretrained_checkpoint:checkpoint||null});setRunId(r.data.id);setMessage(r.data.message)}catch(e:any){setMessage(e.response?.data?.detail||'Unable to start training')}}
  const stop=async()=>{try{await axios.post(`${API}/api/models/train/stop`);void refresh()}catch(e:any){setMessage(e.response?.data?.detail||'Unable to stop training')}}
  const loadModel=async()=>{try{const r=await axios.post(`${API}/api/models/load`,{checkpoint});setMessage(`${r.data.status}: ${r.data.checkpoint}`)}catch(e:any){setMessage(e.response?.data?.detail||'Unable to load checkpoint')}}
  return <div className="content"><PageTitle eyebrow="TRAINING PIPELINE" title="MODEL TRAINING"/><div className="module-grid">
    <section className="panel"><div className="panel-head"><b>RUN CONFIGURATION</b><span>YOLO BASELINE</span></div><div className="form-grid">
      <label>YOLO DATASET<select value={form.dataset_id} onChange={e=>setForm({...form,dataset_id:e.target.value})}><option value="">Select a dataset</option>{datasets.map(d=><option value={d.id} key={d.id}>{d.name}{d.training_ready?'':' — not ready'}</option>)}</select>{selectedDataset?<small className={selectedDataset.training_ready?'field-help good':'field-help bad'}>{selectedDataset.training_message}{selectedDataset.classes?.length?` ${selectedDataset.nc} classes: ${selectedDataset.classes.join(', ')}`:''}{selectedDataset.split_counts?` · Train ${selectedDataset.split_counts.train?.images||0}, val ${selectedDataset.split_counts.val?.images||0}`:''}</small>:<small className="field-help">A YOLO data.yaml with valid train/val image directories and matching label files is required.</small>}</label>
      <label>ARCHITECTURE<select value={form.architecture} onChange={e=>setForm({...form,architecture:e.target.value})}><option>YOLOv8n</option><option>YOLOv8s</option><option>YOLOv11n</option></select></label>
      <label>EPOCHS<input type="number" value={form.epochs} onChange={e=>setForm({...form,epochs:Number(e.target.value)})}/></label>
      <label>BATCH SIZE<input type="number" value={form.batch_size} onChange={e=>setForm({...form,batch_size:Number(e.target.value)})}/></label>
      <label>IMAGE SIZE<input type="number" value={form.image_size} onChange={e=>setForm({...form,image_size:Number(e.target.value)})}/></label>
      <label>LEARNING RATE<input type="number" step=".0001" value={form.learning_rate} onChange={e=>setForm({...form,learning_rate:Number(e.target.value)})}/></label>
    </div><div className="form-grid"><label className="span2">INITIAL YOLO WEIGHTS (OPTIONAL)<input value={checkpoint} onChange={e=>setCheckpoint(e.target.value)} placeholder="E:\models\checkpoints\base.pt"/><small className="field-help">Leave empty to initialize from the selected Ultralytics pretrained architecture.</small></label></div><div className="button-row"><button className="primary" onClick={start} disabled={!selectedDataset?.training_ready||active}>{active?'TRAINING…':'START TRAINING'}</button><button className="secondary" onClick={loadModel} disabled={!checkpoint}>LOAD CHECKPOINT FOR SCANNER</button><button className="secondary" onClick={stop} disabled={!active}>STOP</button></div>{message&&<div className="notice">{message}</div>}</section>
    <section className="panel"><div className="panel-head"><b>TRAINING STATUS</b><span className={`run-state ${status?.status||'idle'}`}>{status?.status||'IDLE'}</span></div><div className="progress-wrap"><div className="progress-label"><span>{status?.architecture||'PROGRESS'}</span><b>{Number(status?.progress||0).toFixed(0)}%</b></div><div className="progress-track"><div style={{width:`${status?.progress||0}%`}}/></div>{status?.best_checkpoint&&<div className="checkpoint-result">BEST CHECKPOINT: {status.best_checkpoint}</div>}{status?.last_checkpoint&&<div className="checkpoint-result">LAST CHECKPOINT: {status.last_checkpoint}</div>}</div>{status?.metrics&&Object.keys(status.metrics).length>0&&<div className="training-metrics">{Object.entries(status.metrics).map(([key,value])=><div key={key}><span>{key}</span><b>{typeof value==='number'?value.toFixed(4):String(value)}</b></div>)}</div>}<div className="log-box">{status?.logs?.length?status.logs.map((l:string,i:number)=><div key={i}>{l}</div>):'No training logs available.'}</div></section>
  </div></div>
}

function FewShot() {
  const [form,setForm]=useState({base_model:'',novel_class:'',shots:5,support_count:0});const [files,setFiles]=useState<File[]>([]);const [results,setResults]=useState<any[]>([]);const [message,setMessage]=useState('')
  const refresh=()=>axios.get(`${API}/api/few-shot/results`).then(r=>setResults(r.data));useEffect(()=>{void refresh()},[])
  const adapt=async()=>{if(!form.novel_class)return setMessage('Enter a novel class');try{const r=await axios.post(`${API}/api/few-shot/adapt`,{...form,support_count:files.length});setMessage(r.data.message);refresh()}catch(e:any){setMessage(e.response?.data?.detail||'Adaptation failed')}}
  return <div className="content"><PageTitle eyebrow="META-LEARNING LAB" title="FEW-SHOT ADAPTATION"/><div className="module-grid">
    <section className="panel"><div className="panel-head"><b>ADAPTATION SETUP</b><span>1 / 5 / 10 SHOT</span></div><div className="form-grid">
      <label>BASE MODEL<input value={form.base_model} onChange={e=>setForm({...form,base_model:e.target.value})} placeholder="Checkpoint or model ID"/></label>
      <label>NOVEL CLASS<input value={form.novel_class} onChange={e=>setForm({...form,novel_class:e.target.value})} placeholder="e.g. Scissors"/></label>
      <label>SHOT COUNT<select value={form.shots} onChange={e=>setForm({...form,shots:Number(e.target.value)})}><option value={1}>1-shot</option><option value={5}>5-shot</option><option value={10}>10-shot</option></select></label>
      <label>SUPPORT IMAGES<input type="file" multiple accept=".png,.jpg,.jpeg" onChange={e=>setFiles(Array.from(e.target.files||[]))}/></label>
    </div><div className="button-row"><button className="primary" onClick={adapt} disabled={!form.novel_class||files.length===0}>START ADAPTATION</button></div>{message&&<div className="notice">{message}</div>}</section>
    <section className="panel"><div className="panel-head"><b>ADAPTATION RESULTS</b><span>{results.length} RUNS</span></div>{results.length?results.map(r=><div className="result-row" key={r.id}><div><b>{r.novel_class}</b><small>{r.shots}-shot • {r.support_count} support images</small></div><span>{r.status}</span></div>):<div className="empty-state">No completed adaptation results</div>}</section>
  </div></div>
}

function OpenSet() {
  const [threshold,setThreshold]=useState(.25);const [message,setMessage]=useState('')
  useEffect(()=>{axios.get(`${API}/api/settings`).then(r=>{const saved=Number(r.data.unknown_confidence_threshold);if(Number.isFinite(saved))setThreshold(saved)}).catch(()=>setMessage('Could not load the saved confidence threshold.'))},[])
  const calibrate=async()=>{try{const r=await axios.post(`${API}/api/open-set/calibrate`,null,{params:{threshold}});setMessage(r.data.warning)}catch(e:any){setMessage(e.response?.data?.detail||'Unable to save confidence threshold')}}
  return <div className="content"><PageTitle eyebrow="CONFIDENCE-BASED SCREENING" title="POTENTIAL UNKNOWN ALERTS"/><div className="module-grid">
    <section className="panel"><div className="panel-head"><b>LOW-CONFIDENCE ALERT THRESHOLD</b><span>BASELINE</span></div><div className="threshold-panel"><div className="threshold-value">{threshold.toFixed(2)}</div><input className="range" type="range" min=".05" max="1" step=".01" value={threshold} onChange={e=>setThreshold(Number(e.target.value))}/><p className="field-help">Detections from 0.05 confidence up to this threshold are flagged as potential unknowns. This is a heuristic, not a calibrated novel-object detector.</p><button className="primary" onClick={calibrate}>SAVE THRESHOLD</button>{message&&<div className="notice">{message}</div>}</div></section>
    <section className="panel"><div className="panel-head"><b>DETECTION METHOD</b><span>ACTIVE</span></div><div className="empty-state"><b>Confidence-threshold baseline</b><br/>Predictions below the saved threshold trigger potential-unknown alerts. An unseen object can still receive high confidence and be labeled as a known class.</div></section>
  </div></div>
}

function Experiments() {
  const [rows,setRows]=useState<any[]>([]);const [form,setForm]=useState({name:'',experiment_type:'Standard object detection',model_name:'',dataset_id:''})
  const refresh=()=>axios.get(`${API}/api/experiments`).then(r=>setRows(r.data));useEffect(()=>{void refresh()},[])
  const create=async()=>{if(!form.name)return;await axios.post(`${API}/api/experiments`,{name:form.name,experiment_type:form.experiment_type,dataset_id:form.dataset_id?Number(form.dataset_id):null,model_name:form.model_name||null,configuration:{seed:42}});setForm({...form,name:''});refresh()}
  const run=async(id:number)=>{await axios.post(`${API}/api/experiments/${id}/run`);refresh()}
  return <div className="content"><PageTitle eyebrow="RESEARCH REGISTRY" title="EXPERIMENTS"/><div className="module-grid">
    <section className="panel"><div className="panel-head"><b>NEW EXPERIMENT</b><span>REPRODUCIBLE RUN</span></div><div className="form-grid"><label>NAME<input value={form.name} onChange={e=>setForm({...form,name:e.target.value})} placeholder="PIDray baseline"/></label><label>TYPE<select value={form.experiment_type} onChange={e=>setForm({...form,experiment_type:e.target.value})}><option>Standard object detection</option><option>1-shot adaptation</option><option>5-shot adaptation</option><option>10-shot adaptation</option><option>Open-set recognition</option><option>Cross-dataset generalization</option><option>Baseline comparison</option></select></label><label className="span2">MODEL NAME<input value={form.model_name} onChange={e=>setForm({...form,model_name:e.target.value})} placeholder="Optional checkpoint or architecture"/></label></div><button className="primary form-button" onClick={create}>CREATE EXPERIMENT</button></section>
    <section className="panel"><div className="panel-head"><b>EXPERIMENT LOG</b><span>{rows.length} TOTAL</span></div>{rows.length?rows.map(r=><div className="result-row" key={r.id}><div><b>{r.name}</b><small>{r.experiment_type}</small></div><button className="text-button" onClick={()=>run(r.id)}>RUN</button></div>):<div className="empty-state">No experiments created</div>}</section>
  </div></div>
}

function Analytics() {
  const [metrics,setMetrics]=useState<AnalyticsPayload|null>(null);const [error,setError]=useState('')
  useEffect(()=>{axios.get<AnalyticsPayload>(`${API}/api/analytics/metrics`).then(r=>setMetrics(r.data)).catch(()=>setError('Unable to load analytics. Check that the backend is available.'))},[])
  const run=metrics?.training_run
  const validationNote=run?`VALIDATION · RUN #${run.id}`:'NO VALIDATION RUN'
  const items=[
    {label:'Precision',value:metrics?.precision??null,note:validationNote,tone:'cyan',kind:'percent'},
    {label:'Recall',value:metrics?.recall??null,note:validationNote,tone:'green',kind:'percent'},
    {label:'F1-score',value:metrics?.f1??null,note:'DERIVED FROM PRECISION & RECALL',tone:'green',kind:'percent'},
    {label:'mAP@50',value:metrics?.map50??null,note:validationNote,tone:'cyan',kind:'percent'},
    {label:'mAP@50:95',value:metrics?.map50_95??null,note:validationNote,tone:'green',kind:'percent'},
    {label:'AUROC',value:metrics?.auroc??null,note:'OPEN-SET EVALUATION NEEDED',tone:'amber',kind:'percent'},
    {label:'OSCR',value:metrics?.oscr??null,note:'OPEN-SET EVALUATION NEEDED',tone:'amber',kind:'percent'},
    {label:'Median inference',value:metrics?.inference_ms??null,note:metrics?.inference_sample_count?`MEDIAN OF ${metrics.inference_sample_count} SCANS`:'NO COMPLETED SCANS',tone:'cyan',kind:'milliseconds'},
  ] as const
  const barCandidates=metrics?[
    {label:'Precision',value:metrics.precision},
    {label:'Recall',value:metrics.recall},
    {label:'mAP@50',value:metrics.map50},
    {label:'mAP@50:95',value:metrics.map50_95},
  ]:[]
  const bars=barCandidates.filter((item):item is {label:string;value:number}=>item.value!==null)
  const format=(value:number|null,kind:'percent'|'milliseconds')=>value===null?'NOT MEASURED':kind==='percent'?`${(value*100).toFixed(1)}%`:`${value.toFixed(1)} ms`
  return <div className="content"><PageTitle eyebrow="MEASUREMENTS" title="PERFORMANCE ANALYTICS"/>
    {error&&<div className="alert">{error}</div>}
    <div className="stats-grid">{metrics?items.map(item=>{const unavailable=item.value===null;return <div className="stat" key={item.label}><span>{item.label}</span><strong className={`${item.tone}${unavailable?' stat-unavailable':''}`}>{format(item.value,item.kind)}</strong><small>{item.note}</small></div>}):error?<div className="empty-state analytics-grid-message">Analytics values are unavailable.</div>:Array.from({length:8},(_,index)=><div className="stat skeleton" key={index}/>)}</div>
    <section className="panel"><div className="panel-head"><b>VALIDATION PERFORMANCE</b><span>{run?`RUN #${run.id} · ${run.architecture}`:'NO VALIDATION RUN'}</span></div>{!metrics?<div className="empty-state">{error?'Analytics data could not be loaded.':'Loading saved model and scan metrics…'}</div>:bars.length>0?<div className="analytics-panel-body"><div className="analytics-run-summary"><b>{run?.architecture} · Run #{run?.id}</b><span>{run?.epochs} configured epoch{run?.epochs===1?'':'s'}</span></div><div className="analytics-bars">{bars.map(({label,value})=><div className="analytics-bar-row" key={label}><span>{label}</span><div className="analytics-bar-track"><div style={{width:`${Math.max(0,Math.min(1,value))*100}%`}}/></div><b>{format(value,'percent')}</b></div>)}</div><p className="analytics-note">Precision, recall, and mAP are validation results from this training run. AUROC and OSCR need labeled unknown-object test data, so they are not estimated.</p></div>:<div className="empty-state">Complete a training run with validation data to populate these metrics.</div>}</section>
  </div>
}

function HistoryPage() {
  const [rows,setRows]=useState<any[]>([]);const refresh=()=>axios.get(`${API}/api/scanner/history`).then(r=>setRows(r.data));useEffect(()=>{void refresh()},[])
  const remove=async(id:number)=>{await axios.delete(`${API}/api/scanner/${id}`);refresh()}
  return <div className="content"><PageTitle eyebrow="SCAN ARCHIVE" title="SCAN HISTORY"/><section className="panel"><div className="panel-head"><b>RECENT SCANS</b><span>{rows.length} RECORDS</span></div>{rows.length?rows.map(r=><div className="result-row" key={r.id}><div><b>{r.filename}</b><small>{new Date(r.created_at).toLocaleString()} • {r.detection_count} detections</small></div><span>{r.status}</span><button className="text-button danger" onClick={()=>remove(r.id)}>DELETE</button></div>):<div className="empty-state">No scan history recorded</div>}</section></div>
}

function SettingsPage() {
  const [settings,setSettings]=useState<Record<string,string>>({});const [message,setMessage]=useState('')
  useEffect(()=>{axios.get(`${API}/api/settings`).then(r=>setSettings(r.data)).catch(()=>{})},[])
  const save=async(key:string,value:string)=>{await axios.post(`${API}/api/settings`,{key,value});setSettings({...settings,[key]:value});setMessage('Setting saved')}
  return <div className="content"><PageTitle eyebrow="SYSTEM CONFIGURATION" title="SETTINGS"/><div className="module-grid">
    <section className="panel"><div className="panel-head"><b>STORAGE & DEVICE</b><span>LOCAL</span></div><div className="form-grid"><label>DATASET STORAGE PATH<input value={settings.dataset_path||''} onChange={e=>setSettings({...settings,dataset_path:e.target.value})} onBlur={e=>save('dataset_path',e.target.value)}/></label><label>MODEL STORAGE PATH<input value={settings.model_path||''} onChange={e=>setSettings({...settings,model_path:e.target.value})} onBlur={e=>save('model_path',e.target.value)}/></label><label>DEVICE<select value={settings.device||'CPU'} onChange={e=>save('device',e.target.value)}><option>CPU</option><option>CUDA</option></select></label><label>DEFAULT MODEL<input value={settings.default_model||''} onChange={e=>setSettings({...settings,default_model:e.target.value})} onBlur={e=>save('default_model',e.target.value)} placeholder="None"/></label></div>{message&&<div className="notice">{message}</div>}</section>
    <section className="panel"><div className="panel-head"><b>SYSTEM STATUS</b><span>LOCAL NODE</span></div><div className="status-list"><div><span>API CONNECTION</span><b>CONNECTED</b></div><div><span>DATABASE</span><b>CONNECTED</b></div><div><span>MODEL</span><b>NOT LOADED</b></div><div><span>COMPUTE</span><b>CPU</b></div></div></section>
  </div></div>
}

function NotFound() {
  return <div className="content"><section className="panel module-placeholder"><h1>404</h1><p>The requested control module does not exist.</p></section></div>
}
export default App
