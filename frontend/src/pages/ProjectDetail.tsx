import { useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import { Play, RotateCcw, Download, FileText } from 'lucide-react'

interface ProjectStatus {
  project: { id: number; name: string; description: string }
  pipeline_status: { status: string; steps_completed: number; steps_total: number; duration_seconds: number | null }
  reports: Array<{
    audio_name: string
    n_interventions: number
    n_turns: number
    n_overlaps: number
    n_interruptions: number
    gender_distribution: Record<string, number>
    gender_duration: Record<string, number>
  }>
  stages: Record<string, { files: number; ready: boolean }>
}

export default function ProjectDetail() {
  const { id } = useParams<{ id: string }>()
  const [status, setStatus] = useState<ProjectStatus | null>(null)
  const [running, setRunning] = useState(false)

  async function fetchStatus() {
    try {
      const res = await fetch(`/api/projects/${id}/status`)
      const data = await res.json()
      setStatus(data)
    } catch (e) {
      console.error(e)
    }
  }

  useEffect(() => { fetchStatus() }, [id])

  async function runPipeline() {
    setRunning(true)
    await fetch(`/api/pipeline/${id}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: null, hf_token: null }),
    })
    // Polling simple
    const interval = setInterval(async () => {
      await fetchStatus()
      const res = await fetch(`/api/pipeline/${id}/status`)
      const data = await res.json()
      if (data.status !== 'running') {
        clearInterval(interval)
        setRunning(false)
      }
    }, 3000)
  }

  if (!status) return <div className="text-gray-500">Cargando...</div>

  const { project, pipeline_status, reports, stages } = status

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold">{project.name}</h1>
          <p className="text-gray-600">{project.description}</p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={runPipeline}
            disabled={running}
            className="flex items-center gap-2 bg-green-600 text-white px-4 py-2 rounded hover:bg-green-700 disabled:opacity-50"
          >
            <Play className="w-4 h-4" /> {running ? 'Ejecutando...' : 'Ejecutar pipeline'}
          </button>
          <button onClick={fetchStatus} className="flex items-center gap-2 bg-gray-200 px-4 py-2 rounded hover:bg-gray-300">
            <RotateCcw className="w-4 h-4" /> Refrescar
          </button>
        </div>
      </div>

      {/* Estado del pipeline */}
      <div className="bg-white rounded shadow p-4 mb-6">
        <h2 className="font-bold mb-2">Estado del pipeline</h2>
        <div className="flex items-center gap-4">
          <span className={`px-3 py-1 rounded text-sm font-medium ${
            pipeline_status.status === 'success' ? 'bg-green-100 text-green-800' :
            pipeline_status.status === 'running' ? 'bg-yellow-100 text-yellow-800' :
            'bg-gray-100 text-gray-800'
          }`}>
            {pipeline_status.status}
          </span>
          <span className="text-sm text-gray-600">
            Pasos: {pipeline_status.steps_completed}/{pipeline_status.steps_total}
          </span>
          {pipeline_status.duration_seconds && (
            <span className="text-sm text-gray-600">
              Duracion: {Math.round(pipeline_status.duration_seconds)}s
            </span>
          )}
        </div>
      </div>

      {/* Progreso por etapas */}
      <div className="bg-white rounded shadow p-4 mb-6">
        <h2 className="font-bold mb-3">Progreso por etapa</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {Object.entries(stages).map(([key, stage]) => (
            <div key={key} className={`border rounded p-3 ${stage.ready ? 'border-green-300 bg-green-50' : 'border-gray-200'}`}>
              <div className="text-xs uppercase text-gray-500">{key.replace('_', ' ')}</div>
              <div className="text-xl font-bold">{stage.files}</div>
              <div className="text-xs">{stage.ready ? 'Listo' : 'Pendiente'}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Reportes */}
      <div className="bg-white rounded shadow p-4">
        <h2 className="font-bold mb-3">Reportes generados</h2>
        {reports.length === 0 && <div className="text-gray-400">No hay reportes aun</div>}
        <div className="space-y-3">
          {reports.map(r => (
            <div key={r.audio_name} className="border rounded p-3">
              <div className="flex items-center justify-between">
                <span className="font-medium">{r.audio_name}</span>
                <div className="flex gap-2">
                  <a href={`/api/reports/${id}/csv/${r.audio_name}_report.csv`} className="flex items-center gap-1 text-sm text-indigo-600 hover:underline">
                    <Download className="w-3 h-3" /> CSV
                  </a>
                  <a href={`/api/reports/${id}/excel/${r.audio_name}_report.xlsx`} className="flex items-center gap-1 text-sm text-indigo-600 hover:underline">
                    <FileText className="w-3 h-3" /> Excel
                  </a>
                </div>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-5 gap-2 mt-2 text-sm">
                <div><span className="text-gray-500">Intervenciones:</span> {r.n_interventions}</div>
                <div><span className="text-gray-500">Turnos:</span> {r.n_turns}</div>
                <div><span className="text-gray-500">Overlaps:</span> {r.n_overlaps}</div>
                <div><span className="text-gray-500">Interrupciones:</span> {r.n_interruptions}</div>
                <div>
                  <span className="text-gray-500">Genero:</span>{' '}
                  {Object.entries(r.gender_distribution).map(([g, c]) => `${g}: ${c}`).join(', ')}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
