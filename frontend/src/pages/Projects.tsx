import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Plus, Trash2, Calendar, MapPin, Users } from 'lucide-react'

interface Project {
  id: number
  name: string
  description: string
  event_date: string | null
  location: string | null
  created_at: string
}

export default function Projects() {
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(true)
  const [showForm, setShowForm] = useState(false)
  const [formData, setFormData] = useState({ name: '', description: '', event_date: '', location: '' })

  async function fetchProjects() {
    try {
      const res = await fetch('/api/projects/')
      const data = await res.json()
      setProjects(data.projects || [])
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { fetchProjects() }, [])

  async function createProject(e: React.FormEvent) {
    e.preventDefault()
    await fetch('/api/projects/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(formData),
    })
    setShowForm(false)
    setFormData({ name: '', description: '', event_date: '', location: '' })
    fetchProjects()
  }

  async function deleteProject(id: number) {
    if (!confirm('Eliminar este proyecto?')) return
    await fetch(`/api/projects/${id}`, { method: 'DELETE' })
    fetchProjects()
  }

  if (loading) return <div className="text-gray-500">Cargando...</div>

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold">Proyectos</h1>
        <button
          onClick={() => setShowForm(!showForm)}
          className="flex items-center gap-2 bg-indigo-600 text-white px-4 py-2 rounded hover:bg-indigo-700"
        >
          <Plus className="w-4 h-4" /> Nuevo proyecto
        </button>
      </div>

      {showForm && (
        <form onSubmit={createProject} className="bg-white p-4 rounded shadow mb-6 space-y-3">
          <div>
            <label className="block text-sm font-medium">Nombre</label>
            <input required className="w-full border rounded px-3 py-2" value={formData.name} onChange={e => setFormData({ ...formData, name: e.target.value })} />
          </div>
          <div>
            <label className="block text-sm font-medium">Descripcion</label>
            <input className="w-full border rounded px-3 py-2" value={formData.description} onChange={e => setFormData({ ...formData, description: e.target.value })} />
          </div>
          <div className="flex gap-3">
            <div className="flex-1">
              <label className="block text-sm font-medium">Fecha</label>
              <input type="date" className="w-full border rounded px-3 py-2" value={formData.event_date} onChange={e => setFormData({ ...formData, event_date: e.target.value })} />
            </div>
            <div className="flex-1">
              <label className="block text-sm font-medium">Ubicacion</label>
              <input className="w-full border rounded px-3 py-2" value={formData.location} onChange={e => setFormData({ ...formData, location: e.target.value })} />
            </div>
          </div>
          <div className="flex gap-2">
            <button type="submit" className="bg-green-600 text-white px-4 py-2 rounded hover:bg-green-700">Crear</button>
            <button type="button" onClick={() => setShowForm(false)} className="bg-gray-300 px-4 py-2 rounded hover:bg-gray-400">Cancelar</button>
          </div>
        </form>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {projects.map(p => (
          <div key={p.id} className="bg-white rounded shadow p-4 hover:shadow-md transition">
            <div className="flex items-start justify-between">
              <Link to={`/projects/${p.id}`} className="font-bold text-lg text-indigo-700 hover:underline">{p.name}</Link>
              <button onClick={() => deleteProject(p.id)} className="text-red-500 hover:text-red-700">
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
            <p className="text-gray-600 text-sm mt-1">{p.description}</p>
            <div className="flex gap-3 mt-3 text-xs text-gray-500">
              {p.event_date && <span className="flex items-center gap-1"><Calendar className="w-3 h-3" /> {p.event_date}</span>}
              {p.location && <span className="flex items-center gap-1"><MapPin className="w-3 h-3" /> {p.location}</span>}
            </div>
            <div className="mt-3 text-xs text-gray-400">ID: {p.id}</div>
          </div>
        ))}
        {projects.length === 0 && (
          <div className="col-span-full text-center text-gray-400 py-12">
            <Users className="w-10 h-10 mx-auto mb-2" />
            No hay proyectos. Crea uno para empezar.
          </div>
        )}
      </div>
    </div>
  )
}
