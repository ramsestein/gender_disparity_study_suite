import { Link } from 'react-router-dom'
import { BarChart3, Home } from 'lucide-react'

interface LayoutProps {
  children: React.ReactNode
}

export default function Layout({ children }: LayoutProps) {
  return (
    <div className="min-h-screen flex flex-col">
      <nav className="bg-indigo-700 text-white shadow">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center gap-4">
          <BarChart3 className="w-6 h-6" />
          <span className="font-bold text-lg">Gender Disparity Suite</span>
          <div className="flex-1" />
          <Link to="/" className="flex items-center gap-1 hover:underline">
            <Home className="w-4 h-4" /> Proyectos
          </Link>
        </div>
      </nav>
      <main className="flex-1 max-w-7xl mx-auto w-full p-6">
        {children}
      </main>
    </div>
  )
}
