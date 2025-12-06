import React, { useState } from 'react'
import { Routes, Route, Link } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import Scan from './pages/Scan'
import Model from './pages/Model'
import GeminiScan from './pages/GeminiScan'
import EmailAnalysis from './pages/EmailAnalysis'
import SecurityTraining from './pages/SecurityTraining'

export default function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  return (
    <div className="min-h-screen bg-gradient-to-b from-gray-900 to-gray-800 text-gray-100">
      <header className="p-4 border-b border-gray-700">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-br from-blue-600 to-purple-600 rounded-lg flex items-center justify-center">
              <span className="text-2xl">🛡️</span>
            </div>
            <div>
              <div className="text-xl font-bold">PhishGuard Pro AI</div>
              <div className="text-xs text-gray-400">Powered by Gemini 3 Pro</div>
            </div>
          </div>
          
          {/* Desktop Navigation */}
          <nav className="hidden md:flex gap-1">
            <Link to="/" className="px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800 transition-colors">
              📊 Dashboard
            </Link>
            <Link to="/gemini-scan" className="px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800 transition-colors">
              🤖 AI URL Scan
            </Link>
            <Link to="/email-analysis" className="px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800 transition-colors">
              📧 Email Analysis
            </Link>
            <Link to="/training" className="px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800 transition-colors">
              🎓 Training
            </Link>
            <Link to="/scan" className="px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800 transition-colors">
              🔍 Basic Scan
            </Link>
          </nav>

          {/* Mobile menu button */}
          <button
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="md:hidden p-2 rounded-md text-gray-400 hover:text-white"
          >
            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d={mobileMenuOpen ? "M6 18L18 6M6 6l12 12" : "M4 6h16M4 12h16M4 18h16"} />
            </svg>
          </button>
        </div>

        {/* Mobile Navigation */}
        {mobileMenuOpen && (
          <nav className="md:hidden mt-4 space-y-2">
            <Link to="/" onClick={() => setMobileMenuOpen(false)} className="block px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800">
              📊 Dashboard
            </Link>
            <Link to="/gemini-scan" onClick={() => setMobileMenuOpen(false)} className="block px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800">
              🤖 AI URL Scan
            </Link>
            <Link to="/email-analysis" onClick={() => setMobileMenuOpen(false)} className="block px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800">
              📧 Email Analysis
            </Link>
            <Link to="/training" onClick={() => setMobileMenuOpen(false)} className="block px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800">
              🎓 Training
            </Link>
            <Link to="/scan" onClick={() => setMobileMenuOpen(false)} className="block px-3 py-2 rounded-md text-sm text-gray-300 hover:text-white hover:bg-gray-800">
              🔍 Basic Scan
            </Link>
          </nav>
        )}
      </header>

      <main className="p-6">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/gemini-scan" element={<GeminiScan />} />
          <Route path="/email-analysis" element={<EmailAnalysis />} />
          <Route path="/training" element={<SecurityTraining />} />
          <Route path="/scan" element={<Scan />} />
          <Route path="/model" element={<Model />} />
        </Routes>
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-700 p-6 mt-12 text-center text-sm text-gray-500">
        <p>PhishGuard Pro AI - Powered by Gemini 3 Pro | Built for Google DeepMind Hackathon 2025</p>
        <p className="mt-2">⚠️ Demo only - Uses synthetic data for educational purposes</p>
      </footer>
    </div>
  )
}