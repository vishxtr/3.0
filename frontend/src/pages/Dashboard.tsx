import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import Card from '../components/Card'

export default function Dashboard() {
  const [geminiStatus, setGeminiStatus] = useState<any>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/gemini/status')
      .then(res => res.json())
      .then(data => {
        setGeminiStatus(data)
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  const features = [
    {
      title: '🤖 AI URL Analysis',
      description: 'Advanced phishing detection using Gemini 3 Pro\'s reasoning capabilities',
      link: '/gemini-scan',
      color: 'from-blue-600 to-blue-800',
      stats: 'Deep reasoning & context analysis'
    },
    {
      title: '📧 Email Analysis',
      description: 'Detect social engineering tactics and phishing emails with AI',
      link: '/email-analysis',
      color: 'from-purple-600 to-purple-800',
      stats: 'Multimodal understanding'
    },
    {
      title: '🎓 Security Training',
      description: 'Interactive AI-generated security awareness modules',
      link: '/training',
      color: 'from-green-600 to-green-800',
      stats: 'Personalized learning'
    }
  ]

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Hero Section */}
      <div className="text-center py-12 bg-gradient-to-r from-blue-900/40 to-purple-900/40 rounded-2xl border border-blue-700/50">
        <h1 className="text-5xl font-bold mb-4 bg-gradient-to-r from-blue-400 to-purple-400 bg-clip-text text-transparent">
          PhishGuard Pro AI
        </h1>
        <p className="text-xl text-gray-300 mb-6">
          Next-Generation Phishing Detection Powered by Gemini 3 Pro
        </p>
        <div className="flex items-center justify-center gap-2 text-sm">
          {loading ? (
            <span className="text-gray-400">Checking AI status...</span>
          ) : geminiStatus?.status === 'ready' ? (
            <>
              <span className="w-3 h-3 bg-green-500 rounded-full animate-pulse"></span>
              <span className="text-green-400 font-medium">Gemini API Active</span>
            </>
          ) : (
            <>
              <span className="w-3 h-3 bg-yellow-500 rounded-full"></span>
              <span className="text-yellow-400">Demo Mode (Configure API key)</span>
            </>
          )}
        </div>
      </div>

      {/* Key Features */}
      <div>
        <h2 className="text-2xl font-bold mb-6">🚀 AI-Powered Features</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {features.map((feature, idx) => (
            <Link key={idx} to={feature.link}>
              <Card title="">
                <div className={`bg-gradient-to-br ${feature.color} -m-4 p-6 mb-4 rounded-t-lg`}>
                  <h3 className="text-2xl font-bold mb-2">{feature.title}</h3>
                  <p className="text-sm text-gray-200">{feature.stats}</p>
                </div>
                <p className="text-gray-300 text-sm mt-4">{feature.description}</p>
                <button className="mt-4 w-full px-4 py-2 bg-gray-800 hover:bg-gray-700 rounded-md text-sm font-medium transition-colors">
                  Try it now →
                </button>
              </Card>
            </Link>
          ))}
        </div>
      </div>

      {/* Stats Overview */}
      <div>
        <h2 className="text-2xl font-bold mb-6">📊 Platform Capabilities</h2>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <Card title="AI Models">
            <div className="text-3xl font-bold text-blue-500">2</div>
            <p className="text-sm text-gray-400 mt-1">Gemini + ML</p>
          </Card>

          <Card title="Analysis Types">
            <div className="text-3xl font-bold text-purple-500">5</div>
            <p className="text-sm text-gray-400 mt-1">Multimodal</p>
          </Card>

          <Card title="Training Modules">
            <div className="text-3xl font-bold text-green-500">4</div>
            <p className="text-sm text-gray-400 mt-1">Interactive</p>
          </Card>

          <Card title="Detection Rate">
            <div className="text-3xl font-bold text-yellow-500">95%+</div>
            <p className="text-sm text-gray-400 mt-1">With Gemini</p>
          </Card>
        </div>
      </div>

      {/* How it Works */}
      <Card title="💡 How It Works">
        <div className="space-y-4">
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 bg-blue-600 rounded-full flex items-center justify-center flex-shrink-0 font-bold">
              1
            </div>
            <div>
              <h4 className="font-medium mb-1">Submit Content for Analysis</h4>
              <p className="text-sm text-gray-400">Enter URLs, emails, or upload screenshots</p>
            </div>
          </div>
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 bg-purple-600 rounded-full flex items-center justify-center flex-shrink-0 font-bold">
              2
            </div>
            <div>
              <h4 className="font-medium mb-1">AI-Powered Analysis</h4>
              <p className="text-sm text-gray-400">Gemini 3 Pro analyzes using advanced reasoning and multimodal understanding</p>
            </div>
          </div>
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 bg-green-600 rounded-full flex items-center justify-center flex-shrink-0 font-bold">
              3
            </div>
            <div>
              <h4 className="font-medium mb-1">Get Actionable Insights</h4>
              <p className="text-sm text-gray-400">Receive detailed verdicts, risk scores, and recommendations</p>
            </div>
          </div>
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 bg-yellow-600 rounded-full flex items-center justify-center flex-shrink-0 font-bold">
              4
            </div>
            <div>
              <h4 className="font-medium mb-1">Learn & Improve</h4>
              <p className="text-sm text-gray-400">Access personalized training modules to enhance security awareness</p>
            </div>
          </div>
        </div>
      </Card>

      {/* Capabilities */}
      {geminiStatus?.capabilities && geminiStatus.capabilities.length > 0 && (
        <Card title="🎯 Active AI Capabilities">
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            {geminiStatus.capabilities.map((cap: string, idx: number) => (
              <div key={idx} className="px-3 py-2 bg-blue-900/30 border border-blue-700 rounded-md text-sm">
                ✓ {cap.replace(/_/g, ' ').toUpperCase()}
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* CTA */}
      <div className="text-center py-8 bg-gradient-to-r from-blue-900/20 to-purple-900/20 rounded-lg border border-gray-700">
        <h3 className="text-2xl font-bold mb-4">Ready to Experience AI-Powered Security?</h3>
        <div className="flex justify-center gap-4">
          <Link to="/gemini-scan" className="px-6 py-3 bg-blue-600 hover:bg-blue-700 rounded-md font-medium transition-colors">
            Start Analyzing
          </Link>
          <Link to="/training" className="px-6 py-3 bg-gray-700 hover:bg-gray-600 rounded-md font-medium transition-colors">
            Learn More
          </Link>
        </div>
      </div>
    </div>
  )
}
