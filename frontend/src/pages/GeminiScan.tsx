import React, { useState } from 'react'
import Card from '../components/Card'

export default function GeminiScan() {
  const [url, setUrl] = useState('')
  const [context, setContext] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<any|null>(null)
  const [error, setError] = useState<string|null>(null)

  const doScan = async () => {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch('/api/gemini/analyze-url', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, context: context || null})
      })
      if (!res.ok) {
        const txt = await res.text()
        throw new Error(txt || 'Server error')
      }
      const data = await res.json()
      setResult(data)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const getRiskColor = (score: number) => {
    if (score >= 70) return 'text-red-500'
    if (score >= 40) return 'text-yellow-500'
    return 'text-green-500'
  }

  const getSeverityBadge = (severity: string) => {
    const colors = {
      high: 'bg-red-600',
      medium: 'bg-yellow-600',
      low: 'bg-blue-600'
    }
    return colors[severity as keyof typeof colors] || 'bg-gray-600'
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="text-center mb-8">
        <h1 className="text-4xl font-bold mb-2">🤖 AI-Powered URL Analysis</h1>
        <p className="text-gray-400">Advanced phishing detection using Gemini 3 Pro</p>
      </div>

      <Card title="Analyze URL with Gemini">
        <div className="space-y-4">
          <div>
            <label htmlFor="url-input" className="block text-sm font-medium mb-2">URL</label>
            <input 
              id="url-input" 
              value={url} 
              onChange={e=>setUrl(e.target.value)} 
              placeholder="https://example.com/suspicious-page" 
              className="w-full bg-gray-900 border border-gray-700 p-3 rounded-md focus:ring-2 focus:ring-blue-500"
              disabled={loading}
            />
          </div>
          
          <div>
            <label htmlFor="context-input" className="block text-sm font-medium mb-2">
              Additional Context (optional)
            </label>
            <textarea
              id="context-input"
              value={context}
              onChange={e=>setContext(e.target.value)}
              placeholder="e.g., Received this link in an email claiming to be from my bank"
              className="w-full bg-gray-900 border border-gray-700 p-3 rounded-md focus:ring-2 focus:ring-blue-500 h-24"
              disabled={loading}
            />
          </div>

          <button 
            onClick={doScan} 
            disabled={!url || loading} 
            className="w-full px-6 py-3 bg-blue-600 hover:bg-blue-700 rounded-md font-medium disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? 'Analyzing with AI...' : '🔍 Analyze with Gemini'}
          </button>
        </div>

        {error && (
          <div className="mt-4 p-4 bg-red-900/30 border border-red-700 rounded-md">
            <p className="text-red-400">Error: {error}</p>
          </div>
        )}

        {result && result.analysis && (
          <div className="mt-6 space-y-6">
            {/* Verdict Banner */}
            <div className={`p-6 rounded-lg border-2 ${
              result.analysis.verdict === 'phishing' 
                ? 'bg-red-900/20 border-red-600' 
                : result.analysis.verdict === 'suspicious'
                ? 'bg-yellow-900/20 border-yellow-600'
                : 'bg-green-900/20 border-green-600'
            }`}>
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-2xl font-bold uppercase">{result.analysis.verdict}</h3>
                  <p className="text-sm text-gray-400">Confidence: {(result.analysis.confidence * 100).toFixed(1)}%</p>
                </div>
                <div className={`text-5xl font-bold ${getRiskColor(result.analysis.risk_score)}`}>
                  {result.analysis.risk_score}
                </div>
              </div>
              <div className="text-sm">
                <span className="text-gray-400">Risk Score:</span>
                <div className="w-full bg-gray-700 rounded-full h-3 mt-2">
                  <div 
                    className={`h-3 rounded-full ${
                      result.analysis.risk_score >= 70 ? 'bg-red-500' :
                      result.analysis.risk_score >= 40 ? 'bg-yellow-500' : 'bg-green-500'
                    }`}
                    style={{width: `${result.analysis.risk_score}%`}}
                  />
                </div>
              </div>
            </div>

            {/* AI Reasoning */}
            <Card title="🧠 AI Reasoning">
              <p className="text-gray-300 leading-relaxed">{result.analysis.reasoning}</p>
            </Card>

            {/* Indicators */}
            {result.analysis.indicators && result.analysis.indicators.length > 0 && (
              <Card title="⚠️ Security Indicators">
                <div className="space-y-3">
                  {result.analysis.indicators.map((indicator: any, idx: number) => (
                    <div key={idx} className="flex items-start gap-3 p-3 bg-gray-800/50 rounded-md">
                      <span className={`inline-block px-2 py-1 text-xs rounded ${getSeverityBadge(indicator.severity)}`}>
                        {indicator.severity.toUpperCase()}
                      </span>
                      <div className="flex-1">
                        <p className="font-medium text-sm">{indicator.type}</p>
                        <p className="text-sm text-gray-400 mt-1">{indicator.description}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            )}

            {/* Recommendations */}
            {result.analysis.recommendations && result.analysis.recommendations.length > 0 && (
              <Card title="✅ Recommendations">
                <ul className="space-y-2">
                  {result.analysis.recommendations.map((rec: string, idx: number) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="text-green-500 mt-1">→</span>
                      <span className="text-gray-300">{rec}</span>
                    </li>
                  ))}
                </ul>
              </Card>
            )}

            {/* Meta Info */}
            <div className="text-xs text-gray-500 text-center">
              Analysis completed in {result.meta.processing_time_ms}ms using {result.meta.model}
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}
