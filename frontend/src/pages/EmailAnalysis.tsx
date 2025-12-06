import React, { useState } from 'react'
import Card from '../components/Card'

export default function EmailAnalysis() {
  const [subject, setSubject] = useState('')
  const [sender, setSender] = useState('')
  const [body, setBody] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<any|null>(null)
  const [error, setError] = useState<string|null>(null)

  const analyzeEmail = async () => {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch('/api/gemini/analyze-email', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          subject,
          body,
          sender: sender || null
        })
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

  const loadExample = (type: string) => {
    if (type === 'phishing') {
      setSubject('URGENT: Verify Your Account Immediately')
      setSender('security@paypa1-verify.com')
      setBody(`Dear Valued Customer,

We have detected suspicious activity on your account. Your account will be suspended within 24 hours unless you verify your information immediately.

Click here to verify now: http://paypa1-verify.com/secure-login

Failure to verify will result in permanent account closure.

Thank you,
PayPal Security Team`)
    } else {
      setSubject('Your Order #12345 Has Shipped')
      setSender('orders@amazon.com')
      setBody(`Hello,

Your order #12345 has been shipped and is on the way!

Expected delivery: December 8, 2025

Track your package: [Track Package]

Thank you for shopping with Amazon!`)
    }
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
        <h1 className="text-4xl font-bold mb-2">📧 Email Phishing Analysis</h1>
        <p className="text-gray-400">AI-powered email security analysis using Gemini 3 Pro</p>
      </div>

      <Card title="Analyze Email">
        <div className="space-y-4">
          <div className="flex gap-2 mb-4">
            <button
              onClick={() => loadExample('phishing')}
              className="px-4 py-2 bg-red-600/20 border border-red-600 rounded-md text-sm hover:bg-red-600/30"
            >
              Load Phishing Example
            </button>
            <button
              onClick={() => loadExample('legitimate')}
              className="px-4 py-2 bg-green-600/20 border border-green-600 rounded-md text-sm hover:bg-green-600/30"
            >
              Load Legitimate Example
            </button>
          </div>

          <div>
            <label htmlFor="sender-input" className="block text-sm font-medium mb-2">
              Sender Email (optional)
            </label>
            <input 
              id="sender-input" 
              value={sender} 
              onChange={e=>setSender(e.target.value)} 
              placeholder="sender@example.com" 
              className="w-full bg-gray-900 border border-gray-700 p-3 rounded-md focus:ring-2 focus:ring-blue-500"
              disabled={loading}
            />
          </div>

          <div>
            <label htmlFor="subject-input" className="block text-sm font-medium mb-2">
              Subject Line *
            </label>
            <input 
              id="subject-input" 
              value={subject} 
              onChange={e=>setSubject(e.target.value)} 
              placeholder="Email subject" 
              className="w-full bg-gray-900 border border-gray-700 p-3 rounded-md focus:ring-2 focus:ring-blue-500"
              disabled={loading}
            />
          </div>
          
          <div>
            <label htmlFor="body-input" className="block text-sm font-medium mb-2">
              Email Body *
            </label>
            <textarea
              id="body-input"
              value={body}
              onChange={e=>setBody(e.target.value)}
              placeholder="Paste the email content here..."
              className="w-full bg-gray-900 border border-gray-700 p-3 rounded-md focus:ring-2 focus:ring-blue-500 h-48 font-mono text-sm"
              disabled={loading}
            />
          </div>

          <button 
            onClick={analyzeEmail} 
            disabled={!subject || !body || loading} 
            className="w-full px-6 py-3 bg-blue-600 hover:bg-blue-700 rounded-md font-medium disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? 'Analyzing with AI...' : '🔍 Analyze Email'}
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
                <div className={`text-5xl font-bold ${
                  result.analysis.risk_score >= 70 ? 'text-red-500' :
                  result.analysis.risk_score >= 40 ? 'text-yellow-500' : 'text-green-500'
                }`}>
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
            <Card title="🧠 AI Analysis">
              <p className="text-gray-300 leading-relaxed">{result.analysis.reasoning}</p>
            </Card>

            {/* Phishing Tactics */}
            {result.analysis.phishing_tactics && result.analysis.phishing_tactics.length > 0 && (
              <Card title="🎯 Detected Phishing Tactics">
                <div className="space-y-3">
                  {result.analysis.phishing_tactics.map((tactic: any, idx: number) => (
                    <div key={idx} className="flex items-start gap-3 p-3 bg-gray-800/50 rounded-md">
                      <span className={`inline-block px-2 py-1 text-xs rounded ${getSeverityBadge(tactic.severity)}`}>
                        {tactic.severity.toUpperCase()}
                      </span>
                      <div className="flex-1">
                        <p className="font-medium text-sm capitalize">{tactic.tactic}</p>
                        <p className="text-sm text-gray-400 mt-1">{tactic.evidence}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            )}

            {/* Red Flags */}
            {result.analysis.red_flags && result.analysis.red_flags.length > 0 && (
              <Card title="🚩 Red Flags">
                <ul className="space-y-2">
                  {result.analysis.red_flags.map((flag: string, idx: number) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="text-red-500 mt-1">⚠</span>
                      <span className="text-gray-300">{flag}</span>
                    </li>
                  ))}
                </ul>
              </Card>
            )}

            {/* Safe Indicators */}
            {result.analysis.safe_indicators && result.analysis.safe_indicators.length > 0 && (
              <Card title="✅ Safe Indicators">
                <ul className="space-y-2">
                  {result.analysis.safe_indicators.map((indicator: string, idx: number) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="text-green-500 mt-1">✓</span>
                      <span className="text-gray-300">{indicator}</span>
                    </li>
                  ))}
                </ul>
              </Card>
            )}

            {/* Recommendations */}
            {result.analysis.recommendations && result.analysis.recommendations.length > 0 && (
              <Card title="💡 Recommendations">
                <ul className="space-y-2">
                  {result.analysis.recommendations.map((rec: string, idx: number) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="text-blue-500 mt-1">→</span>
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
